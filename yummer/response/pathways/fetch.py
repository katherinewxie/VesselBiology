"""Download a single pinned public file. No user data enter the request."""

import hashlib
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from arborst.common import readj, require, sha, writej

from ...core import CACHE, SAMPLES, raw
from ...tumor.matrices import M
from .common import CACHE_DIR, HERE, SOURCE, P, check_upstream, directories


def acquire():
    url = "https://download.reactome.org/99/Ensembl2Reactome_All_Levels.txt"
    require(P["source"] == url, "Public annotation URL changed")
    if not SOURCE.exists():
        temp = SOURCE.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "490",
                "--max-filesize",
                "536870912",
                url,
                "-o",
                str(temp),
            ],
            check=True,
        )
        require(sha(temp) == P["source_sha256"], "Unexpected Reactome release")
        temp.replace(SOURCE)
    require(SOURCE.stat().st_size == P["source_bytes"], "Incomplete Reactome file")


def panel():
    reference = {}
    for name in SAMPLES:
        source = raw(name)[0] / "gene_panel.json"
        check = readj(CACHE / name / "intake.json")
        require(sha(source) == check["sources"][source.name], "Changed Xenium panel")
        rows = [
            d["type"]["data"]
            for d in readj(source)["payload"]["targets"]
            if d["type"]["descriptor"] == "gene"
        ]
        genes = {r["id"]: r["name"] for r in rows}
        require(len(rows) == len(genes) == len(set(genes.values())) == 5006, "Nonunique panel")
        require(sorted(genes.values()) == readj(M / name / "receipt.json")["panel"], "Matrix panel")
        require(not reference or reference == genes, "Section panel mismatch")
        reference = genes
    return reference


def catalog():
    directories()
    check_upstream()
    acquire()
    genes = panel()
    member = defaultdict(set)
    titles = {}
    evidence = Counter()
    digest = hashlib.sha256()
    with SOURCE.open("rb") as f:
        for raw_line in f:
            digest.update(raw_line)
            if not raw_line.startswith(b"ENSMUSG"):
                continue
            gene, id_, _, name, code, species = raw_line.decode("utf8").rstrip("\r\n").split("\t")
            if not id_.startswith("R-MMU-"):
                continue
            require(species == "Mus musculus" and re.fullmatch(r"ENSMUSG\d+", gene), "Species mismatch")
            require(id_ not in titles or titles[id_] == name, "Conflicting Reactome pathway label")
            member[id_].add(gene)
            titles[id_] = name
            evidence[code] += 1
    require(digest.hexdigest() == P["source_sha256"], "Changed Reactome data")
    mouse = set.union(*member.values())
    require(
        (len(member), len(mouse), len(mouse & genes.keys())) == (1855, 9493, 3218), "Mapping changed"
    )
    require(set(evidence) == {"IEA"}, "Evidence status changed")
    result = {
        "source": P["source"],
        "source_sha256": digest.hexdigest(),
        "release": P["release"],
        "retrieved_utc": P["retrieved_utc"],
        "catalog_script": sha(Path(__file__)),
        "plan": sha(HERE / "plan.json"),
        "n_pathways": len(member),
        "n_mouse": len(mouse),
        "n_mapped": len(mouse & genes.keys()),
        "n_panel": len(genes),
        "evidence": dict(evidence),
        "panel": genes,
        "sets": {k: {"name": titles[k], "ids": sorted(v)} for k, v in member.items()},
    }
    writej(CACHE_DIR / "catalog.json", result)
    print({k: v for k, v in result.items() if k not in {"sets", "panel"}})


if __name__ == "__main__":
    catalog()
