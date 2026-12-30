"""Aggregate the skin-injury cohorts from public metadata only.

From the repository root, run with --fetch once, then omit --fetch for offline
verification. Save stdout as JSON. No expression, coordinates, image pixels or
clinical estimates are read. Keep the cached source workbook and ZIP fragments
outside the report and HTTP allowlist. The public summary omits identifiers.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from pathlib import Path

CACHE = Path("runs/cache/phase2_lit/injury")
GEO = Path("data/raw/stage2_review/GSE312932")
SHEET = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13448213.1/41467_2026_74871_MOESM3_ESM.xlsx"
RAW = "https://zenodo.org/api/records/20388043/files/raw_spatial_output.zip/content"
SIZE = 12_943_398_632
DIRECTORY_SIZE = 40_519  # ZIP64 central directory and end records for this release
GROUPS = {
    "blood_inputs": "PECAM1 CDH5 CLDN5 ERG KDR TIE1 TEK ROBO4 ADGRL4 EGFL7 PLVAP GJA5 CA4 SOX17",
    "lineage_exclusion": "PROX1 FLT4 PDPN LYVE1 CCL21",
    "additional_identity": "VWF ACKR1 CD36 RGCC PDGFRA FBN1 PI16 DCN F3 RGS5 PDGFRB MYH11",
    "endothelial_activation": "ICAM1 SELE THBS1",
    "fibroblast_stress": "HIF1A PKM PGK1",
    "vascular_associated_fibroblast": "C7 C3 ABCA6 ABCA8 ABCA9 ABCA10",
    "myeloid_and_interferon": "CD163 MRC1 C5AR1 IL1B CXCL10 MX1 OAS1 IFIT2",
    "matrix_remodeling": "POSTN COMP COL6A1 COL1A1 COL3A1 FN1",
    "other_candidates": "ADRA2B RHOJ CCL19",
    **json.loads(Path(__file__).with_name("markers.json").read_bytes()),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def read(name, url, fetch, span=None):
    path = CACHE / name
    if not path.exists() and fetch:
        # Limit downloads even if a mirror ignores Range. Never request the full ZIP.
        size = 300_000 if span is None else span[1] - span[0] + 1
        require(0 < size <= 300_000, "Expected only a small metadata file")
        command = [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--connect-timeout",
            "25",
            "--max-time",
            "90",
            "--max-filesize",
            str(size),
        ]
        if span is not None:
            command.extend(["--range", f"{span[0]}-{span[1]}"])
        body = subprocess.check_output(command + [url])
        require(0 < len(body) <= size, "Bad response size")
        path.write_bytes(body)
    data = path.read_bytes()
    if span:
        require(len(data) == span[1] - span[0] + 1, "Short ZIP response")
    return data


def worksheet(data):
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        require(sheets[1].get("name") == "Xenium 5k", "Expected the second worksheet")
        strings = ["".join(n.itertext()) for n in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(book.read("xl/worksheets/sheet2.xml")).findall(".//{*}row")
        output = []
        for j, row in enumerate(rows):
            fields = {}
            for cell in row.findall("{*}c"):
                v = cell.findtext("{*}v")
                if v is not None:
                    fields[cell.get("r")[0]] = strings[int(v)].strip() if cell.get("t") == "s" else v
            if j == 0:
                require(
                    [fields[x] for x in "ABHK"] == ["patient_id", "site", "cancer", "status"],
                    "Unexpected columns",
                )
            elif fields:
                output.append(
                    (fields["A"].removeprefix("patient_"), fields.get("B"), fields["H"], fields["K"])
                )
        return output


class Directory(io.BytesIO):
    """Expose the tail under its original offsets so zipfile can read ZIP64."""

    def tell(self):
        return super().tell() + SIZE - DIRECTORY_SIZE

    def seek(self, position, whence=0):
        if whence == 0:
            position -= SIZE - DIRECTORY_SIZE
        return super().seek(position, whence) + SIZE - DIRECTORY_SIZE


def member(infos, i, fetch):
    entry = infos[i]
    require(
        entry.filename.endswith(("/gene_panel.json", "/cell_feature_matrix/features.tsv.gz")),
        "Metadata members only",
    )
    start, stop = entry.header_offset, infos[i + 1].header_offset - 1
    obj = read(f"member-{start}-{stop}.bin", RAW, fetch, (start, stop))
    sig, _, _, method, *_, n, x = struct.unpack_from("<4s5H3I2H", obj)
    require(
        sig == b"PK\x03\x04"
        and method == zipfile.ZIP_DEFLATED
        and obj[30 : 30 + n].decode() == entry.filename,
        "Wrong ZIP member",
    )
    pos = 30 + n + x
    data = zlib.decompress(obj[pos : pos + entry.compress_size], -15)
    require(len(data) == entry.file_size and zlib.crc32(data) == entry.CRC, "Bad ZIP CRC")
    return data


def panel(data):
    raw = json.loads(data)["payload"]
    genes = {r["type"]["data"]["name"] for r in raw["targets"] if r["type"]["descriptor"] == "gene"}
    return raw["panel"]["identity"]["design_id"], genes


def panel_summary(data):
    design, genes = panel(data)
    return {
        "design_id": design,
        "targets": len(genes),
        "panel_sha256": sha(data),
        "missing_from_candidate_groups": {k: sorted(set(v.split()) - genes) for k, v in GROUPS.items()},
    }


def audit(fetch):
    os.umask(0o077)
    if fetch:
        CACHE.mkdir(parents=True, exist_ok=True)
    book = read("amazon.xlsx", SHEET, fetch)
    require(
        sha(book) == "f4fd676346ba6d052f6ba76b48b1fa61a312d61619e165ffcb07fc1476a682fc",
        "Changed supplementary workbook",
    )
    rows = worksheet(book)
    dm = [r for r in rows if r[3] == "DM"]
    ids = Counter(r[0] for r in rows)
    cohorts = {
        "cancer_DM": [r for r in dm if r[2] == "cancer"],
        "noncancer_DM": [r for r in dm if r[2] == "noncancer"],
        "CLE": [r for r in rows if r[3] in {"DLE", "SCLE"}],
        "healthy": [r for r in rows if r[3] == "H"],
    }
    require(sum(map(len, cohorts.values())) == len(rows), "Unresolved group")
    require(
        sum(len({r[0] for r in group}) for group in cohorts.values()) == len(ids), "ID crosses groups"
    )
    records = {
        k: json.loads(read(k + ".json", "https://zenodo.org/api/records/" + k, fetch))
        for k in ("20388043", "20386623", "18246178")
    }
    raw = next(f for f in records["20388043"]["files"] if f["key"] == "raw_spatial_output.zip")
    require(raw["size"] == SIZE, "Changed spatial ZIP")
    codex = [f["key"] for f in records["18246178"]["files"] if f["key"].endswith(".qptiff")]
    codes = set(re.findall(r"(?:DM|CLE)\d+", " ".join(codex)))
    directory = read("directory.bin", RAW, fetch, (SIZE - DIRECTORY_SIZE, SIZE - 1))
    require(
        sha(directory) == "06dde5aee0f391071dc01a603babdb88cb3e9ef04a03bcef481c5fd0fdbbea48",
        "Changed ZIP central directory",
    )
    with zipfile.ZipFile(Directory(directory)) as archive:
        infos = sorted(archive.infolist(), key=lambda item: item.header_offset)
    folders = {x.filename.split("/")[0] for x in infos}
    labels = Counter(re.sub(r"_\d+$", "", s.removeprefix("patient_")) for s in folders)
    require(labels == ids, "Unresolved archive identifiers")
    files = Counter(x.filename.split("/", 1)[1] for x in infos if not x.is_dir())
    pi = [i for i, v in enumerate(infos) if v.filename.endswith("/gene_panel.json")]
    require(
        len(pi) == len(rows) and len({(infos[i].CRC, infos[i].file_size) for i in pi}) == 1,
        "Multiple or missing DM panels",
    )
    dm_panel = member(infos, pi[0], fetch)
    genes = panel(dm_panel)[1]
    feature_lists = []
    for i, info in enumerate(infos):
        if info.filename.endswith("/cell_feature_matrix/features.tsv.gz"):
            data = gzip.decompress(member(infos, i, fetch))
            targets = [
                x.split("\t")[1] for x in data.decode().splitlines() if x.endswith("\tGene Expression")
            ]
            require(set(targets) == genes and len(targets) == len(genes), "Panel and features differ")
            feature_lists.append(sha(data))
    require(len(feature_lists) == len(rows) and len(set(feature_lists)) == 1, "Feature list mismatch")
    ssc = []
    for i in range(1, 11):
        local = GEO / f"SSc{i}" / "gene_panel.json.gz"
        accession = f"GSM{9357154 + i}"
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9357nnn/{accession}/suppl/{accession}_SSc{i}_gene_panel.json.gz"
        data = local.read_bytes() if local.exists() else read(f"ssc-{i}.gz", url, fetch)
        ssc.append(gzip.decompress(data))
    require(len({sha(v) for v in ssc}) == 1, "SSc panel mismatch")
    return {
        "scope": "Metadata only. ID co-occurrence does not establish a serial-section match. Panel presence does not establish expression.",
        "source": {
            "supplement": SHEET,
            "sheet": "Xenium 5k",
            "sha256": sha(book),
            "zenodo": {k: r["doi"] for k, r in records.items()},
            "ssc": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312932",
        },
        "rows": len(rows),
        "distinct_ids": len(ids),
        "groups": {
            k: {"rows": len(v), "distinct_ids": len({r[0] for r in v})} for k, v in cohorts.items()
        },
        "dm_site_missing_rows": sum(r[1] in ("NAN", None, "") for r in dm),
        "codex": {
            "qptiff": len(codex),
            "literal_id_overlap": {
                key: {
                    "codex": sum(x.startswith(key) for x in codes),
                    "also_xenium": sum(x.startswith(key) and x in ids for x in codes),
                }
                for key in ("DM", "CLE")
            },
        },
        "spatial_objects": sorted(v["key"] for v in records["20386623"]["files"] if "_sp_" in v["key"]),
        "archive": {
            "url": RAW,
            "bytes": SIZE,
            "directory_sha256": sha(directory),
            "folders": len(folders),
            "files_by_relative_name": dict(sorted(files.items())),
        },
        "candidate_groups": GROUPS,
        "dm": {
            **panel_summary(dm_panel),
            "matching_feature_lists": len(feature_lists),
            "feature_sha256": feature_lists[0],
            "matching_panel_crc_and_size": len(pi),
        },
        "ssc": {**panel_summary(ssc[0]), "matching_panels": len(ssc)},
        "shared_targets": len(genes & panel(ssc[0])[1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Retrieve missing metadata only")
    print(json.dumps(audit(parser.parse_args().fetch), indent=2, ensure_ascii=False) + "\n", end="")
