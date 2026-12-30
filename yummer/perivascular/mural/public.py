"""Probe the cell proxies with held-out genes in six dissociated tumors and two skin preparations."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha, tsv

from ...core import CALL_GENES, calls, private, task
from ...response.base import GATES as PRIOR
from ...response.base import finish
from ...tumor.matrices import PUBLIC, REF, M, O, load
from .base import GATES, HERE, SAVE, WORK

LIBRARIES = (*PUBLIC, "5w", "9w")
UNMEASURED = ["Rgs5", "Acta2", "Myl9", "Dcn", "Col3a1", "Dpt", "Pi16", "Higd1b", "Ndufa4l2"]
CROSS = [
    "Pdgfrb",
    "Cspg4",
    "Kcnj8",
    "Abcc9",
    "Notch3",
    "Des",
    "Pdgfra",
    "Lum",
    "Col1a1",
    "Col1a2",
    "Postn",
    "Grem1",
    "Ccl2",
    "Ccl7",
    "Pdgfb",
    "Cxcl12",
    "Cd68",
    "Ptprc",
]


def extract(name):
    local = name in PUBLIC
    source = readj(O / "reference.json")
    require(
        sha(O / "reference.json") == readj(O / "verification.json")["inputs"]["reference.json"],
        "Public reference was changed",
    )
    suffix = name if local else "_" + name + "."
    mapping = {Path(k).name: v for record in source["sources"] for k, v in record.items() if suffix in k}
    files = [REF / k for k in mapping]
    require(
        len(files) == 3 and all(mapping[f.name] == sha(f) for f in files),
        "Original raw reference mismatch",
    )

    def path(word):
        (item,) = [f for f in files if word in f.name]
        return item

    features = pd.Index(pd.read_csv(path("features" if local else "genes"), header=None, sep="\t")[1])
    ids = pd.Index(pd.read_csv(path("barcodes"), header=None)[0])
    with threadpool_limits(limits=2), gzip.open(path("matrix"), "rb") as stream:
        raw = mmread(stream, spmatrix=True).T.tocsr()
    require(raw.shape == (len(ids), len(features)) and ids.is_unique, "Invalid reference keys")
    panel = pd.Index(readj(M / PUBLIC[0] / "receipt.json")["panel"])
    remaining = ~features.duplicated(keep=False)
    aligned = remaining & features.isin(panel)
    expr = raw[:, aligned]
    lib = np.asarray(expr.sum(1)).ravel()
    genes = features[aligned]
    all_counts = np.asarray(raw.sum(1)).ravel()
    detected = raw.getnnz(axis=1)
    mito = np.asarray(raw[:, features.str.lower().str.startswith("mt-")].sum(1)).ravel()
    keep = (detected >= 500) & (detected <= 7500) & (mito <= 0.15 * all_counts) & (lib >= 200)
    if local:
        x, obs, g, shared = load(name)
        require(
            shared == set(genes)
            and np.array_equal(obs.counts, all_counts)
            and (x[:, g.get_indexer(genes)] != expr).nnz == 0,
            "Reference panel realignment failed",
        )
        files.extend(M / name / f for f in ["receipt.json", "rna.npz", "obs.parquet"])
    require(not (set(panel) & set(UNMEASURED)), "Held-out marker was measured")
    wanted = set(UNMEASURED + CROSS + CALL_GENES)
    for spec in [*GATES.values(), PRIOR["tumor"], PRIOR["endothelial"], PRIOR["myeloid"]]:
        wanted.update(spec["genes"].split())
    available = features[remaining]
    missing = sorted(wanted - set(available))
    require(
        set(missing) <= ({"Gucy1a1"} if not local else set()),
        "Unexpected missing public symbol " + str(missing),
    )
    keys = sorted(wanted - set(missing))
    pos = np.flatnonzero(remaining)[available.get_indexer(keys)]
    frame = pd.DataFrame(raw[keep][:, pos].toarray(), columns=keys)
    return (
        frame,
        lib[keep],
        all_counts[keep],
        len(genes),
        missing,
        [*files, M / PUBLIC[0] / "receipt.json", O / "reference.json", O / "verification.json"],
    )


def gate(z, denom, d):
    def sub(key):
        return z[[g for g in d[key].split() if g in z]].to_numpy()

    x = sub("genes")
    n = x.sum(1)
    return (
        (n >= 3)
        & ((x > 0).sum(1) >= 2)
        & (n * 10000 >= d["per10k"] * denom)
        & (sub("anchor").sum(1) > 0)
    )


def run(name):
    out = private(SAVE / "public")
    work = private(WORK / "public")
    z, denom, totals, n_panel, missing, paths = extract(name)
    excluded = (calls(z) == "blood") | gate(z, denom, PRIOR["endothelial"])
    allowed = ~excluded
    gates = {group: gate(z, denom, d) & allowed for group, d in GATES.items()}
    tumor = gate(z, denom, PRIOR["tumor"])
    myeloid = gate(z, denom, PRIOR["myeloid"])
    labels = {
        "all": np.ones(len(z), bool),
        "eligible": allowed,
        **gates,
        "mural_only": gates["mural"] & ~gates["fibro"] & ~(tumor | myeloid),
        "fibro_only": gates["fibro"] & ~gates["mural"] & ~(tumor | myeloid),
        "tumor": tumor & allowed,
        "myeloid": myeloid & allowed,
        "excluded": excluded,
        "Rgs5": (z.Rgs5.to_numpy() > 0) & allowed,
        "fibro_off": (((z.Dcn > 0) & (z.Col3a1 > 0)).to_numpy()) & allowed,
    }
    hits = z[UNMEASURED + CROSS].to_numpy()
    ledger = []
    for label, sel in labels.items():
        counts = hits[sel]
        ledger.append(
            dict(
                library=name,
                source="GSE208205" if name in PUBLIC else "GSE129218",
                shared=n_panel,
                omitted=" ".join(missing),
                group=label,
                n=int(sel.sum()),
                panel_genic=int(denom[sel].sum()),
                genic=int(totals[sel].sum()),
                mural=int((gates["mural"] & sel).sum()),
                fibro=int((gates["fibro"] & sel).sum()),
                **{
                    k + "_positive": int(n)
                    for k, n in zip(UNMEASURED + CROSS, (counts > 0).sum(0), strict=True)
                },
                **dict(zip(UNMEASURED + CROSS, counts.sum(0).tolist(), strict=True)),
            )
        )
    table = pd.DataFrame(ledger)
    tsv(table, out / (name + ".tsv"))
    finish(
        work / (name + ".json"),
        [out / (name + ".tsv")],
        [
            *paths,
            HERE / "public.py",
            HERE / "plan.json",
            HERE / "challenge.json",
            HERE / "base.py",
            HERE.parent.parent / "response/plan.json",
            HERE.parent.parent / "plan.json",
            HERE.parent.parent / "core.py",
        ],
    )
    print(
        name,
        table[
            [
                "group",
                "n",
                "Rgs5_positive",
                "Acta2_positive",
                "Dcn_positive",
                "Col3a1_positive",
                "mural",
                "fibro",
            ]
        ].to_string(index=False),
    )


if __name__ == "__main__":
    run(LIBRARIES[task()])
