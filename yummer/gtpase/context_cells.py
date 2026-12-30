"""Recover target-blind alternative cell evidence, using independent markers in each study."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require

from .atlas_model import MODELPATH, normalized, predict
from .base import HERE, TARGETS, WORK, before, finish, loadtab
from .common_matrix import load_counts
from .papilla import panels
from .wound_source import quality_metrics, read_library

SETS = {k: v.split() for k, v in readj(HERE / "compartment_plan.json")["features"].items()}
SERVE = [
    "interstitial",
    "matrix",
    "contractile",
    "chemokine",
    "adhesion",
    "exocyst",
    "polarity",
    "division",
]
ROLES = {"Fibroblast": "fib", "Myeloid": "my"}
OTHER = ["fib", "my", "epi", "ec", "mural"]


def folder(i):
    return WORK / f"context_{i}.parquet"


def context(meta, x, g):
    out = {}
    features = SETS | {k: v for k, v in panels().items() if k in ("DS", "DP", "DF")}
    all_markers = set().union(*features.values())
    require(not all_markers.intersection(TARGETS), "Markers include focus")
    kept = {}
    for k, v in features.items():
        sel = g.get_indexer(v)
        kept[k] = list(g[sel[sel >= 0]])
        if k in OTHER or k in SERVE:
            require(len(kept[k]) >= min(len(v), 4), "Check marker overlap")
        z = x[:, sel[sel >= 0]]
        out[k] = np.diff(z.indptr)
        out[k + "_umi"] = z.sum(axis=1).A1.astype("i8")
    for k, v in {"fib": "Pdgfra Dcn Lum", "my": "Ptprc Csf1r Tyrobp Adgre1 Lyz2"}.items():
        sel = g.get_indexer(v.split())
        require((sel >= 0).all(), "Missing anchor")
        out[k + "_anchor"] = x[:, sel].getnnz(axis=1) > 0
    for k in sorted(set().union(*SETS.values()).intersection(g)):
        out["marker_" + k] = x[:, g.get_loc(k)].toarray().ravel().astype("i4")
    for k in TARGETS:
        out[k] = x[:, g.get_loc(k)].toarray().ravel().astype("i8")
    bg = x[:, ~g.isin(all_markers.union(TARGETS))]
    out["other"] = bg.sum(axis=1).A1.astype("i8")
    out["complexity"] = np.diff(bg.indptr)
    d = pd.concat([meta.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    for kind in ROLES.values():
        alt = d[[k for k in OTHER if k != kind]]
        d[kind + "_call"] = (d[kind] >= 3) & d[kind + "_anchor"] & alt.max(axis=1).lt(2)
        d[kind + "_isolated"] = d[kind + "_call"] & alt.max(axis=1).eq(0)
    require(not (d.fib_call & d.my_call).any(), "Exclusive markers")
    return d, kept


def read_skin():
    x, c, g = load_counts()
    d = c[["study", "sample", "sub_sample", "lineage", "leiden_sub", "common", "total"]].copy()
    d = d.rename(columns={"lineage": "label", "leiden_sub": "subtype", "sub_sample": "library"})
    d["day"] = d["sample"].str.extract(r"PWD(\d+)")[0].fillna(0).astype(int)
    d["sex"] = "unmodeled"
    return context(d, x, g)


def read_external(i):
    row = loadtab("wound_source").iloc[i]
    m = loadtab(f"heldout_{i}").query('qc=="strict" & case=="main"')
    x, raw = read_library(row)
    umi, found, mt = quality_metrics(x, raw)
    use = (found >= 200) & (found <= 5000) & (mt <= 5)
    ref = loadtab("skin_features")
    g = pd.Index(ref.gene[ref.common]).intersection(raw, sort=False)
    y = x[use][:, raw.get_indexer(g)].astype("i4")
    del x
    z, genes = normalized(y, g)
    with np.load(MODELPATH) as model:
        label, top, margin = predict(z, genes, model)
    sel = (top >= 0.30) & (margin >= 0.1)
    meta = pd.DataFrame(
        {
            "study": row.study,
            "sample": "day " + str(row.day),
            "library": row.gsm,
            "label": np.where(sel, label, "unassigned"),
            "subtype": "-",
            "common": y.sum(axis=1).A1.astype("i8"),
            "total": umi[use],
            "day": row.day,
            "sex": row.sex,
        }
    )
    d, kept = context(meta, y, g)
    for t in TARGETS:
        test = d.groupby("label")[[t, "common"]].sum()
        a = m[m.gene == t].set_index("group").loc[test.index]
        require(
            np.array_equal(a["count"], test[t]) and np.array_equal(a.common, test.common),
            "Transfer replay",
        )
    return d, kept


def main():
    i = int(os.environ["SLURM_ARRAY_TASK_ID"])
    deps = [before("references"), before("common_matrix" if i == 20 else f"heldout_{i}")]
    data, kept = read_skin() if i == 20 else read_external(i)
    print(
        i,
        data.groupby("sample").agg(n=("label", "size"), fib=("fib_call", "sum"), my=("my_call", "sum")),
    )
    p = folder(i)
    data.to_parquet(p, index=False, compression="zstd")
    finish(
        f"context_{i}",
        [],
        [
            Path(__file__),
            HERE / "compartment_plan.json",
            HERE / "atlas_model.py",
            HERE / "papilla.py",
            *deps,
        ],
        [p],
        cells=len(data),
        features=kept,
    )


if __name__ == "__main__":
    main()
