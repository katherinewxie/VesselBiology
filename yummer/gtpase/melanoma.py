"""Recover all three transcripts from dissociated YUMMER1.7 whole tumors in GEO GSE208205."""

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import require

from ..core import ROOT, task
from ..response.base import MODULES
from ..response.refcheck.fit import OTHER, matrix_rich, proxy_labels
from ..response.refcheck.sources import off_panel, public_counts
from ..tumor.matrices import PUBLIC, REF, M, load
from .base import PANEL, TARGETS, WORK, div, finish, tab


def measure(i):
    sample = PUBLIC[i]
    q = public_counts(sample)
    soft = REF / "GSE208205_family.soft.gz"
    with gzip.open(soft, "rt") as f:
        entry = f.read().split("^SAMPLE = " + sample + "\n")[1].split("^SAMPLE = ")[0]
    arm = re.search(r"!Sample_characteristics_ch1 = treatment: (.+)", entry)[1].strip()
    require(
        arm == ("Sedentary" if i < 3 else "Exercise")
        and "YUMMER1.7" in entry
        and "whole tumor dissociation" in entry,
        "GEO context",
    )
    files = [REF / name for name in q["source"]]
    (features,) = [f for f in files if "features" in f.name]
    (path,) = [f for f in files if "matrix" in f.name]
    g = pd.Index(pd.read_csv(features, header=None, sep="\t")[1])
    with threadpool_limits(limits=2), gzip.open(path, "rb") as f:
        raw = mmread(f, spmatrix=True).T.tocsr()
    x, obs, panel, _ = load(sample)
    ix = panel.get_indexer(g)
    shared = (ix >= 0) & ~g.duplicated(keep=False)
    require(
        raw.shape == (len(obs), len(g))
        and np.array_equal(np.asarray(raw.sum(1)).ravel(), obs.counts)
        and (raw[:, shared] != x[:, ix[shared]]).nnz == 0,
        "GEO RNA mismatch",
    )
    unique = ~g.duplicated(keep=False)
    keys = g[unique]
    choose = pd.Index([k for k in PANEL if k in keys])
    require(set(TARGETS) <= set(choose), "Missing public target")

    def get(names):
        ix = keys.get_indexer(names)
        require((ix >= 0).all(), "Missing marker")
        return raw[:, np.flatnonzero(unique)[ix]].toarray()

    label, keep = proxy_labels(x, obs, panel, off_panel(sample))
    ec = get(["Cdh5", "Kdr", "Egfl7", "Tek", "Pecam1", "Ecscr", "Vwf", "Esam"])[keep]
    blood = (ec.sum(1) >= 4) & ((ec > 0).sum(1) >= 2) & (ec[:, :4].sum(1) > 0)
    matrix = matrix_rich(x, panel)[keep]
    base = label == OTHER
    label = np.select(
        [base & blood & ~matrix, base & ~blood & matrix, blood | matrix],
        ["endothelial", "matrix", "mixed"],
        label,
    )
    a = get(choose)[keep]
    lib = obs.counts.to_numpy()[keep]
    print(sample, arm, len(a), np.unique(label, return_counts=True))
    rows = []
    for key in ["all", "tumor", "endothelial", "matrix", "myeloid", "T", "NK", "mixed", OTHER]:
        use = label == key if key != "all" else np.ones(len(a), bool)
        total = lib[use].sum()
        z = a[use]
        for j, gene in enumerate(choose):
            y = z[:, j].sum()
            rows.append(
                {
                    "sample": sample,
                    "arm": arm,
                    "group": key,
                    "gene": gene,
                    "n": use.sum(),
                    "total": total,
                    "count": y,
                    "detected": (z[:, j] > 0).sum(),
                    "cpm": div(y, total, 1e6).item(),
                }
            )
    frame = pd.DataFrame(rows)
    print(frame[frame.gene.isin(TARGETS)].round(2).to_string(index=False))
    ctx = WORK / f"melanoma_{i}.npz"
    extra = list(
        dict.fromkeys(
            [
                s
                for name in (
                    "division",
                    "synthesis",
                    "glycolysis_hypoxia",
                    "IFN",
                    "pigment",
                    "ERK_feedback",
                )
                for s in MODULES[name]
                if s in keys
            ]
        )
    )
    mark = pd.Index(list(dict.fromkeys([*choose, *extra])))
    np.savez_compressed(
        ctx,
        genes=mark.to_numpy(dtype="U"),
        values=get(mark)[keep],
        label=np.asarray(label, dtype="U"),
        lib=lib,
        detected=raw.getnnz(axis=1)[keep],
    )
    sources = [
        Path(__file__),
        ROOT / "yummer/response/plan.json",
        M / sample / "receipt.json",
        *[
            ROOT / p
            for p in [
                "yummer/response/refcheck/sources.py",
                "yummer/response/refcheck/fit.py",
                "yummer/response/refcheck/plan.json",
                "yummer/tumor/matrices.py",
            ]
        ],
    ]
    finish(
        "melanoma_" + str(i),
        [tab("melanoma_" + str(i), frame)],
        sources,
        [*files, soft, ctx],
        sample=sample,
        assay="GSE208205",
        source_cells=len(obs),
        included=len(a),
        arm=arm,
    )


if __name__ == "__main__":
    measure(task())
