"""Independently extract the fibroblast panel in each of the six public tumors."""

import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha, writej

from ..core import private
from ..response.base import sign
from ..response.refcheck.sources import public_counts
from ..tumor.matrices import PUBLIC, REF, load
from . import context_cells as cm
from .base import HERE, TARGETS, WORK, before, loadtab
from .myeloid_context import TUMOR, select

PROTOCOL = HERE / "stroma_plan.json"
FOLDER = private(WORK / "stroma")
SETS = {k: v.split() for k, v in readj(PROTOCOL)["genes"].items()}


def paths(i):
    return FOLDER / f"{i}.parquet", FOLDER / f"{i}.json"


def inputs(i):
    return [
        Path(__file__),
        PROTOCOL,
        HERE / "compartment_plan.json",
        Path(cm.__file__),
        HERE / "papilla.py",
        HERE / "myeloid_context.py",
        HERE / "multiplex.py",
        before("references"),
        before(f"melanoma_{i}"),
    ]


def main():
    i = int(os.environ["SLURM_ARRAY_TASK_ID"])
    p, proof = paths(i)
    fingerprint = sign(inputs(i))
    before(f"melanoma_{i}", cache=True)
    sample = PUBLIC[i]
    files = [REF / name for name in public_counts(sample)["source"]]
    (features,) = [f for f in files if "features" in f.name]
    (path,) = [f for f in files if "matrix" in f.name]
    genes = pd.Index(pd.read_csv(features, header=None, sep="\t")[1])
    with threadpool_limits(limits=2), gzip.open(path, "rb") as f:
        raw = mmread(f, spmatrix=True).T.tocsr()
    x, obs, _, _ = load(sample)
    require(np.array_equal(obs.counts, np.asarray(raw.sum(1)).ravel()), "Public cell order")
    keep = (obs.n.between(500, 7500) & (obs.mt <= 0.15 * obs.counts)).to_numpy() & (
        np.asarray(x.sum(1)).ravel() >= 200
    )
    raw = raw[keep]
    # Keep molecules with duplicated names in the background. Never score those features.
    g = pd.Index(
        [
            f"duplicate_{j}" if bad else k
            for j, (k, bad) in enumerate(zip(genes, genes.duplicated(keep=False), strict=True))
        ]
    )
    require(g.is_unique and all(set(sets) <= set(g) for sets in SETS.values()), "Panel missing markers")
    tumor = select(raw, g, TUMOR).sum(1).to_numpy()
    with np.load(WORK / f"melanoma_{i}.npz") as z:
        label = z["label"]
        require(
            np.array_equal(raw.sum(1).A1, z["lib"])
            and np.array_equal(
                select(raw, g, TARGETS), z["values"][:, pd.Index(z["genes"]).get_indexer(TARGETS)]
            ),
            "Target or library totals changed",
        )
    meta = pd.DataFrame({"label": label, "tumor": tumor})
    data, retained = cm.context(meta, raw, g)
    ref = loadtab(f"melanoma_{i}").query("group=='matrix'").set_index("gene").loc[TARGETS]
    matrix = data[data.label == "matrix"]
    require(
        np.array_equal(matrix[TARGETS].sum(), ref["count"]) and ref.n.eq(len(matrix)).all(),
        "Fibroblast reference changed",
    )
    data = data[data.fib_call]
    require(fingerprint == sign(inputs(i)), "Stale extraction")
    data.to_parquet(p, compression="zstd", index=False)
    writej(
        proof,
        {
            "inputs": fingerprint,
            "sample": sample,
            "file": sha(p),
            "features": retained,
            "cells": len(data),
            "matrix": len(matrix),
            "overlap": int(data.label.eq("matrix").sum()),
        },
    )
    print(sample, len(matrix), len(data), int(data.label.eq("matrix").sum()))


def read(i):
    p, proof = paths(i)
    r = readj(proof)
    require(
        r["sample"] == PUBLIC[i] and r["file"] == sha(p) and r["inputs"] == sign(inputs(i)),
        "Update stromal context",
    )
    a = pd.read_parquet(p)
    require(
        len(a) == r["cells"] and a.fib_call.all() and a.label.eq("matrix").sum() == r["overlap"],
        "Mixed stromal gates",
    )
    return a


if __name__ == "__main__":
    main()
