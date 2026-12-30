"""Rebuild the cell-type and neighborhood sums used by the branch's RNA summaries."""

import os

import numpy as np
from scipy import sparse

from arborst.common import require, sha, writej

from . import atlas, regions, replay
from .sources import CACHE

DIR = CACHE / "bulk"
LEVELS = [
    "BEC",
    "LEC",
    "Pericyte",
    "SMC",
    "F1",
    "F2",
    "F2/3",
    "F3",
    "Fib_other",
    "T",
    "Mac",
    "DC",
    "Mast",
    "KC",
    "Sweat",
    "Schwann",
    "Melanocyte",
    "KC_adnexal",
]


def build(sid):
    c = replay.cells(sid, ["row"])
    q, x = atlas.load(sid)
    require(np.array_equal(c.row, q.row), "Raw count misalignment")
    masks = {k: (c.broad == k).to_numpy() for k in LEVELS}
    base = ((c.depth > 0) & (c.depth <= 400) & (c.n4 >= 2) & (c.gap_um <= 15)).to_numpy()
    for target, eligible in [
        ("Venule", c.fine.isin(regions.P["venular"])),
        ("Pericyte1", c.fine == "Pericyte1"),
        ("F1", c.broad == "F1"),
    ]:
        m = base & eligible.to_numpy()
        masks[target + "_rich"] = m & (c.t4 >= c.n4).to_numpy()
        masks[target + "_free"] = m & (c.t4 == 0).to_numpy()
    ec = c.broad == "BEC"
    for key, lim in {
        "top": (c.depth > 0) & (c.depth <= 200),
        "deep": (c.depth > 200) & (c.depth <= 800),
        "full": c.depth > 0,
    }.items():
        masks[key + "_all"] = (ec & lim).to_numpy()
        masks[key + "_cap"] = ((c.fine == "VE4_Cap") & lim).to_numpy()
        masks[key + "_ven"] = (c.fine.isin(regions.P["venular"]) & lim).to_numpy()
    g = sparse.csr_matrix(np.array(list(masks.values()), np.int64))
    summed = (g @ x).toarray()
    require(np.array_equal(summed.sum(1), g @ c.total.to_numpy()), "Inconsistent pseudobulk")
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / f"{sid}.npz"
    np.savez_compressed(path, labels=np.array(list(masks)), n=np.array(g.sum(1)).ravel(), counts=summed)
    writej(
        path.with_suffix(".json"),
        {"job": os.getenv("SLURM_ARRAY_JOB_ID"), "sha256": sha(path), "cells": len(c)},
    )
    print(sid, len(c), summed.shape, flush=True)


def collect():
    sel = [r for r in atlas.rows() if r["cohort"] == "primary"]
    out = {}
    for r in sel:
        sid = r["sid"]
        with np.load(DIR / f"{sid}.npz", allow_pickle=False) as z:
            require(
                len(z["labels"]) == len(z["counts"]) == len(z["n"]) and z["counts"].shape[1] == 4993,
                "Wrong features",
            )
            for k, n, x in zip(z["labels"], z["n"], z["counts"], strict=True):
                out[sid, str(k)] = (int(n), x)
    return sel, out


if __name__ == "__main__":
    os.umask(0o077)
    ids = [r["sid"] for r in atlas.rows() if r["cohort"] == "primary"]
    for sid in ids[int(os.environ["SLURM_ARRAY_TASK_ID"]) :: 10]:
        build(sid)
