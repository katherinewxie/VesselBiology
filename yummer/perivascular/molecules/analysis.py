"""Shared counts and rate conventions. All intervals are descriptive spatial checks."""

import os

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, writej

from ...core import ROOT, check, hashes
from . import COMMON, HERE, MARKERS, TMP, relative

BANDS = ("0-25", ">25-50", ">50-100", ">100")
FINE = ("wall", ">0-10", ">10-25", ">25-50", ">50-100", ">100")
NEAR, FAR = [0, 1, 2], [4]


def divide(n, d):
    """Undefined denominators stay undefined. No correction for rare counts."""
    n, d = np.broadcast_arrays(np.asarray(n), np.asarray(d))
    return np.divide(n, d, out=np.full(n.shape, np.nan), where=d != 0)


def coarse(values):
    require(len(values) == 6, "Expected six distance bands")
    return np.stack([values[:3].sum(0), *values[3:]])


def arms(values, near=NEAR):
    return np.stack((values[near].sum(0), values[FAR].sum(0)))


def rate(values):
    """Accept one or many (..., 2, 2 + markers) arrays ordered by arm and endpoint."""
    count = values[..., 2:]
    per10k = divide(count, values[..., 1:2]) * 1e4
    permm2 = divide(count, values[..., :1]) * 1e6
    return per10k, permm2


def fold(rates):
    return divide(rates[..., 0, :], rates[..., 1, :])


def gradient(name, design, values, labels=MARKERS, weights=None):
    """The first two columns are area and relevant genic denominator, respectively."""
    if weights is None:
        sums = values
        per10k, permm2 = rate(values)
    else:
        require(
            values.ndim == 3 and len(values) == len(weights) and (weights > 0).all(), "Invalid weights"
        )
        sums = values.sum(0)
        per10k, permm2 = [np.average(z, axis=0, weights=weights) for z in rate(values)]
    require(sums.shape == (2, len(labels) + 2) and np.all(sums[:, :2] > 0), "No common support")
    return pd.DataFrame(
        {
            "sample": name,
            "design": design,
            "marker": list(labels),
            "near_area_um2": sums[0, 0],
            "far_area_um2": sums[1, 0],
            "near_genic": sums[0, 1],
            "far_genic": sums[1, 1],
            "near_count": sums[0, 2:],
            "far_count": sums[1, 2:],
            "near_per10k": per10k[0],
            "far_per10k": per10k[1],
            "delta_per10k": per10k[0] - per10k[1],
            "fold": fold(per10k),
            "near_mm2": permm2[0],
            "far_mm2": permm2[1],
            "delta_mm2": permm2[0] - permm2[1],
            "fold_area": fold(permm2),
            "sparse": sums[:, 2:].min(axis=0) < 20,
        }
    )


def bands(name, design, values, labels=MARKERS, fine=False):
    names = FINE if fine else BANDS
    if not fine:
        values = coarse(values)
    per10k, permm2 = rate(values)
    return pd.DataFrame(
        {
            "sample": name,
            "design": design,
            "band": np.repeat(names, len(labels)),
            "marker": list(labels) * len(names),
            "area_um2": np.repeat(values[:, 0], len(labels)),
            "genic": np.repeat(values[:, 1], len(labels)),
            "count": values[:, 2:].ravel(),
            "per10k": per10k.ravel(),
            "mm2": permm2.ravel(),
        }
    )


def upstream(name, step, files=None):
    folder = TMP / name
    path = folder / (step + ".json")
    rec = readj(path)
    require(rec["sample"] == name, "Cross-section receipt")
    for key in ["code", "inputs"]:
        check(ROOT, rec[key])
    checked = rec["files"] if files is None else {f: rec["files"][f] for f in files}
    check(folder, checked)
    return rec, {str(path.relative_to(ROOT)): sha(path)}


def finish(name, step, files, cache, inputs=None, extra_code=(), **details):
    folder = TMP / name
    code = [*COMMON, HERE / "analysis.py", HERE / (step + ".py"), *extra_code]
    writej(
        folder / (step + ".json"),
        {
            "sample": name,
            "job": os.environ["SLURM_JOB_ID"],
            "code": hashes(ROOT, relative(code)),
            "files": hashes(folder, files),
            "cache": cache,
            "inputs": inputs or {},
            **details,
        },
    )
