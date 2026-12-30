"""Common locked inputs and provenance for the blood-wall neighborhood analyses."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, writej

from ..core import CACHE, OUT, ROOT, SAMPLES, private
from ..response.base import BASE as RESPONSE
from ..response.base import WORK as RWORK
from ..response.base import check, load_cells, sign
from ..response.location import guarded

HERE = Path(__file__).resolve().parent
RESULTS = OUT / "perivascular"
WORK = CACHE / "perivascular"
PLAN = readj(HERE / "plan.json")
PRIMARY = RESPONSE / "verification.json"
SIDES = dict(zip(SAMPLES, ("S", "R"), strict=True))
BANDS = ["near", "middle", "outer", "distal"]
VARIANTS = ("base", "direct", "multi", "four", "clip", "strict", "immune", "held", "dual", "alternative")
REGIONS = ("main", "inner100", "panel_b")


def setup(name=None):
    for base in (RESULTS, WORK):
        private(base)
        if name is not None:
            private(base / name)


def sample():
    name = SAMPLES[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    setup(name)
    return name


def bands(distances):
    return np.searchsorted(PLAN["bands"], distances, side="left")


def fields(x, y, width=200, shift=0):
    a, b = ((np.floor((np.asarray(z) + shift) / width)).astype("i8") for z in (x, y))
    require(a.min() >= 0 and b.min() >= 0 and a.max() < 1000, "Field range")
    return b * 1000 + a


def blocks(c):
    return fields(c.x_um, c.y_um, PLAN["block_um"])


def cells(name):
    v = readj(PRIMARY)
    audit = RESPONSE / "audit.json"
    require(
        v["status"] == "verified"
        and v["study"] == "yummer-response-1"
        and v["inputs"][str(audit.relative_to(ROOT))] == sha(audit),
        "Response chain",
    )
    c = load_cells(name)
    labels, paths = guarded(name, c)
    inputs = readj(audit)["inputs"]
    paths.extend([RWORK / name / k for k in ("reads.npz", "cells.parquet")])
    require(all(inputs.get(p) == v for p, v in sign(paths).items()), "Changed cell file")
    frame = pd.read_parquet(OUT / name / "base/calls.parquet").set_index(
        "cell_id", verify_integrity=True
    )
    ca = frame.call.reindex(c.cell_id)
    require(np.array_equal(c.main, ca.notna()), "Call support mismatch")
    c["source"] = ca.eq("blood").to_numpy()
    c["ambiguous"] = ca.eq("uncertain").to_numpy()
    c["guard"] = labels
    return c


def save(stage, outputs, sources, name=None, cache=(), **extra):
    folder = RESULTS / name if name else RESULTS
    src = [HERE / "base.py", HERE / "plan.json", HERE / (stage + ".py"), PRIMARY, *sources]
    rec = dict(
        study=PLAN["study"],
        status="verified",
        sample=name,
        stage=stage,
        job=os.environ.get("SLURM_JOB_ID"),
        files=sign(outputs),
        inputs=sign(src),
        cache=sign(cache),
        **extra,
    )
    writej(folder / (stage + ".json"), rec)


def prior(stage, name=None):
    f = (RESULTS / name if name else RESULTS) / (stage + ".json")
    r = readj(f)
    require(
        r["study"] == PLAN["study"]
        and r["sample"] == name
        and r["stage"] == stage
        and r["status"] == "verified",
        "Invalid run record",
    )
    for field in ("inputs", "files", "cache"):
        check(r[field])
    return f


def load_dist(name, c):
    f = prior("geometry", name)
    with np.load(WORK / name / "distance.npz") as z:
        d = dict(z)
    require(
        np.array_equal(c.wall_um, d["base"]) and np.array_equal(c.multi_um, d["multi"]),
        "Mismatched wall distance",
    )
    return d, f
