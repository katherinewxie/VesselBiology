"""Small utilities for the exploratory analysis. Keep all data local."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import now, readj, require, tsv, writej

from ..core import CACHE, OUT, SAMPLES, private
from ..response.base import check, sign

HERE = Path(__file__).resolve().parent
DEST = private(OUT / "gtpase")
WORK = private(CACHE / "gtpase")
PLAN = readj(HERE / "plan.json")
TARGETS = PLAN["targets"].split()
PANEL = list(dict.fromkeys(g for k in ("targets", "related", "leads") for g in PLAN[k].split()))
SEED = PLAN["seed"]
DRAW = PLAN["draws"]
SIDES = dict(zip(SAMPLES, "SR", strict=True))
SAMPLES_SKIN = [
    "UW P21",
    "UW P49",
    "SW PWD4",
    "SW PWD7",
    "LW PWD12",
    "LW PWD14",
    "LW FIB PWD18",
    "LW REG PWD18",
]
STUDIES = ["P20", "H20", "H20", "P20", "GJ19", "A20", "G20", "G20"]
COMPARISONS = PLAN["comparisons"]
FAMILIES = {
    "Epidermal": "BAS CYC HF SPN WO",
    "Fibroblast": "FIB",
    "Endothelial": "ENDO",
    "Pericyte": "PERI",
    "Melanocyte": "MEL",
    "Myeloid": "MAC DC pDC NEU LC",
    "T or NK": "TCELL NK",
    "Mast or basophil": "BASO MAST",
    "Dermal papilla": "DP",
    "Schwann": "SCH",
    "Smooth muscle": "SMC",
    "Skeletal muscle": "SKEL",
    "Other endothelium": "LYME",
    "Erythroid": "RBC",
}
LOOKUP = {k: label for label, keys in FAMILIES.items() for k in keys.split()}


def tab(name, frame):
    p = DEST / (name + ".tsv")
    tsv(pd.DataFrame(frame), p)
    return p


def loadtab(key):
    return pd.read_csv(DEST / (key + ".tsv"), sep="\t", keep_default_na=False, na_values=[""])


def finish(stage, paths, sources=(), cache=(), **extra):
    record = dict(
        study=PLAN["study"],
        status="verified",
        stage=stage,
        job=os.getenv("SLURM_JOB_ID", "local"),
        utc=now(),
        files=sign(paths),
        cache=sign(cache),
        inputs=sign([HERE / "base.py", HERE / "plan.json", *sources]),
        **extra,
    )
    writej(DEST / (stage + ".json"), record)
    print("Checked", stage, "files", len(record["files"]), flush=True)


def before(stage, cache=False):
    p = DEST / (stage + ".json")
    r = readj(p)
    require(
        r["stage"] == stage and r["study"] == PLAN["study"] and r["status"] == "verified",
        "Unexpected stage",
    )
    for key in ["files", "inputs"] + (["cache"] if cache else []):
        check(r[key])
    return p


def div(a, b, scale=1.0):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(scale * a, b, where=b != 0, out=np.full(a.shape, np.nan))


def bh(p):
    a = np.asarray(p)
    require(np.all((a >= 0) & (a <= 1)), "Non-finite probability")
    order = np.argsort(a)
    q = np.minimum.accumulate((a[order] * len(a) / np.arange(1, len(a) + 1))[::-1])[::-1]
    return np.minimum(1, q[np.argsort(order)])


def native_path():
    return Path(os.environ["SKIN_H5AD"])


def get_skin():
    with np.load(WORK / "skin_counts.npz") as z:
        return pd.read_parquet(WORK / "skin_obs.parquet"), pd.Index(z["genes"]), dict(z)


def get_spatial(side):
    with np.load(WORK / (side + "_native.npz")) as z:
        return pd.read_parquet(WORK / (side + "_obs.parquet")), pd.Index(z["genes"]), dict(z)


def which():
    idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
    return SAMPLES[idx], "SR"[idx]
