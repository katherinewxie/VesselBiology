"""Shared, auditable inputs. Never modify the two Xenium output directories."""

import os
from pathlib import Path

import numpy as np

from arborst.common import load_yaml, readj, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "runs/cache/yummer"
OUT = ROOT / "results/yummer"
PLAN = readj(HERE / "plan.json")
SAMPLES = PLAN["order"]
RULE = PLAN["rule"]
CHECKS = PLAN["checks"]
CONTEXT = PLAN["context"]
CALL_GENES = [g for k in ("core", "blood", "exclude") for g in RULE[k]]
GENES = list(
    dict.fromkeys(CALL_GENES + [g for group in (*CHECKS.values(), *CONTEXT.values()) for g in group])
)
DAPI = "morphology_focus/ch0000_dapi.ome.tif"


def private(folder):
    os.umask(0o077)
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    require((folder.stat().st_mode & 0o077) == 0, f"Restrict permissions for {folder}")
    return folder


def task():
    return int(os.environ["SLURM_ARRAY_TASK_ID"])


def raw(sample):
    require(sample in SAMPLES, "Unknown sample")
    base = Path(os.environ["YUMMER_ROOT"])
    (folder,) = base.glob(f"output-*__{sample}__*")
    (workbook,) = base.glob("metadata_Tumor*.xlsx")
    return folder, workbook


def protocol():
    path = ROOT / "configs/protocol.yaml"
    lock = readj(ROOT / "results/geometry_lock.json")
    require(sha(path) == lock["protocol_sha256"], "Stage I protocol differs from geometry lock")
    gaps = [value for k, value in lock["choices"].items() if k.startswith("lo_")]
    require(gaps == [8] * 8, "Unexpected donor-fold gaps")
    cfg = load_yaml(path)
    require(
        cfg["grid"]["pitch_um"] == 1 and cfg["profiles"]["min_wall_um2"] == 12,
        "Check grid or profile filters",
    )
    return cfg


def flags(df, genes, n=2, count=3):
    a = df[genes].to_numpy()
    return ((a > 0).sum(1) >= n) & (a.sum(1) >= count)


def calls(df, mode="base"):
    """Project the fixed Q20 test onto measured genes, with no zero imputation."""
    core = df[RULE["core"]].to_numpy()
    n, k = core.sum(axis=1), (core > 0).sum(axis=1)
    pan = df[RULE["pan"]].sum(axis=1).to_numpy() > 0
    extra = df[RULE["blood"]].sum(axis=1).to_numpy() > 0
    prox, flt, pdpn, lyve = df[RULE["exclude"]].to_numpy().T > 0
    competing = (prox & (flt | pdpn | lyve)) | (flt & pdpn)
    plausible = (k >= 2) | (n >= 3) | competing
    eligible = (k >= 2) & (n >= 3) & pan & ((n >= 4) | extra)
    blood = eligible & ~prox & ~competing
    if mode == "strict":
        blood &= k >= 3
    elif mode == "immune":
        blood &= ~flags(df, CHECKS["immune_mix"], count=2)
    elif mode == "held":
        blood &= flags(df, CHECKS["held"], n=1, count=1)
    elif mode == "dual":
        blood &= (df.Pecam1.to_numpy() > 0) & (df.Cdh5.to_numpy() > 0)
    else:
        require(mode == "base", "Unregistered call")
    return np.select([blood, plausible], ["blood", "uncertain"], "other")


def hashes(folder, files):
    return {f: sha(folder / f) for f in files}


def check(folder, record):
    require(hashes(folder, record) == record, f"Changed measurements in {folder}")
