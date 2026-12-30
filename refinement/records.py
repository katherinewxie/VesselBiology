"""Bind new work to the registered inputs. No original outputs are rewritten."""

from __future__ import annotations

import hashlib
import os
import platform
import resource
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from arborst import design, frozen
from arborst.common import (
    DER,
    RES,
    RUN,
    digest,
    hash_files,
    label,
    now,
    readj,
    require,
    resolve,
    sha,
    verify,
    writej,
)

CODE = Path("refinement")
PLAN = CODE / "protocol.json"
OUT = RES / "refinement"
LOG = RUN / "refinement"
LOCAL = RUN / "cache" / "refinement"
LOCK = LOG / "plan.json"
PLAN_HASH = "2537dfab500d714e32e375e4c1aec8bc73391491d88c8259e45a0e0a2320f7e9"
PLAN_LOCK = "0e5ad5d54ece8e1d0531b8b5e64c6b39dd206d4356009dc094b84f24b252ab66"
METHODS = ("A", "B", "C", "D0", "D", "E", "F0", "F")
ARMS = {"C": ("D0", "D"), "E": ("F0", "F")}
PROFILE_FILES = {
    "masks.npz": "masks_sha256",
    "profiles.parquet": "profiles_sha256",
    "profiles.json": "metadata_sha256",
}


@lru_cache(maxsize=1)
def plan():
    require(sha(LOCK) == PLAN_LOCK and sha(PLAN) == PLAN_HASH, "This trial was already specified")
    record = readj(LOCK)
    verify(record["files"])
    p = readj(PLAN)
    for name, key in [
        ("runs/07.json", "previous_step07_sha256"),
        ("results/stage1_release.json", "previous_release_sha256"),
        ("configs/protocol.yaml", "original_protocol_sha256"),
    ]:
        require(record["files"][name] == p[key], "Unpinned parent release")
    require(tuple(p["methods"]) == METHODS and not p["stage_ii_allowed"], "Scope changed")
    return p


def folder(mode):
    require(mode in ("pilot", "full"), "Unknown scope")
    return OUT / "pilot" if mode == "pilot" else OUT


def job_index(index, count):
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1") if index is None else index)
    require(0 <= i < count, f"Expected an index between 0 and {count - 1}")
    return i


@lru_cache(maxsize=2)
def scope(mode="full"):
    """Read and authenticate all roles before using any prediction paths."""
    p = plan()
    cfg = design.protocol(mode)
    folds = design.folds(mode)
    ledger = frozen.read_lock(mode)
    frozen.check_design(ledger, folds, cfg, mode)
    upstream = {}
    parent = None
    for k in range(1, 8):
        path = RUN / ("pilot" if mode == "pilot" else "") / f"{k:02d}.json"
        rec = readj(path)
        require(
            rec["mode"] == mode and rec["stage"] == k and rec["parent_sha256"] == parent,
            "Invalid stage receipt chain",
        )
        parent = sha(path)
        for key, value in rec["output_hashes"].items():
            require(upstream.setdefault(key, value) == value, "Conflicting released digests")
    if mode == "full":
        require(parent == p["previous_step07_sha256"], "Original Step 07 is unverified")
    for f in ("frozen_predictions.tsv", "freeze.json"):
        path = frozen.root(mode) / f
        require(upstream[label(path)] == sha(path), "Unpinned prediction roster")
    keep = ledger[ledger.method.isin(["A", "B", "C"]) & ledger.variant.eq("base")].copy()
    role_keys = ["design", "fold", "role", "section", "donor"]
    idx = role_keys + ["method"]
    visible = folds.loc[folds.role.isin(["validation", "test"]), role_keys].copy()
    if mode == "pilot":
        keep = keep[keep.role.eq("test")]
        visible = folds[role_keys].assign(role="test")
    else:
        for design_name in ("LODO", "slide"):
            target = p["folds"][design_name]
            sub = folds[folds.design.eq(design_name)]
            require(sub.fold.nunique() == target["folds"], "Missing fold")
            for role in ("train", "validation", "test"):
                counts = sub[sub.role.eq(role)].groupby("fold").donor.nunique()
                require(
                    len(counts) == target["folds"] and counts.eq(target[role]).all(),
                    "Inconsistent donor assignments",
                )
    expected = visible.merge(pd.DataFrame({"method": ["A", "B", "C"]}), how="cross")
    require(
        not keep.duplicated(idx).any()
        and set(map(tuple, keep[idx].values)) == set(map(tuple, expected[idx].values)),
        "Baseline roster differs from the original split",
    )
    frozen.validate_binding(keep, upstream)
    return cfg, folds, keep, upstream


def tasks(role, mode="full"):
    """One task per fold-section pair. A section can occur in multiple inner folds."""
    _, _, table, _ = scope(mode)
    cols = ["fold", "section", "design", "role", "donor"]
    rows = table[table.role.eq(role) & table.method.eq("C")][cols].sort_values(cols)
    expected = 1 if mode == "pilot" else {"validation": 45, "test": 40}[role]
    require(len(rows) == expected, "Invalid fold by section count")
    return rows.to_dict("records")


def receipt(path):
    payload = readj(path)
    key = payload.pop("digest")
    require(digest(payload) == key, f"Invalid record {path}")
    return payload


def seal(path, payload):
    require("digest" not in payload, "Duplicate seal")
    writej(path, {**payload, "digest": digest(payload)})


def parquet(frame, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / path.name
        frame.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, path)


def sources(*names):
    return hash_files([PLAN, LOCK, CODE / "records.py", *(CODE / f"{n}.py" for n in names)])


def usage(start):
    return {
        "job": os.getenv("SLURM_JOB_ID"),
        "array": os.getenv("SLURM_ARRAY_JOB_ID"),
        "task": os.getenv("SLURM_ARRAY_TASK_ID"),
        "python": platform.python_version(),
        "completed": now(),
        "elapsed_s": time.monotonic() - start,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def standard(task, method, mode="full", *, probability=False):
    """Authenticate the original metadata and profiles, with optional C probabilities."""
    _, _, table, upstream = scope(mode)
    rows = table[
        table.method.eq(method)
        & table.fold.eq(task["fold"])
        & table.section.eq(task["section"])
        & table.role.eq(task["role"])
    ]
    require(len(rows) == 1, "No unique original map")
    row = rows.iloc[0]
    require(all(task[k] == row[k] for k in ("donor", "design")), "Wrong fold identity")
    path = resolve(row.path)
    meta = path / "profiles.json"
    require(sha(meta) == upstream[label(meta)], "Unverified metadata")
    details = readj(meta)
    require(
        details["section"] == task["section"] and details["method"] == method,
        "Baseline profile metadata mismatch",
    )
    hashes = {**details["sha256"], "profiles.json": upstream[label(meta)]}
    if probability:
        hashes["probability.npz"] = row.probability_sha256
    for k, v in hashes.items():
        f = path / k
        require(v == upstream[label(f)] == sha(f), f"Changed {method} map: {f}")
    return path


def fit_record(fold, mode):
    root = folder(mode) / "training" / fold / "E"
    rec = receipt(root / "fit.json")
    require(
        rec["refinement_protocol_sha256"] == PLAN_HASH
        and rec["method"] == "E"
        and rec["mode"] == mode
        and rec["fold"] == fold,
        "Mixed E input or configuration",
    )
    verify(rec["sources"])
    return rec


def ensemble(task, parent, mode):
    """Only A and the requested ensemble enter the probability-to-profile transform."""
    from . import shape

    cfg, _, _, upstream = scope(mode)
    section = task["section"]
    a = standard(task, "A", mode)
    if parent == "C":
        x = standard(task, parent, mode, probability=True)
    else:
        require(parent == "E", "Unknown neural ensemble")
        fit = fit_record(task["fold"], mode)
        matched = [m for m in fit["maps"] if m["role"] == task["role"] and m["section"] == section]
        require(
            len(matched) == 1 and all(matched[0][k] == v for k, v in task.items()),
            "Missing or mismatched E map",
        )
        x = folder(mode) / "predictions" / task["fold"] / "E" / section
        prob = x / "probability.npz"
        require(
            matched[0]["path"] == label(x)
            and matched[0]["probability_sha256"] == fit["hashes"][label(prob)] == sha(prob),
            "Unbound E probabilities",
        )
    info = DER / "network" / mode / "inputs" / section / "channels.json"
    require(sha(info) == upstream[label(info)], "Invalid source inputs")
    s = shape.load_section(a, x, cfg, mode=mode, section=section)
    expected = cfg["training"]["seeds"] if mode == "full" else [cfg["training"]["pilot_seed"]]
    require(s.seeds.tolist() == expected, "Missing seed or changed order")
    return s, hash_files([a / "profiles.json", x / "probability.npz", info])


def check_base(pred, directory):
    """Require an identical C replay on every section used for calibration or export."""
    with np.load(directory / "masks.npz", allow_pickle=False) as z:
        for k in ("masks", "unknown", "ids", "support"):
            require(np.array_equal(z[k], getattr(pred, k)), f"Baseline C {k} differs")
    serialized = pred.table.to_parquet(index=False, compression="zstd")
    require(
        hashlib.sha256(serialized).hexdigest() == sha(directory / "profiles.parquet"),
        "Baseline C profiles differ",
    )
