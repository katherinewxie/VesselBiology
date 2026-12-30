"""Experiment boundaries, digests and cache paths independent of the released maps."""

from __future__ import annotations

import os
from pathlib import Path

from arborst.common import hash_files, now, readj, require, sha, verify, writej

SRC = Path("rna_review")
PLAN = SRC / "plan.json"
REC = Path("runs/rna_review/v1")
OUT = Path("results/rna_review")
CACHE = Path("runs/cache/rna_review/v1")
LOCK = REC / "plan.json"
MODEL = OUT / "profiles.npz"
FIT = REC / "fit.json"
GEO = REC / "geometry.json"
NEURAL = REC / "neural.json"
FREEZE = REC / "freeze.json"
EVALUATION = REC / "evaluation.json"
GEOMETRY = ("U", "A", "R", "AR", "AM")
NETS = ("G", "H", "GR", "HR")
METHODS = (*GEOMETRY, *NETS)
COMPARISONS = readj(PLAN)["evaluation"]["pairs"]


def task_index():
    return int(os.environ["SLURM_ARRAY_TASK_ID"])


def stamp():
    return {
        "created": now(),
        "job": os.getenv("SLURM_JOB_ID", "local"),
        "task": os.getenv("SLURM_ARRAY_TASK_ID"),
    }


def save_once(path, body):
    if path.exists():
        require(readj(path) == body, f"Preserve the existing receipt {path}")
    else:
        writej(path, body)


def plan():
    row = readj(LOCK)
    verify(row["inputs"])
    require(row["plan_sha256"] == sha(PLAN), "Changed RNA plan")
    return readj(PLAN)


def lock():
    from arborst.common import digest
    from renewal.base import plan_check

    from .sources import inventory

    roster, target, _ = inventory()
    plan_check()
    spec = readj(PLAN)
    require(
        spec["profile_fit"]["profile_donors"] == sorted({r["donor"] for r in roster.values()}),
        "Profile donor mismatch",
    )
    require(tuple(k for k in spec["geometry"] if k in GEOMETRY) == GEOMETRY, "Wrong geometry roster")
    # Include upstream release decisions as guardrails, never as model features.
    paths = [
        PLAN,
        "configs/protocol.yaml",
        "manifests/folds.tsv",
        "renewal/plan.json",
        "renewal/proxy.json",
        "blood_review/predict.py",
        "results/geometry_lock.json",
        "results/decision.json",
        "runs/verification.sha256",
        "runs/biology/admissibility.json",
        "runs/renewal/evaluation.json",
        "runs/renewal/freeze.json",
        "runs/renewal/plan.json",
        "discovery/atlas_data.py",
        "discovery/labels.py",
    ]
    doc = {
        "inputs": hash_files([Path(p) for p in paths]),
        "plan_sha256": sha(PLAN),
        "training_roster_sha256": digest(roster),
        "sections": target.section.to_list(),
        "evaluation_donors": sorted(set(target.donor)),
        "previously_reviewed": True,
        "patient_use": False,
    }
    save_once(
        LOCK, dict(**doc, **(stamp() if not LOCK.exists() else {k: readj(LOCK)[k] for k in stamp()}))
    )
    print("Locked", doc["plan_sha256"])


if __name__ == "__main__":
    lock()
