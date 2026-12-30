"""Pinned inputs, common paths and restricted caches for the blood-wall renewal."""

import os
from functools import lru_cache
from pathlib import Path

from arborst.common import (
    DER,
    MAN,
    RES,
    ROOT,
    RUN,
    hash_files,
    label,
    readj,
    readtsv,
    require,
    sha,
    verify,
)

SRC = ROOT / "renewal"
PLAN = SRC / "plan.json"
RECIPE = SRC / "proxy.json"
OUT = RES / "renewal"
REC = RUN / "renewal"
WORK = RUN / "cache" / "renewal"
TARGET = DER / "renewal"
PILOT = "R67770C1"


def index():
    return int(os.environ["SLURM_ARRAY_TASK_ID"])


def job():
    return os.environ.get("SLURM_JOB_ID", "foreground")


@lru_cache(None)
def release():
    hashes = {}
    for line in (RUN / "verification.sha256").read_text().splitlines():
        sha_, p = line.split(maxsplit=1)
        hashes[p] = sha_
    require(
        hashes["results/stage1_release.json"]
        == "a1721d5d701c35298a48a2ea63d5ca9c6d1ac9c2dd648213adacfa0a5c4b3398",
        "Stage I release changed",
    )
    return hashes


@lru_cache(None)
def stage(number, mode="full"):
    root = RUN if mode == "full" else RUN / "pilot"
    path = root / f"{number:02d}.json"
    require(mode in {"full", "pilot"} and sha(path) == release()[label(path)], "Receipt changed")
    return readj(path)


def locked(d, paths):
    files = {label(p): d[label(p)] for p in paths}
    verify(files)
    return files


def sections(mode="full"):
    locked(release(), [MAN / "folds.tsv"])
    folds = readtsv(MAN / "folds.tsv")
    tests = folds[(folds.role == "test") & (folds.design == "LODO")].sort_values("section")
    require(
        len(tests) == tests.section.nunique() == 20
        and tests.donor.nunique() == 8
        and not tests.donor.eq("BK22").any(),
        "Changed outer roster",
    )
    if mode == "pilot":
        return (
            folds[(folds.role == "development") & (folds.section == PILOT)]
            .iloc[:1]
            .reset_index(drop=True)
        )
    require(mode == "full", "Wrong mode")
    return tests.reset_index(drop=True)


def plan_check(*paths):
    rec = readj(REC / "plan.json")
    locked(rec["inputs"], [PLAN, RECIPE, *paths])
    return rec


def source_hashes(*extra):
    return hash_files([Path(__file__), *extra])
