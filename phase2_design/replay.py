"""Offline reconstruction of audit summaries from authenticated holdings and private worker records."""

import os

from arborst.common import writej

from . import (
    alternatives,
    arcs,
    audit_injury,
    catalogs,
    diagnostic,
    distance,
    il23_catalog,
    local,
    pairing,
    points,
    steele_overlap,
    support,
)
from .freeze import CACHE, LOG, OUT, ROOT, check, read, require, sha

SKIN = ROOT / "runs/cache/phase2_lit/skin"
TASKS = {
    "support": lambda: support.combine(True),
    "diagnostic": diagnostic.collect,
    "points": points.collect,
    "arcs": arcs.collect,
    "distance": distance.collect,
    "alternatives": alternatives.collect,
    "normal": lambda: catalogs.normal(False),
    "melanoma": lambda: catalogs.melanoma(False),
    "injury": lambda: audit_injury.audit(False),
    "il23_inventory": lambda: il23_catalog.audit(SKIN),
    "steele_overlap": lambda: steele_overlap.audit(SKIN),
    "local": local.collect,
    "pairing": pairing.collect,
}


def run(i):
    check()
    k = list(TASKS)[i]
    target = OUT / (k + ".json")
    saved = sha(target)
    values = TASKS[k]()
    require(values is None or values == read(target), k + " differs from the saved result")
    require(saved == sha(target), "Replay attempted to replace " + k)
    writej(
        CACHE / "replay" / (k + ".json"),
        {
            "name": k,
            "sha256": saved,
            "code": sha(__file__),
            "job": os.getenv("SLURM_ARRAY_JOB_ID"),
            "task": i,
        },
    )
    print("Verified", k, saved)


def collect():
    entries = []
    for i, k in enumerate(TASKS):
        r = read(CACHE / "replay" / (k + ".json"))
        require(
            r["name"] == k
            and r["task"] == i
            and r["code"] == sha(__file__)
            and r["sha256"] == sha(OUT / (k + ".json")),
            "Incomplete replay",
        )
        entries.append(r)
    receipt = {
        "status": "verified",
        "code": sha(__file__),
        "outputs": {q["name"]: q["sha256"] for q in entries},
        "scope": "Replayed the frozen summaries. Metadata from existing caches, numerical aggregations from private worker outputs and analytical sign thresholds from the formula. No outcome estimation or external requests.",
    }
    dest = LOG / "replay.json"
    if dest.exists():
        require(receipt == read(dest), "Verify changed replay")
    else:
        writej(dest, receipt)
    print("Replayed", len(entries), "technical summaries", sha(dest))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
