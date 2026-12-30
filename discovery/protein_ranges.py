"""Isolated retrieval of the two immune stains for the 20 method A sections."""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from arborst import acquire
from arborst import qptiff as q
from arborst.common import DER, digest, hash_files, label, now, readj, require, sha, verify, writej
from visual_review.extract import Frozen

CACHE = Path("runs/cache/discovery/protein")
MARKERS = ("CD3e", "CD45")
SCANS = ("X0072771", "X0072869")
LEVEL = 1
TASKS = [(s, m) for s in SCANS for m in MARKERS]


def roster():
    f = Frozen()
    for key in ("common", "acquire", "qptiff", "warp", "xenium"):
        f.source(f"src/arborst/{key}.py")
    for name in ("info", *(f"files0{i}" for i in range(5))):
        f.source(f"data/raw/catalog/{name}.json")
    rows = [r for r in f.rows("manifests/folds.tsv") if r["role"] == "test" and r["design"] == "LODO"]
    require(
        len(rows) == len({r["section"] for r in rows}) == 20
        and len({r["donor"] for r in rows}) == 8
        and Counter(r["scan"] for r in rows) == dict(zip(SCANS, (7, 13), strict=True)),
        "Unexpected method A scope",
    )
    return f, sorted(rows, key=lambda r: r["section"])


def sources():
    return hash_files([Path(__file__), Path("visual_review/extract.py")])


@contextmanager
def private_ranges():
    """Only the range file paths change. Catalog and authenticated headers stay in place.

    Each Slurm task uses a separate process with serial file reads. The original
    qptiff module resolves partpath() dynamically through its module RAW value.
    """
    original = q.RAW
    require(original == acquire.RAW, "Nested range redirection")
    try:
        q.RAW = CACHE / "raw"
        yield
    finally:
        q.RAW = original


def overlaps(run, box):
    lo, hi = q.range_rows(run)
    return lo < math.ceil(box[3] / 2**LEVEL) and hi > math.floor(box[1] / 2**LEVEL)


def schedule(scan, marker):
    require((scan, marker) in TASKS, "Unexpected assay")
    f, rows = roster()
    p = f.source(acquire.header(scan))
    src = readj(f.source(acquire.receipt(p)))
    original = acquire.scan_file(scan)
    require(
        src["url"] == acquire.fileurl(original)
        and src["sha256"] == sha(p)
        and src["remote_size"] == original["Size"]
        and bool(src["etag"]),
        "Unexpected scan source",
    )
    entries = [
        r
        for r in f.rows("manifests/akoya_channels.tsv")
        if r["scan"] == scan and int(r["level"]) == LEVEL and r["marker"] == marker
    ]
    meta = q.channels(scan)[LEVEL, marker]
    require(
        len(entries) == 1
        and int(entries[0]["ifd"]) == meta["ifd"]
        and meta["orientation"] == 1
        and meta["level"] == LEVEL
        and meta["marker"] == marker
        and 1.0 <= meta["pixel_um"] < 1.02
        and meta["compressed_bytes"] <= 450_000_000,
        "Check the channel identity, orientation, scale or size",
    )
    boxes = [
        readj(f.source(DER / "registration" / r["section"] / "transform.json"))["akoya_box_level0_px"]
        for r in rows
        if r["scan"] == scan
    ]
    plan = [r for r in q.pieces(scan, LEVEL, marker) if any(overlaps(r, b) for b in boxes)]
    require(
        plan
        and all(0 <= r["start"] < r["end"] <= src["remote_size"] for r in plan)
        and sum(r["end"] - r["start"] for r in plan) <= meta["compressed_bytes"]
        and len({q.partpath(r) for r in plan}) == len(plan),
        "Bad range plan",
    )
    return plan, src, meta, f.inputs


def location(scan, marker):
    require((scan, marker) in TASKS, "Unexpected assay")
    return CACHE / f"{scan}_{marker}.json"


def counts(plan):
    return {"strips": len(plan), "bytes": sum(r["end"] - r["start"] for r in plan)}


def fetch(scan, marker, dry=False):
    plan, src, meta, pins = schedule(scan, marker)
    print(scan, marker, counts(plan), flush=True)
    if dry:
        return
    paths = {}
    with private_ranges():
        for g in q.groups(plan):
            q.fetch_group(g)
        for r in plan:
            p = q.partpath(r)
            receipt = acquire.receipt(p)
            item = readj(receipt)
            require(
                all(item[k] == src[k] for k in ("url", "etag", "remote_size"))
                and item["start"] == r["start"]
                and item["end"] == r["end"]
                and p.stat().st_size == item["bytes"] == r["end"] - r["start"],
                "Range receipt mismatch",
            )
            paths[label(p)] = item["sha256"]
            paths[label(receipt)] = sha(receipt)
    verify(paths)
    verify(pins)
    record = {
        "scan": scan,
        "marker": marker,
        "channel": meta,
        "plan": plan,
        "source": src,
        "inputs": pins,
        "files": paths,
        "acquisition": sources(),
        "job": os.getenv("SLURM_JOB_ID"),
        "utc": now(),
    }
    writej(location(scan, marker), {**record, "digest": digest(record)})
    print("Verified", scan, marker, counts(plan))


def checked(scan, marker, box=None):
    path = location(scan, marker)
    rec = readj(path)
    require(rec.pop("digest") == digest(rec), "Corrupt range inventory")
    plan, src, meta, pins = schedule(scan, marker)
    require(
        rec["scan"] == scan
        and rec["marker"] == marker
        and rec["plan"] == plan
        and rec["source"] == src
        and rec["channel"] == meta
        and rec["inputs"] == pins
        and rec["acquisition"] == sources(),
        "Changed acquisition inputs",
    )
    subset = [r for r in plan if box is None or overlaps(r, box)]
    require(subset, "Requested region lacks image strips")
    with private_ranges():
        paths = [q.partpath(r) for r in subset]
        paths += [acquire.receipt(p) for p in paths]
    verify({label(p): rec["files"][label(p)] for p in paths})
    return subset, sha(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "fetch", "verify"))
    action = parser.parse_args().action
    if action == "list":
        for task in TASKS:
            fetch(*task, dry=True)
    elif action == "verify":
        for task in TASKS:
            print(task, checked(*task)[1])
    else:
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
        require(0 <= task_id < len(TASKS), "Unexpected array task")
        fetch(*TASKS[task_id])
