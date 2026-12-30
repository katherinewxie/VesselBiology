"""Reconcile molecule-based and whole-cell neighborhoods on the same selection."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely as sg

from arborst.common import writej
from stage2_review.regions import polies

from .diagnostic import label_groups
from .freeze import ATLAS, CACHE, OUT, check, read, require, sha
from .support import paths, roster

SPEC = Path(__file__).with_name("points.json")
BASE = CACHE / "points"


def design():
    plan = check()
    spec = read(SPEC)
    require(spec["diagnostic"] == sha(OUT / "diagnostic.json"), "Changed starting data")
    return plan, spec


def tally(tx, shapes, groups, edges):
    points = sg.points(tx.x_location, tx.y_location)
    arm = groups.reindex(shapes.index, fill_value=4).to_numpy()
    arr = shapes.to_numpy()
    owner = shapes.index.get_indexer(tx.cell_id)
    require(np.all((owner < 0) == tx.cell_id.eq("UNASSIGNED").to_numpy()), "Missing assigned cell")
    labels = np.where(owner >= 0, arm[owner], 5)
    raw = np.ones(len(tx), bool)
    anchors = arr[arm == 0]
    distances = np.full(len(tx), np.inf)
    if len(anchors):
        distances = sg.distance(points, anchors[sg.STRtree(anchors).nearest(points)])
    shell = np.searchsorted(edges, distances, side="left")
    nuclear = (owner >= 0) & (tx.overlaps_nucleus.to_numpy() > 0)
    inside = (
        nuclear & sg.contains(arr[owner], points) & (sg.distance(sg.boundary(arr[owner]), points) >= 1)
    )
    unique = inside.copy()
    if inside.any():
        i, j = sg.STRtree(arr).query(points[inside], predicate="dwithin", distance=1)
        positions = np.where(inside)[0][i]
        unique[positions[j != owner[positions]]] = False
    return {
        key: np.bincount((shell * 6 + labels)[keep], minlength=(len(edges) + 1) * 6).reshape(-1, 6)
        for key, keep in (
            ("assigned_and_unknown", raw),
            ("nuclear_interior1", inside),
            ("no_competitor", unique),
        )
    }


def run(part):
    os.umask(0o077)
    plan, spec = design()
    records, bundles = roster()
    tables = paths()
    for idx in range(part, len(bundles), 10):
        b = bundles[idx]
        pp, h1 = tables[b, "cell_boundaries.parquet"]
        tp, h2 = tables[b, "transcripts.parquet"]
        require(sha(pp) == h1 and sha(tp) == h2, "Acquisition changed")
        tx = pq.read_table(
            tp,
            columns=["cell_id", "x_location", "y_location", "overlaps_nucleus"],
            filters=[("feature_name", "=", "CCL19"), ("qv", ">=", 20)],
            use_threads=False,
        ).to_pandas()
        shapes, _ = polies(pd.read_parquet(pp, columns=["cell_id", "vertex_x", "vertex_y", "label_id"]))
        assignments = []
        for r in records:
            if r["bundle"] == b:
                d = ATLAS / "regions" / str(r["sid"])
                p = d / "cells.parquet"
                require(read(d / "stats.json")["cells_digest"] == sha(p), "Changed annotations")
                c = pd.read_parquet(p, columns=["cell_id", "broad", "fine"])
                assignments.append(pd.Series(np.minimum(label_groups(c, plan), 3), index=c.cell_id))
        groups = pd.concat(assignments, verify_integrity=True)
        require(groups.index.isin(shapes.index).all(), "Missing cell outlines")
        result = tally(tx, shapes, groups, spec["radii_um"])
        writej(
            BASE / f"{idx}.json",
            {"code": sha(__file__), "plan": sha(SPEC), "counts": result, "index": idx},
        )
        print("Reconciled", idx, len(tx))


def collect():
    _, spec = design()
    _, bundles = roster()
    rows = [read(BASE / f"{i}.json") for i in range(len(bundles))]
    require(
        all(
            r["index"] == i and r["code"] == sha(__file__) and r["plan"] == sha(SPEC)
            for i, r in enumerate(rows)
        ),
        "Source mismatch",
    )
    values = {key: np.sum([r["counts"][key] for r in rows], axis=0) for key in rows[0]["counts"]}
    support = read(OUT / "support.json")
    diag = read(OUT / "diagnostic.json")
    raw = values["assigned_and_unknown"]
    inner = values["nuclear_interior1"]
    require(
        raw.sum() == support["raw"]["raw"][0]
        and raw[:, -1].sum() == support["raw"]["unassigned"][0]
        and np.all(raw >= inner)
        and np.all(inner >= values["no_competitor"]),
        "Changed totals",
    )
    for key, counts in (("assigned", raw), ("nuclear_interior1", inner)):
        target = diag["masks"][key]["assigned"]
        require(
            counts.sum(axis=0)[:4].tolist() == target[:3] + [sum(target[3:])], "Different assignments"
        )
    obj = {
        "scope": spec["scope"],
        "plan": sha(SPEC),
        "code": sha(__file__),
        "acquisitions": len(rows),
        "counts": {k: v.tolist() for k, v in values.items()},
        "categories": spec["categories"],
        "radii_um": spec["radii_um"],
        "patient_effects": False,
    }
    out = OUT / "points.json"
    if out.exists():
        require(read(out) == obj, "Different point recount")
    else:
        writej(out, obj)
    print("Checked", sha(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
