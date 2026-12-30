"""Pool geometry-only receipts and export one anonymous, local-coordinate illustration."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import shapely

from arborst.common import digest, hash_files, require, sha, verify
from refinement import records

from . import allocation as trial
from . import geometry as geo

TILE = trial.OUT / "allocation_tile.json"
SUMMARY = trial.OUT / "allocation.json"
SIDE = 192


def windows(part):
    """Score windows by supported pixels and geometry alone, without cell locations."""
    candidates = []
    keep = np.flatnonzero(part.keep)
    if len(keep) < 2:
        return candidates
    polys = part.polys[keep]
    tree = shapely.STRtree(polys)
    left, right = tree.query(polys, predicate="dwithin", distance=65)
    for a, b in zip(left, right, strict=True):
        if a >= b:
            continue
        i, j = keep[a], keep[b]
        if part.table.support_component[i] != part.table.support_component[j]:
            continue
        pair = shapely.shortest_line(polys[a], polys[b])
        if pair.length < 12:
            continue
        middle = np.mean(shapely.get_coordinates(pair), axis=0)
        x, y = np.rint(middle - part.origin - SIDE / 2).astype(int)
        if min(x, y) < 0 or y + SIDE > part.labels.shape[0] or x + SIDE > part.labels.shape[1]:
            continue
        covered = np.mean(part.labels[y : y + SIDE, x : x + SIDE] == part.table.support_component[i])
        if covered < 0.85:
            continue
        start = part.origin + [x, y]
        crop = shapely.box(*start, *(start + SIDE))
        inside = tree.query(crop, predicate="intersects")
        complete = int(shapely.contains_properly(crop, polys[inside]).sum())
        if complete < 2:
            continue
        # Prefer compact examples with at least two intact neighboring walls.
        score = (len(inside) - complete, abs(3 - complete), -covered, abs(36 - pair.length), y, x)
        candidates.append((score, int(x), int(y)))
    return sorted(candidates)


def _bytes(x):
    return base64.b64encode(x.astype(np.uint8).tobytes()).decode("ascii")


def tile(part, cells, x, y):
    """Query full-section geometry before cropping. Show off-screen owners explicitly."""
    require(
        part.pitch == 1
        and min(x, y) >= 0
        and x + SIDE <= part.labels.shape[1]
        and y + SIDE <= part.labels.shape[0],
        "Off-grid illustration",
    )
    start = part.origin + [x, y]
    crop = shapely.box(*start, *(start + SIDE))
    visible = np.flatnonzero(part.keep & shapely.intersects(part.polys, crop))
    require(len(visible) >= 2, "Too few walls in the illustration")
    row, col = np.indices((SIDE, SIDE))
    pixel_xy = part.coords(row.ravel() + y, col.ravel() + x)
    pixel = part.query(pixel_xy)
    xy = cells[["x_um", "y_um"]].to_numpy(float)
    xy = xy[np.all((xy >= start) & (xy < start + SIDE), axis=1)]
    point = part.query(xy)
    chosen = point.owner >= 0
    eligible = pixel.owner >= 0
    # Number visible walls from left to right, then any additional off-screen owners.
    ids = set(visible) | set(pixel.owner[eligible]) | set(point.owner[chosen])
    require(len(ids) < 255, "Too many walls in display window")
    order = sorted(ids, key=lambda i: (i not in visible, part.table.x_um[i], part.table.y_um[i], i))
    indices = np.zeros(len(part.polys), dtype=np.uint8)
    indices[order] = np.arange(1, len(order) + 1)
    walls = []
    for i in order:
        clipped = shapely.intersection(part.polys[i].boundary, crop)
        lines = [
            (np.asarray(line.coords) - start).tolist()
            for line in shapely.get_parts(clipped)
            if line.geom_type in ("LineString", "LinearRing") and line.length > 0
        ]
        walls.append(
            {
                "id": int(indices[i]),
                "paths": lines,
                "complete": bool(crop.contains_properly(part.polys[i])),
            }
        )
    owner, shell, excluded = [np.zeros(len(pixel_xy), np.uint8) for _ in range(3)]
    owner[eligible] = indices[pixel.owner[eligible]]
    shell[eligible] = 1 + np.searchsorted(geo.CUTS, pixel.distance[eligible], side="left")
    excluded[~eligible] = -pixel.owner[~eligible]
    require((eligible == (owner > 0)).all() and (eligible == (shell > 0)).all(), "Bad owner display")
    points = []
    for i in np.flatnonzero(chosen):
        profile = point.owner[i]
        projection = shapely.shortest_line(shapely.Point(xy[i]), part.polys[profile].boundary)
        target = shapely.get_coordinates(projection)[-1]
        require(
            abs(float(np.linalg.norm(target - xy[i])) - point.distance[i]) <= trial.TOLERANCE,
            "Changed exterior projection",
        )
        u, v = xy[i] - start
        wx, wy = target - start
        points.append(
            {
                "x": float(u),
                "y": float(v),
                "wx": float(wx),
                "wy": float(wy),
                "id": int(indices[profile]),
                "d": float(point.distance[i]),
            }
        )
    points.sort(key=lambda r: (r["y"], r["x"], r["id"]))
    return {
        "scope": "geometry_only",
        "method": "A",
        "side": SIDE,
        "pitch_um": 1,
        "coordinates": "Crop-local x right, y down in µm from upper left. No source identifiers.",
        "encoding": "Base64 unsigned bytes in row-major order. Zero owner and shell mean excluded.",
        "owner": _bytes(owner),
        "shell": _bytes(shell),
        "excluded": _bytes(excluded),
        "shell_names": ["excluded", *geo.SHELLS],
        "exclusion_names": ["assigned", *(geo.REASONS[-i] for i in range(1, 5))],
        "walls": walls,
        "cells": points,
        "assigned_pixels": int(eligible.sum()),
        "primary_pixels": int(((shell > 0) & (shell <= 2)).sum()),
        "primary_cells": sum(p["d"] <= 40 for p in points),
        "note": (
            "Only assigned, unlabeled centroids are shown. The nearest wall may lie beyond the crop. "
            "A wall with no drawn path is off screen. Assignments were computed before cropping."
        ),
    }


def illustration(roster, base_logs):
    for row, log in zip(roster, base_logs, strict=True):
        frozen = trial.Frozen()
        profiles, cells, mask, origin = trial.load(frozen, row)
        require(all(log["inputs"][k] == h for k, h in frozen.inputs.items()), "Different tile inputs")
        part = geo.Partition(profiles, mask, section="unlabeled", origin_um=origin)
        require(part.keep.sum() == log["totals"]["assigned_profiles"], "Different wall support")
        proposals = windows(part)
        if proposals:
            _, x, y = proposals[0]
            return tile(part, cells, x, y)
    raise ValueError("No section supplied a suitable illustration")


def _sum(rows):
    require(rows and all(r.keys() == rows[0].keys() for r in rows), "Incompatible allocation schemas")
    return {key: sum(r[key] for r in rows) for key in rows[0]}


def pool(logs):
    totals = _sum([doc["totals"] for doc in logs])
    shells = {k: _sum([doc["shells"][k] for doc in logs]) for k in geo.SHELLS}
    sensitivity = {k: _sum([doc["sensitivity"][k] for doc in logs]) for k in trial.VARIANTS}
    accuracy = {}
    for kind in ("cells", "pixels"):
        rows = [doc["accuracy"][kind] for doc in logs]
        accuracy[kind] = {**_sum(rows), "max_error_um": max(r["max_error_um"] for r in rows)}
        require(
            accuracy[kind]["checked"] == accuracy[kind]["agreed"] > 0
            and accuracy[kind]["max_error_um"] <= trial.TOLERANCE,
            "Unverified nearest assignment",
        )
    for row in [totals, *sensitivity.values()]:
        for unit in ("cells", "pixels"):
            total = row["input_cells" if unit == "cells" else "grid_pixels"]
            rejected = sum(row[f"{reason}_{unit}"] for reason in geo.REASONS.values())
            require(total == rejected + row[f"assigned_{unit}"], "Overlapping technical allocation")
            require(row[f"primary_{unit}"] <= row[f"assigned_{unit}"], "Band allocation mismatch")
        require(
            row["input_profiles"] == row["assigned_profiles"] + row["censored_profiles"]
            and row["assigned_pixels"] == row["eligible_area_um2"],
            "Profile accounting mismatch",
        )
    for row in sensitivity.values():
        require(
            row["common_cells"] + row["lost_cells"] == totals["assigned_cells"]
            and row["common_cells"] + row["added_cells"] == row["assigned_cells"]
            and row["changed_band"] == row["entered_band"] + row["left_band"]
            and row["changed_band"] <= row["near_either"] <= row["common_cells"]
            and row["near_changed_owner"] <= row["changed_owner"] <= row["common_cells"]
            and row["input_cells"] == totals["input_cells"]
            and row["viable_area_um2"] == totals["viable_area_um2"],
            "Inconsistent perturbation totals",
        )
    require(
        sum(r["n_cells"] for r in shells.values()) == totals["assigned_cells"]
        and sum(r["area_um2"] for r in shells.values()) == totals["eligible_area_um2"]
        and sum(shells[k]["n_cells"] for k in geo.SHELLS[:2]) == totals["primary_cells"]
        and sum(shells[k]["area_um2"] for k in geo.SHELLS[:2]) == totals["primary_pixels"],
        "Shell totals do not reconcile",
    )
    return {"totals": totals, "shells": shells, "accuracy": accuracy, "sensitivity": sensitivity}


def finish():
    frozen, roster, pins = trial.setup()
    logs, hashes = [], []
    for i, row in enumerate(roster):
        path = trial.CACHE / f"{i:02d}.json"
        doc = records.receipt(path)
        src = f"data/derived/inputs/{row['section']}"
        expected = {
            *frozen.inputs,
            f"{src}/cells.parquet",
            f"{src}/support.npz",
            f"{src}/grid.json",
            f"data/derived/registration/{row['section']}/support.npz",
            *(row["path"] + "/" + p for p in ("profiles.json", "profiles.parquet", "masks.npz")),
        }
        require(
            doc["status"] == "verified"
            and doc["index"] == i
            and doc["sources"] == pins
            and set(doc["inputs"]) == expected
            and all(doc["inputs"][k] == frozen.inputs.get(k, frozen.bound.get(k)) for k in expected),
            "Missing or mixed geometry receipt",
        )
        logs.append(doc)
        hashes.append(sha(path))
    summary = pool(logs)
    display = illustration(roster, logs)
    pins.update(hash_files([Path("biology/allocation_tile.py")]))
    verify(pins)
    records.seal(TILE, display)
    records.seal(
        SUMMARY,
        {
            "status": "verified",
            "scope": "geometry_only",
            "stage_ii_allowed": False,
            "method": "A",
            "design": "LODO",
            "sections": len(roster),
            "donors": len({r["donor"] for r in roster}),
            "seed": trial.SEED,
            "sources": pins,
            "outputs": hash_files([TILE]),
            "private_receipts_sha256": digest(hashes),
            "tolerance_um": trial.TOLERANCE,
            "description": (
                "Technical stress check of unqualified archived contours and unlabeled centroids. "
                "Support intersects provisional dermis, registration and deployment coverage. "
                "These are pooled computational checks. No cell types or patient outcomes were analyzed."
            ),
            "sensitivity_design": (
                "Erode or dilate filled profiles by 1 µm or translate all contours by +2 µm in x. "
                "Censor vanished, intersecting and clipped profiles. Keep tissue and centroids fixed. "
                "Changes in band and ownership use cells retained in both allocations."
            ),
            **summary,
        },
    )
    print("Verified technical geometry for", len(roster), "sections", summary["accuracy"])


if __name__ == "__main__":
    finish()
