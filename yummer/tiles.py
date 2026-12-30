"""Spatial accounting on the 1 µm lattice. Perform geometry before any tissue cuts."""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from arborst.common import readj, require, sha
from arborst.xenium import Grid

from .core import CACHE, CONTEXT, OUT, PLAN, ROOT, check, flags

STD = PLAN["standardize"]
# Numerator, scale. Denominator is supported tissue pixels, each one square micrometre.
METRICS = {
    "wall_pct": ("wall", 100),
    "direct_pct": ("direct", 100),
    "multi_pct": ("multi_wall", 100),
    "raw_pct": ("raw", 100),
    "unknown_pct": ("unknown", 100),
    "profile_mm2": ("profiles", 1e6),
    "multi_mm2": ("multi", 1e6),
    "ec_mm2": ("ec", 1e6),
    "cell_mm2": ("cells", 1e6),
    "closed_mm2": ("closed", 1e6),
    "contour_mm_mm2": ("contour", 1000),
    "near50_pct": ("near50", 100),
    "clear_multi_mm2": ("clear_multi", 1e6),
    "long_mm2": ("long", 1e6),
}
BALANCE = [
    "edge_um",
    "immune",
    "matrix",
    "epithelial",
    "pigment",
    "muscle",
    "fat",
    "cycling",
    "cell_mm2",
    "median_counts",
    "median_area",
]


def edge_distance(mask):
    # Padding makes crop edges count toward distance. Each distance is centre to centre.
    return cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]


@dataclass
class Anatomy:
    name: str
    grid: Grid
    cells: pd.DataFrame
    mask: np.ndarray
    edge: np.ndarray


def anatomy(sample, all_islands=False):
    folder = CACHE / sample
    meta = readj(folder / "intake.json")
    check(folder, meta["files"])
    check(ROOT, meta["software"])
    grid = Grid(**meta["grid"])
    cells = pd.read_parquet(folder / "cells.parquet")
    if not all_islands:
        cells = cells[cells.main].copy().reset_index(drop=True)
    with np.load(folder / "support.npz") as z:
        mask = z["all" if all_islands else "main"]
    require(mask.shape == tuple(grid.shape), "Mask and grid")
    for key, genes in CONTEXT.items():
        cells[key] = flags(cells, genes)
    return Anatomy(sample, grid, cells, mask, edge_distance(mask))


@dataclass
class Wall:
    receipt: dict
    table: pd.DataFrame
    ids: np.ndarray
    raw: np.ndarray
    unknown: np.ndarray
    calls: np.ndarray
    distance: np.ndarray


def prediction(a, variant="base", distances=True):
    folder = (OUT if variant == "base" else CACHE) / a.name / variant
    receipt = readj(folder / "receipt.json")
    check(ROOT, receipt["code"])
    check(folder, receipt["files"])
    require(receipt["inputs"] == sha(CACHE / a.name / "intake.json"), "Outdated inference")
    require(
        receipt["support_um2"] == a.mask.sum()
        and receipt["name"] == a.name
        and receipt["variant"] == variant,
        "Condition, mask or call variant changed",
    )
    with np.load(folder / "maps.npz") as z:
        ids, raw, unknown = z["ids"], z["raw"], z["unknown"]
    require(not ids[~a.mask].any(), "Wall outside support")
    table = pd.read_parquet(folder / "profiles.parquet")
    labels = pd.read_parquet(folder / "calls.parquet").set_index("cell_id").loc[a.cells.cell_id]
    calls = labels.call.to_numpy() == "blood"
    require(calls.sum() == receipt["n_calls"], "Cell keys for wall calls")
    distance = None
    if distances:
        distance = cv2.distanceTransform((ids == 0).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return Wall(receipt, table, ids, raw, unknown, calls, distance)


def by_pixel(image, width, offset):
    """Partition all pixels, retaining the supported parts of boundary squares."""
    first = [np.r_[0, np.arange(width - offset, n, width)] for n in image.shape]
    return np.add.reduceat(
        np.add.reduceat(image, first[0], axis=0, dtype=np.float64), first[1], axis=1
    ).ravel()


def frame(a, width=200, offset=0, mask=None):
    require(0 <= offset < width, "Invalid offset")
    support = a.mask if mask is None else mask
    require(not (support & ~a.mask).any(), "Tissue frame exceeds reconstruction support")
    shape = tuple((np.array(support.shape) + offset + width - 1) // width)
    row, col = np.indices(shape).reshape(2, -1)
    area = by_pixel(support, width, offset)
    pos = a.cells[["x_um", "y_um"]].to_numpy() - a.grid.origin
    px, py = np.floor(pos).astype(int).T
    code = ((py + offset) // width) * shape[1] + (px + offset) // width
    code[~support[py, px]] = -1
    valid = code >= 0
    d = pd.DataFrame(
        {
            "sample": a.name,
            "row": row,
            "col": col,
            "area": area,
            "x_um": a.grid.x0 + col * width - offset,
            "y_um": a.grid.y0 + row * width - offset,
            "width_um": width,
            "fill": area / width**2,
        }
    )
    d["edge_um"] = by_pixel(a.edge * support, width, offset) / np.maximum(area, 1)
    cells = a.cells[valid].groupby(code[valid])
    d["cells"] = cells.size().reindex(d.index, fill_value=0)
    d["cell_mm2"] = d.cells * 1e6 / np.maximum(area, 1)
    d["median_counts"] = cells.transcript_counts.median()
    d["median_area"] = cells.area_um2.median()
    d[list(CONTEXT)] = cells[list(CONTEXT)].mean()
    d["eligible"] = (d.fill >= STD["min_fraction"]) & (d.cells > 0)
    d["stratum"] = strata(d)
    require(int(d.area.sum()) == support.sum() and d.cells.sum() == valid.sum(), "Partition mismatch")
    return d, code


def strata(d, keys=("edge", "immune", "matrix", "epithelial")):
    groups = []
    for key in keys:
        values = d.edge_um if key == "edge" else d[key]
        levels = STD["edge_breaks_um"] if key == "edge" else STD[key + "_breaks"]
        groups.append(np.digitize(values, levels))
    return [".".join(map(str, t)) for t in zip(*groups, strict=True)]


def measure(a, w, frame_info, mask=None):
    before, code = frame_info
    d = before.copy()
    width = int(d.width_um.iloc[0])
    offset = int(a.grid.x0 - d.x_um.iloc[0])
    support = a.mask if mask is None else mask
    p = w.table
    nc = p.n_cells.to_numpy()
    d["ec"] = np.bincount(code[(code >= 0) & w.calls], minlength=len(d))
    wall = w.ids > 0
    for col, img in [
        ("wall", wall),
        ("raw", w.raw),
        ("direct", wall & w.raw),
        ("unknown", w.unknown),
        ("multi_wall", np.r_[False, nc >= 2][w.ids]),
    ]:
        d[col] = by_pixel(support & img, width, offset).astype(int)
    if w.distance is not None:
        d["near50"] = by_pixel(support & (w.distance <= 50), width, offset).astype(int)
    pos = p[["anchor_x_um", "anchor_y_um"]].to_numpy() - a.grid.origin
    x, y = np.floor(pos).astype(int).T
    take = support[y, x]
    pid = ((y + offset) // width) * (int(d.col.max()) + 1) + (x + offset) // width
    for key, weight in {
        "profiles": np.ones(len(p), int),
        "multi": nc >= 2,
        "closed": p.visible_lumen.to_numpy(),
        "clear_multi": (nc >= 2)
        & ~p.truncated.to_numpy()
        & ~p["flags"].str.contains("junction_uncertain").to_numpy(),
        "long": nc >= 4,
        "contour": p.length_um.to_numpy(),
    }.items():
        d[key] = np.bincount(pid[take], weights=weight[take].astype(float), minlength=len(d))
    for name, (num, scale) in METRICS.items():
        if num in d:
            d[name] = scale * d[num] / np.maximum(d.area, 1)
    if mask is None:
        for key, col in [
            ("wall_um2", "wall"),
            ("direct_um2", "direct"),
            ("n_profiles", "profiles"),
            ("n_multi", "multi"),
            ("n_calls", "ec"),
            ("polygon_um2", "raw"),
        ]:
            require(w.receipt[key] == d[col].sum(), f"Tile totals differ for {key}")
    return d[d.area > 0].copy().reset_index(drop=True)


def compute(d, weights=None):
    """A weighted sum of within-tile densities. Ordinary weights are the tissue areas."""
    area = d.area.to_numpy(float)
    if weights is None:
        weights = area
    weights = np.asarray(weights, float)
    require(weights.shape == area.shape and weights.min() >= 0 and weights.sum() > 0, "No shared area")
    use = weights > 0
    result = {
        k: float(np.average(d[k].to_numpy()[use], weights=weights[use])) for k in METRICS if k in d
    }
    result.update(
        tiles=int(use.sum()),
        area_mm2=float(area[use].sum() / 1e6),
        effective_tiles=float(weights.sum() ** 2 / (weights @ weights)),
    )
    return result


def balance(d, weights):
    w = np.asarray(weights, float)
    use = (w > 0) & d[BALANCE].notna().all(axis=1).to_numpy()
    return {k: float(np.average(d[k][use], weights=w[use])) for k in BALANCE}


def overlap(frames, *, minimum=STD["min_tiles_each"]):
    """Common stratum masses downweight bins supported mainly by one section."""
    parts = [d[d.eligible].groupby("stratum").area.agg(["sum", "size"]) for d in frames]
    summary = pd.concat(parts, axis=1, keys=["s", "r"]).fillna(0)
    a, b = summary.s["sum"], summary.r["sum"]
    good = (summary.s["size"] >= minimum) & (summary.r["size"] >= minimum)
    shared = (a * b / (a + b))[good]
    summary.columns = ["s_area", "s_tiles", "r_area", "r_tiles"]
    summary["weight"] = (shared / shared.sum()).reindex(summary.index, fill_value=0)
    summary = summary.reset_index()
    weights = []
    for d, part in zip(frames, parts, strict=True):
        ratio = shared / part["sum"]
        w = d.stratum.map(ratio).fillna(0).to_numpy() * d.area * d.eligible
        weights.append(np.asarray(w))
    require(np.isclose(weights[0].sum(), weights[1].sum()), "Unequal stratum masses")
    return weights, summary


def pairs(frames, technical=False):
    """Maximum-cardinality 1:1 caliper check with minimum standardized distance."""
    cols = ["edge_um", "immune", "matrix", "epithelial"]
    caliper = [100, 0.10, 0.10, 0.10]
    if technical:
        cols += ["cell_mm2", "median_counts"]
        caliper += [2500, 200]
    groups = [d.loc[d.eligible, cols] for d in frames]
    left, right = [z.to_numpy() / np.array(caliper) for z in groups]
    cost = cdist(left, right)
    blocked = cdist(left, right, metric="chebyshev") > 1 + 1e-10
    cost[blocked] = (min(cost.shape) + 1) * len(cols)
    i, j = linear_sum_assignment(cost)
    ok = ~blocked[i, j]
    subset = [a.index.to_numpy()[ix[ok]] for a, ix in zip(groups, (i, j), strict=True)]
    weights = [
        np.isin(np.arange(len(d)), idx).astype(float) for d, idx in zip(frames, subset, strict=True)
    ]
    return weights, np.array(subset).T
