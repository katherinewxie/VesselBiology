"""Physical nearest-wall allocation on one section of already screened tissue.

This library neither reads study labels nor grants permission for biological
analyses. The caller supplies eligible outer polygons, viable tissue and cells.
Distances use exact exterior segments on the supplied piecewise-linear geometry.
Areas count pixel centres. All physical coordinates are in µm, x right and y down.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage

from arborst.common import require

SHELLS = ("0-20", "20-40", "40-80", "80-150", "150+")
BANDS = ("0-40", "0-80")
CUTS = np.array([20.0, 40.0, 80.0, 150.0])
OUTSIDE, INTERIOR, UNOWNED, CENSORED = -1, -2, -3, -4
REASONS = {OUTSIDE: "off_support", INTERIOR: "interior", UNOWNED: "unowned", CENSORED: "censored"}
LABELS = {
    "t_cell": "n_t",
    "immune": "n_immune",
    "fibroblast": "n_fibroblast",
    "ccl19_positive": "n_ccl19",
}


def _input(frame, key, section):
    require(isinstance(frame, pd.DataFrame) and key in frame, f"Missing {key}")
    require(frame.columns.is_unique and frame[key].notna().all(), f"Invalid columns or null {key}")
    data = frame.copy().reset_index(drop=True)
    require(
        data[key].astype(str).str.strip().ne("").all() and data[key].astype(str).is_unique,
        f"Empty or duplicate {key}",
    )
    if "section" in data:
        require(data.section.notna().all() and data.section.eq(section).all(), "Mixed sections")
    data["section"] = section
    return data


def _flag(series):
    require(
        series.notna().all() and series.isin([True, False]).all(),
        f"Expected a complete binary column {series.name}",
    )
    return series.to_numpy(bool)


def filled(geometry):
    """Exterior silhouettes. A lumen hole is still inside the profile."""
    require(
        isinstance(geometry, (shapely.Polygon, shapely.MultiPolygon))
        and not geometry.is_empty
        and geometry.is_valid
        and np.isfinite(shapely.get_coordinates(geometry)).all()
        and not geometry.has_z,
        "Expected a valid non-empty 2D exterior polygon",
    )
    parts = [shapely.Polygon(part.exterior) for part in shapely.get_parts(geometry)]
    result = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
    require(result.is_valid and result.area > 0, "Invalid filled profile")
    return result


def _covered_components(poly, labels, origin, pitch):
    """Check the *whole* closed silhouette against pixel squares and image edges.

    A zero component is a censoring flag. All touched positive components keep
    the profile as a competitor even when some part of the profile is clipped.
    """
    shape = np.asarray(labels.shape[::-1])
    lo, hi = (np.asarray(poly.bounds).reshape(2, 2) - origin) / pitch
    clipped = bool((lo <= 0).any() or (hi >= shape).any())
    x0, y0 = np.maximum(0, np.ceil(lo).astype(int) - 1)
    x1, y1 = np.minimum(shape, np.floor(hi).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return set(), True
    crop = labels[y0:y1, x0:x1]
    first = int(crop[0, 0])
    if np.all(crop == first):
        return ({first}, clipped) if first else (set(), True)
    # Chunk the less common case of a contour near irregular support.
    touched = set()
    shapely.prepare(poly)
    for start in range(0, crop.size, 32768):
        iy, ix = np.divmod(np.arange(start, min(start + 32768, crop.size)), crop.shape[1])
        x, y = origin[0] + (ix + x0) * pitch, origin[1] + (iy + y0) * pitch
        hit = shapely.intersects(poly, shapely.box(x, y, x + pitch, y + pitch))
        touched.update(int(i) for i in np.unique(crop[iy[hit], ix[hit]]))
    clipped |= 0 in touched
    touched.discard(0)
    return touched, clipped or len(touched) != 1


@dataclass
class Trace:
    """Owner is the lexical row in Partition.table or a negative exclusion code."""

    owner: np.ndarray
    distance: np.ndarray
    component: np.ndarray
    tied: np.ndarray


class Partition:
    """A single spatial index for both area quadrature and individual cells."""

    def __init__(self, profiles, viable, *, section, pitch_um=1.0, origin_um=(0.0, 0.0)):
        require(isinstance(section, str) and section.strip(), "Missing section name")
        viable = np.asarray(viable)
        require(viable.ndim == 2 and viable.dtype == bool and viable.size, "Expected a 2D boolean mask")
        self.pitch = float(pitch_um)
        self.origin = np.asarray(origin_um, dtype=float)
        require(
            self.origin.shape == (2,)
            and np.isfinite(self.origin).all()
            and np.isfinite(self.pitch)
            and self.pitch > 0,
            "Invalid grid",
        )
        self.section = section
        p = _input(profiles, "profile_id", section)
        require("geometry" in p, "Missing exterior polygons")
        if "lineage" in p:
            require(p.lineage.notna().all() and p.lineage.eq("blood").all(), "Blood profiles only")
        p = p.sort_values("profile_id", key=lambda x: x.astype(str)).reset_index(drop=True)
        polys = np.array([filled(g) for g in p.pop("geometry")], dtype=object)
        centroids = shapely.centroid(polys)
        p["x_um"], p["y_um"] = shapely.get_x(centroids), shapely.get_y(centroids)
        p["outer_wkb"] = shapely.to_wkb(shapely.boundary(polys))
        p["original_length_um"] = shapely.length(polys)
        truncated = _flag(p.truncated) if "truncated" in p else np.zeros(len(p), bool)
        self.labels, self.n_components = ndimage.label(viable)
        overlay = np.zeros(len(p), bool)
        if len(p):
            a, b = shapely.STRtree(polys).query(polys, predicate="intersects")
            overlay[a[a != b]] = True
        by_component = {}
        components = np.zeros(len(p), np.int32)
        clipped = np.zeros(len(p), bool)
        for i, g in enumerate(polys):
            keys, clipped[i] = _covered_components(g, self.labels, self.origin, self.pitch)
            if len(keys) == 1:
                components[i] = next(iter(keys))
            for key in sorted(keys):
                by_component.setdefault(key, []).append(i)
        self.polys = polys
        self.trees = {
            k: (np.asarray(indices, dtype=np.int32), shapely.STRtree(polys[indices]))
            for k, indices in by_component.items()
        }
        self.keep = ~(truncated | clipped | overlay)
        p["support_component"] = components
        p["truncated"] = truncated
        p["clipped"] = clipped
        p["intersecting"] = overlay
        p["length_um"] = np.where(self.keep, p.original_length_um, 0.0)
        self.table = p

    def coords(self, rows, cols):
        """Physical centres of integer (row, column) samples."""
        return self.origin + self.pitch * (np.column_stack([cols, rows]) + 0.5)

    def query(self, xy):
        """Exact nearest exterior in the same connected tissue, at unsnapped coordinates."""
        xy = np.asarray(xy, dtype=np.float64)
        require(
            xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), "Invalid physical coordinates"
        )
        uv = (xy - self.origin) / self.pitch
        valid = ((uv >= 0) & (uv < self.labels.shape[::-1])).all(axis=1)
        cols, rows = np.floor(uv[valid]).astype(int).T
        components = np.zeros(len(xy), np.int32)
        components[valid] = self.labels[rows, cols]
        return self._query(xy, components)

    def _query(self, xy, components):
        owner = np.where(components > 0, UNOWNED, OUTSIDE).astype(np.int32)
        distance = np.full(len(xy), np.nan)
        tied = np.zeros(len(xy), bool)
        ordered = np.argsort(components, kind="stable")
        keys, starts = np.unique(components[ordered], return_index=True)
        ends = np.append(starts, len(xy))[1:]
        for k, begin, end in zip(keys, starts, ends, strict=True):
            if k not in self.trees:
                continue
            roster, tree = self.trees[k]
            take = ordered[begin:end]
            hits, dist = tree.query_nearest(
                shapely.points(xy[take]), all_matches=True, return_distance=True
            )
            local, which = hits
            frequency = np.bincount(local, minlength=len(take))
            require((frequency >= 1).all() and np.isfinite(dist).all(), "Incomplete nearest result")
            chosen = np.full(len(take), len(self.table), dtype=np.int32)
            np.minimum.at(chosen, local, roster[which])
            distance[take[local]] = dist
            tied[take] = frequency > 1
            # Distance to a closed polygon equals distance to its exterior outside.
            # Censor in place. Never reassign a point to the next usable profile.
            owner[take] = np.where(
                distance[take] == 0, INTERIOR, np.where(self.keep[chosen], chosen, CENSORED)
            )
        return Trace(owner, distance, components, tied)

    def areas(self, chunk_size):
        """Stream all viable pixel centres. Excluded classes plus five shells partition the grid."""
        require(isinstance(chunk_size, int) and chunk_size > 0, "Nonpositive chunk size")
        totals = np.zeros((len(self.table), len(SHELLS)), np.int64)
        excluded = {code: 0 for code in REASONS}
        tied = 0
        flat = self.labels.ravel()
        for start in range(0, len(flat), chunk_size):
            slab = flat[start : start + chunk_size]
            active = np.flatnonzero(slab)
            excluded[OUTSIDE] += len(slab) - len(active)
            if not len(active):
                continue
            y, x = np.divmod(start + active, self.labels.shape[1])
            q = self._query(self.coords(y, x), slab[active])
            chosen = q.owner >= 0
            for code in (INTERIOR, CENSORED, UNOWNED):
                excluded[code] += int(np.sum(q.owner == code))
            tied += int(np.sum(q.tied & chosen))
            band = np.searchsorted(CUTS, q.distance[chosen], side="left")
            totals += _counts(q.owner[chosen], band, len(self.table))
        require(int(totals.sum()) + sum(excluded.values()) == flat.size, "Area accounting mismatch")
        return totals, excluded, tied


def _counts(owner, band, n):
    ids = owner * len(SHELLS) + band
    return np.bincount(ids, minlength=n * len(SHELLS)).reshape(n, len(SHELLS))


def _bands(x):
    return np.column_stack([x, x[:, :2].sum(axis=1), x[:, :3].sum(axis=1)])


def _footpoints(cells, part, owner):
    """Closest exterior point and arclength from the stored vertex on a single ring."""
    projected = np.empty((len(cells), 2))
    arc = np.full(len(cells), np.nan)
    xy = cells[["x_um", "y_um"]].to_numpy(float)
    order = np.argsort(owner)
    keys, starts = np.unique(owner[order], return_index=True)
    ends = np.append(starts, len(order))[1:]
    for k, begin, end in zip(keys, starts, ends, strict=True):
        take = order[begin:end]
        profile = part.polys[k]
        points = shapely.points(xy[take])
        lines = shapely.shortest_line(points, profile.boundary)
        projected[take] = shapely.get_coordinates(shapely.get_point(lines, -1))
        if profile.geom_type == "Polygon":
            arc[take] = shapely.line_locate_point(profile.exterior, points)
    expected = np.linalg.norm(xy - projected, axis=1)
    require(
        np.allclose(expected, cells.distance_um, atol=1e-8, rtol=1e-12), "Distance projection mismatch"
    )
    cells["wall_x_um"], cells["wall_y_um"] = projected.T
    cells["arc_um"] = arc


@dataclass
class Allocation:
    profiles: pd.DataFrame
    cells: pd.DataFrame
    shells: pd.DataFrame
    censored: pd.DataFrame
    audit: dict
    partition: Partition | None = None


def allocate(
    profiles,
    cells,
    viable,
    *,
    section,
    pitch_um=1.0,
    origin_um=(0.0, 0.0),
    chunk_size=131072,
    return_partition=False,
):
    """Allocate a single section. Biological labels are optional and never imputed.

    Counts in profiles are for the primary 0–40 µm band. In shells, five mutually
    exclusive intervals and two cumulative bands carry their own counts and areas.
    """
    data = _input(cells, "cell_id", section)
    require({"x_um", "y_um"} <= set(data), "Missing cell coordinates")
    require("profile_id" not in data and "distance_um" not in data, "Cells must be unassigned")
    flags = {k: _flag(data[k]) for k in LABELS if k in data}
    if "t_cell" in flags and "immune" in flags:
        require(not (flags["t_cell"] & ~flags["immune"]).any(), "T cells must be immune cells")
    if "ccl19_positive" in flags:
        require("fibroblast" in flags, "Missing fibroblast denominator")
        flags["ccl19_positive"] = flags["ccl19_positive"] & flags["fibroblast"]
    part = Partition(profiles, viable, section=section, pitch_um=pitch_um, origin_um=origin_um)
    q = part.query(data[["x_um", "y_um"]].to_numpy(float))
    selected = q.owner >= 0
    owner = q.owner[selected]
    distance = q.distance[selected]
    assigned = data.loc[selected].reset_index(drop=True)
    assigned["profile_id"] = part.table.profile_id.to_numpy()[owner]
    assigned["support_component"] = q.component[selected]
    assigned["distance_um"] = distance
    assigned["tied"] = q.tied[selected]
    band = np.searchsorted(CUTS, distance, side="left")
    assigned["shell"] = np.asarray(SHELLS)[band]
    assigned["within_40"] = distance <= 40
    _footpoints(assigned, part, owner)
    pixels, excluded, n_ties = part.areas(chunk_size)
    length = len(part.table)
    counts = {
        "area_um2": _bands(pixels * part.pitch**2),
        "n_cells": _bands(_counts(owner, band, length)),
    }
    for name, col in LABELS.items():
        if name in flags:
            on = flags[name][selected]
            counts[col] = _bands(_counts(owner[on], band[on], length))
    if "n_ccl19" in counts:
        total = counts["n_fibroblast"]
        counts["ccl19_fraction"] = np.divide(
            counts["n_ccl19"], total, out=np.full(total.shape, np.nan), where=total > 0
        )
    kept = part.table[part.keep].copy().reset_index(drop=True)
    kept["unusable_area"] = counts["area_um2"][part.keep, len(SHELLS)] == 0
    intervals = (*SHELLS, *BANDS)
    core = ["section", "profile_id", "support_component", "length_um"]
    summary = kept.loc[kept.index.repeat(len(intervals)), core].reset_index(drop=True)
    summary["shell"] = np.tile(intervals, len(kept))
    summary["cumulative"] = summary.shell.isin(BANDS)
    for k, values in counts.items():
        kept[k] = values[part.keep, len(SHELLS)]
        summary[k] = values[part.keep].ravel()
    audit = {
        "input_profiles": length,
        "assigned_profiles": len(kept),
        "censored_profiles": length - len(kept),
        "zero_primary_area_profiles": int(kept.unusable_area.sum()),
        "components": int(part.n_components),
        "grid_pixels": int(part.labels.size),
        "assigned_pixels": int(pixels.sum()),
        "tied_pixels": n_ties,
        "primary_pixels": int(pixels[:, :2].sum()),
        "viable_area_um2": (part.labels.size - excluded[OUTSIDE]) * part.pitch**2,
        "eligible_area_um2": float(pixels.sum()) * part.pitch**2,
        "length_um": float(kept.length_um.sum()),
        "input_cells": len(data),
        "assigned_cells": len(assigned),
        "primary_cells": int(assigned.within_40.sum()),
        "tied_cells": int(assigned.tied.sum()),
    }
    for code, name in REASONS.items():
        audit[f"{name}_cells"] = int(np.sum(q.owner == code))
        audit[f"{name}_pixels"] = excluded[code]
    independent = summary[~summary.cumulative]
    require(
        assigned.cell_id.is_unique
        and int(independent.n_cells.sum()) == len(assigned)
        and len(assigned) + sum(audit[f"{v}_cells"] for v in REASONS.values()) == len(data)
        and int(kept.n_cells.sum()) == audit["primary_cells"]
        and np.isclose(independent.area_um2.sum(), audit["eligible_area_um2"], rtol=1e-12)
        and np.isclose(kept.area_um2.sum(), audit["primary_pixels"] * part.pitch**2, rtol=1e-12),
        "Inconsistent area or cell denominators",
    )
    return Allocation(
        kept,
        assigned,
        summary,
        part.table[~part.keep].reset_index(drop=True),
        audit,
        part if return_partition else None,
    )
