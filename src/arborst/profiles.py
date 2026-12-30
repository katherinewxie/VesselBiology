"""Shared Xenium support, rasterization, instance rules and physical profile I/O.

Segmentation arrays use (class, y, x), origins are upper left pixel corners in
Xenium µm and WKB coordinates are absolute (x, y) in the same frame. A local
integer ID identifies one connected *wall* within a section and lineage.
Exterior, visible lumen and wall geometries have distinct representations.
"""

from __future__ import annotations

import hashlib
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from skimage.measure import find_contours
from skimage.morphology import skeletonize

from .common import output_dir, readj, require, sha, writej
from .xenium import Grid

LABELS = ["blood_wall", "blood_lumen", "lymphatic_wall", "lymphatic_lumen"]
LINEAGES = ["blood", "lymphatic"]
VERSION = "profiles-v1"


def windows(shape, forbidden, tissue, tile_px=256, stride_px=192):
    """Admissible top-left (y, x) coordinates, also covering the far edges."""
    require(tuple(shape) == forbidden.shape == tissue.shape, "Grid mismatch")
    require(0 < stride_px <= tile_px, "Invalid stride")

    def starts(n):
        if n < tile_px:
            return []
        result = list(range(0, n - tile_px + 1, stride_px))
        if result[-1] != n - tile_px:
            result.append(n - tile_px)
        return result

    indices = []
    for y in starts(shape[0]):
        for x in starts(shape[1]):
            sl = np.s_[y : y + tile_px, x : x + tile_px]
            if not forbidden[sl].any() and tissue[sl].any():
                indices.append((y, x))
    return np.asarray(indices, dtype=np.int32).reshape(-1, 2)


def covered(shape, windows, tile_px=256):
    """Tile coverage. Intersect with the tissue mask for deployment support."""
    support = np.zeros(shape, dtype=bool)
    for y, x in windows:
        require(
            0 <= y <= shape[0] - tile_px and 0 <= x <= shape[1] - tile_px,
            "Off-grid tile",
        )
        support[y : y + tile_px, x : x + tile_px] = True
    return support


def drop_calls(cells, section, fraction=0.20, seed=8835):
    """Drop a fixed fraction per lineage, keyed independently of row order."""
    require(0 <= fraction <= 1 and cells.cell_id.is_unique, "Invalid dropout")
    out = cells.copy()
    call = out.call.to_numpy(dtype=object, copy=True)
    for lineage in LINEAGES:
        rows = np.flatnonzero(call == lineage)
        keys = [
            hashlib.sha256(f"{seed}|{section}|{lineage}|{v}".encode()).hexdigest()
            for v in cells.cell_id.iloc[rows]
        ]
        drop = rows[np.argsort(keys)[: round(fraction * len(rows))]]
        call[drop] = "other"
    out["call"] = call
    return out


def polygonal(geometry):
    """Return all positive-area polygonal parts, retaining holes after repair."""
    if geometry is None or geometry.is_empty:
        return shapely.Polygon()
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        parts = [polygonal(g) for g in geometry.geoms]
        return (
            shapely.union_all([g for g in parts if not g.is_empty])
            if any(not g.is_empty for g in parts)
            else shapely.Polygon()
        )
    return shapely.Polygon()


def polygon_pixels(poly, grid):
    """Minimal bounding slices and exact closed-polygon membership at centres."""
    if poly is None or poly.is_empty:
        return np.s_[0:0, 0:0], np.zeros((0, 0), bool)
    lo, hi = grid.pixel(np.asarray(poly.bounds).reshape(2, 2))
    x0, y0 = np.maximum(np.ceil(lo).astype(int), 0)
    x1, y1 = np.minimum(np.floor(hi).astype(int) + 1, grid.shape[::-1])
    if x0 >= x1 or y0 >= y1:
        return np.s_[0:0, 0:0], np.zeros((0, 0), bool)
    x = grid.x0 + grid.pitch * (np.arange(x0, x1) + 0.5)
    y = grid.y0 + grid.pitch * (np.arange(y0, y1) + 0.5)
    return np.s_[y0:y1, x0:x1], shapely.intersects_xy(poly, x, y[:, None])


def paint(polygons, grid):
    mask = np.zeros(grid.shape, bool)
    for geom in polygons:
        sl, pixels = polygon_pixels(geom, grid)
        mask[sl] |= pixels
    return mask


def lineage_masks(cells, grid, support, *, return_conflicts=False):
    """The shared A/B/C input. Never assign a disputed pixel to either class."""
    require(tuple(grid.shape) == support.shape, "Support shape")
    require(cells.cell_id.is_unique, "Ambiguous input cell keys")
    masks = np.empty((2, *grid.shape), bool)
    for k, lineage in enumerate(LINEAGES):
        parts = shapely.from_wkb(cells.loc[cells.call == lineage, "geometry"].to_numpy())
        masks[k] = paint((polygonal(g) for g in parts), grid) & support
    conflicts = masks[0] & masks[1]
    masks[:, conflicts] = False
    return (masks, conflicts) if return_conflicts else masks


def contour_samples(outer_wkb, step_um=1.0):
    """Midpoints of equal arc-length bins and the represented lengths, per exterior."""
    require(step_um > 0, "Nonpositive contour increment")
    geom = shapely.from_wkb(outer_wkb) if isinstance(outer_wkb, bytes) else outer_wkb
    xy = []
    lengths = []
    for line in shapely.get_parts(geom):
        require(line.geom_type in ("LineString", "LinearRing"), "Pass only exterior lines")
        coords = shapely.get_coordinates(line)
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
        if distances[-1] <= 0:
            continue
        count = int(np.ceil(distances[-1] / step_um))
        size = distances[-1] / count
        s = size * (np.arange(count) + 0.5)
        xy.append(np.column_stack([np.interp(s, distances, col) for col in coords.T]))
        lengths.append(np.full(count, size))
    return (np.concatenate(xy), np.concatenate(lengths)) if xy else (np.empty((0, 2)), np.empty(0))


def supported_points(xy, grid, valid, margin_px=1):
    """Sample points with a complete valid halo, including at physical image edges.

    Apply to the full section before any field crop. The default one-pixel halo
    rejects clip edges and simplifies the treatment of uncertain interfaces.
    """
    require(tuple(grid.shape) == valid.shape and margin_px >= 0, "Invalid support")
    ij = np.floor((np.asarray(xy) - grid.origin) / grid.pitch).astype(np.int64)
    require(ij.ndim == 2 and ij.shape[1] == 2, "Use N x 2 points")
    ok = ((ij >= margin_px) & (ij + margin_px < valid.shape[::-1])).all(1)
    x, y = ij[ok].T
    inside = np.ones(len(x), bool)
    for dy in range(-margin_px, margin_px + 1):
        for dx in range(-margin_px, margin_px + 1):
            inside &= valid[y + dy, x + dx]
    ok[ok] = inside
    return ok


def _polygon(mask, grid, y0, x0, simplify_um):
    """Marching squares at 0.5 with 8-connected foreground and 4-connected holes."""
    rings = []
    for curve in find_contours(np.pad(mask.astype("uint8"), 1), 0.5, fully_connected="high"):
        xy = grid.physical(curve[:, ::-1] + np.array([x0 - 1, y0 - 1]))
        rings.append(shapely.LinearRing(xy))
    if not rings:
        return shapely.Polygon()
    # The common case is a single connected wall with zero or more holes.
    shells = [g for g in rings if g.is_ccw]
    interiors = [g for g in rings if not g.is_ccw]
    if len(shells) == 1:
        p = shapely.Polygon(shells[0], interiors)
    else:
        # Multiple supported lumen pieces may belong to one wall.
        p = shapely.build_area(shapely.MultiLineString(rings))
    return polygonal(p).simplify(simplify_um, preserve_topology=True)


def _exteriors(poly):
    lines = [
        shapely.LineString(g.exterior.coords)
        for g in shapely.get_parts(poly)
        if g.geom_type == "Polygon" and not g.is_empty
    ]
    return lines[0] if len(lines) == 1 else shapely.MultiLineString(lines)


def _sectors(points):
    if not len(points):
        return 0.0
    phi = np.arctan2(points[:, 1], points[:, 0])
    indices = np.floor((phi + np.pi) * 6 / np.pi).astype(int) % 12
    return float(len(np.unique(indices)) / 12)


@dataclass
class Ellipse:
    cx_um: float
    cy_um: float
    major_um: float
    minor_um: float
    theta_deg: float
    coverage: float
    inlier_fraction: float
    median_residual_um: float
    supported: bool


def fit_ellipse(xy, pitch_um=1.0, min_coverage=0.70):
    """Deterministic trimmed ellipse fit. Report diameters and angular support.

    A median-distance guard rejects far spurs, followed by direct least squares
    and two rounds of radial residual trimming. Inliers must also span the
    normalized ellipse. No missing arc is written into the wall geometry.
    """
    from skimage.measure import EllipseModel

    xy = np.asarray(xy, dtype=float)
    if len(xy) < 6 or not np.isfinite(xy).all():
        return None
    r = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
    m = np.median(r)
    keep = r <= m + 4 * max(pitch_um, np.median(np.abs(r - m)))
    for _ in range(3):
        if keep.sum() < 6 or np.linalg.matrix_rank(xy[keep] - xy[keep].mean(0)) < 2:
            return None
        try:
            if hasattr(EllipseModel, "from_estimate"):
                model = EllipseModel.from_estimate(xy[keep])
                if not model:
                    return None
                center = model.center
                a, b = model.axis_lengths
                t = float(model.theta)
            else:  # scikit-image 0.25
                model = EllipseModel()
                if not model.estimate(xy[keep]):
                    return None
                cx, cy, a, b, t = model.params
                center = np.array([cx, cy])
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None
        if not np.isfinite([*center, a, b, t]).all() or min(a, b) <= 0:
            return None
        rotation = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        normalized = ((xy - center) @ rotation) / np.array([a, b])
        residual = np.abs(np.linalg.norm(normalized, axis=1) - 1) * min(a, b)
        med = np.median(residual[keep])
        cutoff = max(pitch_um, med + 3 * 1.4826 * np.median(np.abs(residual[keep] - med)))
        keep = residual <= cutoff
    inliers = residual <= max(pitch_um, 0.15 * min(a, b))
    coverage = _sectors(normalized[inliers])
    fraction = float(inliers.mean())
    return Ellipse(
        float(center[0]),
        float(center[1]),
        float(max(a, b) * 2),
        float(min(a, b) * 2),
        float((np.degrees(t) + (90 if b > a else 0)) % 180),
        coverage,
        fraction,
        float(np.median(residual)),
        bool(coverage >= min_coverage and fraction >= min_coverage and min(a, b) >= pitch_um),
    )


def _axis(mask, pitch):
    """Opposing-edge width on a pruned medial trace and an ambiguous branch flag."""
    skel = skeletonize(np.pad(mask, 1))
    circuit = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]

    def branches():
        # Consecutive neighbors are one arm. Counting them as separate
        # neighbors makes a two-pixel spur persist at its diagonal attachment.
        y, x = np.nonzero(skel)
        ring = np.array([skel[y + i, x + j] for i, j in circuit])
        return y, x, ((~ring) & np.roll(ring, 1, axis=0)).sum(axis=0)

    for _ in range(max(1, round(2 / pitch))):
        y, x, arms = branches()
        if not (arms >= 2).any():
            break
        skel[y[arms < 2], x[arms < 2]] = False
    y, x, arms = branches()
    if len(x) == 0:
        return np.nan, False
    fork = bool((arms >= 3).any())
    radii = cv2.distanceTransform(np.pad(mask.astype("uint8"), 1), cv2.DIST_L2, 5)[skel]
    return float((2 * np.median(radii) - 0.5) * pitch), fork


def _orientation(filled, min_aspect):
    moments = cv2.moments(filled.astype(np.uint8), binaryImage=True)
    a, b, c = (moments[k] for k in ("mu20", "mu11", "mu02"))
    gap = np.hypot(a - c, 2 * b)
    q = gap / max(a + c, 1e-9)
    angle = np.degrees(np.arctan2(2 * b, a - c)) / 2 % 180
    minimum = (min_aspect**2 - 1) / (min_aspect**2 + 1)
    return float(q), (float(angle) if q >= minimum else np.nan)


def _source_ids(cells, ids, grid, lineage):
    if cells is None:
        return {}
    rows = cells.loc[cells.call == lineage, ["cell_id", "geometry"]]
    source = {}
    geoms = shapely.from_wkb(rows.geometry.to_numpy())
    for key, geom in zip(rows.cell_id, geoms, strict=True):
        sl, region = polygon_pixels(polygonal(geom), grid)
        for loc in np.unique(ids[sl][region]):
            if loc:
                source.setdefault(int(loc), []).append(str(key))
    return {i: sorted(keys) for i, keys in source.items()}


def _objects(labels):
    for local_id, bounds in enumerate(ndimage.find_objects(labels), 1):
        if bounds is not None:
            sl = tuple(
                slice(max(0, s.start - 1), min(s.stop + 1, n))
                for s, n in zip(bounds, labels.shape, strict=True)
            )
            yield local_id, sl, labels[sl] == local_id


def filled_ids(ids):
    """Return full-section filled instances for matching only.

    Input is a single integer wall map, or two stacked maps in lineage order.
    Work before any crop or support mask. Outer shells are filled from largest
    bounding box to smallest, so nested profiles keep their own wall and inner
    area. Never substitute this array for the original wall or lumen masks.
    """
    ids = np.asarray(ids)
    require(np.issubdtype(ids.dtype, np.integer) and ids.min() >= 0, "Use integer instance IDs")
    if ids.ndim == 3:
        require(ids.shape[0] == 2, "Expected two lineage channels")
        return np.stack([filled_ids(band) for band in ids])
    require(ids.ndim == 2, "Expected a two-dimensional label array")
    out = np.zeros_like(ids)
    boxes = []
    for local_id, sl in enumerate(ndimage.find_objects(ids), 1):
        if sl is not None:
            size = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
            boxes.append((-size, local_id, sl))
    for _, local_id, sl in sorted(boxes):
        out[sl][ndimage.binary_fill_holes(ids[sl] == local_id)] = local_id
    return out


COLUMNS = [
    "section",
    "profile_id",
    "method",
    "method_version",
    "lineage",
    "local_id",
    "source_cell_ids",
    "wall_wkb",
    "outer_wkb",
    "inner_wkb",
    "lumen_wkb",
    "area_um2",
    "filled_area_um2",
    "lumen_area_um2",
    "length_um",
    "caliber_um",
    "ribbon_width_um",
    "diameter_um",
    "orientation_deg",
    "orientation_q",
    "ellipse_cx_um",
    "ellipse_cy_um",
    "ellipse_theta_deg",
    "ellipse_major_um",
    "ellipse_minor_um",
    "ellipse_coverage",
    "ellipse_residual_um",
    "ellipse_supported",
    "profile_class",
    "flags",
    "confidence",
    "support_fraction",
    "abstention",
    "truncated",
    "visible_lumen",
    "n_holes",
    "n_subthreshold_holes",
    "n_inner",
    "n_cells",
]


def vectorize(ids, masks, support, grid, section, method, protocol, *, cells=None, probabilities=None):
    """Describe existing wall IDs without filtering or generating new instances.

    For weak references pass their original wall IDs, `state == 1` and domain.
    Length refers to the simplified physical exterior before support filtering.
    The benchmark must sample only the supported length on the full section.
    """
    require(tuple(grid.shape) == support.shape, "Grid does not match profile support")
    require(ids.shape == (2, *grid.shape) and masks.shape == (4, *grid.shape), "Instance shape")
    require(np.issubdtype(ids.dtype, np.integer) and ids.min() >= 0, "Invalid local labels")
    require(np.array_equal(ids > 0, masks[::2]), "Wall labels mismatch")
    rules = protocol["profiles"]
    tol = rules["simplify_um"]
    step = rules["score_contour_step_um"]
    rows = []
    for k, lineage in enumerate(LINEAGES):
        head = k * 2
        source = _source_ids(cells, ids[k], grid, lineage)
        for local_id, sl, wall in _objects(ids[k]):
            ys, xs = sl
            cell_ids = source.get(local_id, [])
            fill = ndimage.binary_fill_holes(wall)
            holes = fill & ~wall
            count = small_holes = 0
            axis_mask = wall
            if holes.any():
                hole_ids, n = ndimage.label(holes)
                sizes = np.bincount(hole_ids.ravel())[1:] * grid.pitch**2
                count = int((sizes >= rules["min_lumen_um2"]).sum())
                small_holes = n - count
                if small_holes:
                    # A raster pinhole creates a spurious medial loop. Ignore it
                    # only for branch and width diagnostics, preserving wall area.
                    tiny = np.r_[False, sizes < rules["min_lumen_um2"]]
                    axis_mask = wall | tiny[hole_ids]
            lumen = holes & masks[head + 1][sl]
            if lumen.any() and (holes & (ids[k][sl] > 0)).any():
                # A nested ring owns its own lumen. Do not count it again for
                # the surrounding object.
                free = holes & (ids[k][sl] == 0)
                lumen &= ndimage.binary_propagation(ndimage.binary_dilation(wall) & free, mask=free)
            n_inner = ndimage.label(lumen, structure=np.ones((3, 3)))[1] if lumen.any() else 0
            outline = _polygon(wall, grid, ys.start, xs.start, tol)
            exterior = _exteriors(outline)
            opening = _polygon(lumen, grid, ys.start, xs.start, tol) if n_inner else shapely.Polygon()
            xy, lengths = contour_samples(exterior, step)
            eligible = supported_points(xy, grid, support)
            fraction = float(lengths[eligible].sum() / lengths.sum()) if len(xy) else 0.0
            truncated = bool(not eligible.all() or not len(xy))
            flags = []
            abstain = []
            if truncated:
                flags.append("truncated")
            if cells is not None and len(cell_ids) == 1:
                flags.append("isolated")
            if cells is not None and not cell_ids:
                flags.append("no_overlapping_call")
            q, angle = _orientation(fill, protocol["metrics"]["orientation_min_aspect"])
            width, fork = _axis(axis_mask, grid.pitch)
            if fork:
                flags.append("junction_uncertain")
            fit = fit_ellipse(xy, grid.pitch, rules["min_angular_coverage"]) if count else None
            if count == 0:
                flags.extend(["open", "possibly_collapsed"])
                abstain.append("no_enclosed_interior")
            elif n_inner == 0:
                flags.append("unresolved_hole")
                abstain.append("inner_edge_unconfirmed")
            if count > 1:
                flags.append("compound")
            if small_holes:
                flags.append("subthreshold_holes")
            if count and (fit is None or not fit.supported):
                flags.append("poor_ellipse")
            if q >= 0.60:
                flags.append("tangential_candidate")
            kind = (
                "junction"
                if fork
                else "compound"
                if count > 1
                else "ring"
                if n_inner
                else "uncertain_ring"
                if count
                else "ribbon"
                if q >= 0.60
                else "compact"
            )
            valid_width = (
                count == n_inner == 1
                and not truncated
                and not fork
                and fit is not None
                and fit.supported
                and opening.contains(shapely.Point(fit.cx_um, fit.cy_um))
            )
            if not valid_width:
                abstain.append("unresolved_caliber")
            area = float(wall.sum()) * grid.pitch**2
            filled_area = float(fill.sum()) * grid.pitch**2
            conf = (
                float(probabilities[head][sl][wall].mean(dtype=np.float64))
                if probabilities is not None
                else np.nan
            )
            row = [
                section,
                f"{section}.{method}.{lineage}.{local_id:06d}",
                method,
                VERSION,
                lineage,
                local_id,
                cell_ids,
                outline.wkb,
                exterior.wkb,
                _exteriors(opening).wkb,
                opening.wkb,
                area,
                filled_area,
                float(lumen.sum()) * grid.pitch**2,
                float(exterior.length),
                fit.minor_um if valid_width else np.nan,
                width if kind == "ribbon" else np.nan,
                float(2 * np.sqrt(filled_area / np.pi)),
                angle,
                q,
                *(
                    [
                        fit.cx_um,
                        fit.cy_um,
                        fit.theta_deg,
                        fit.major_um,
                        fit.minor_um,
                        fit.coverage,
                        fit.median_residual_um,
                    ]
                    if fit
                    else [np.nan] * 7
                ),
                bool(fit and fit.supported),
                kind,
                "|".join(flags),
                conf,
                fraction,
                "|".join(abstain),
                truncated,
                bool(n_inner),
                count,
                small_holes,
                n_inner,
                len(cell_ids),
            ]
            rows.append(dict(zip(COLUMNS, row, strict=True)))
    return pd.DataFrame.from_records(rows, columns=COLUMNS)


@dataclass
class Prediction:
    masks: np.ndarray
    unknown: np.ndarray
    ids: np.ndarray
    support: np.ndarray
    table: pd.DataFrame
    grid: Grid
    section: str
    method: str

    def check(self):
        require(self.support.shape == tuple(self.grid.shape), "Support grid")
        require(self.masks.shape == self.unknown.shape == (4, *self.grid.shape), "Class grid")
        require(self.ids.shape == (2, *self.grid.shape), "Instance grid")
        require(self.ids.dtype == np.uint32, "Instance storage")
        require(self.support.dtype == self.masks.dtype == self.unknown.dtype == bool, "Mask types")
        require(np.array_equal(self.ids > 0, self.masks[::2]), "Inconsistent wall labels")
        require(np.max(self.masks.sum(axis=0, dtype=np.uint8)) <= 1, "Class conflict")
        require(not (self.masks & self.unknown).any(), "Positive unknown overlap")
        require((self.unknown | self.support[None]).all(), "Nonabstention off support")
        require(self.table.profile_id.is_unique and list(self.table) == COLUMNS, "Profile schema")
        require(
            self.table.section.eq(self.section).all() and self.table.method.eq(self.method).all(),
            "Inconsistent section or method",
        )
        require(self.table.lineage.isin(LINEAGES).all(), "Lineage")
        for k, lineage in enumerate(LINEAGES):
            local = self.table[self.table.lineage == lineage].sort_values("local_id")
            areas = np.bincount(self.ids[k].ravel())[1:] * self.grid.pitch**2
            require(np.array_equal(local.local_id, np.arange(1, len(areas) + 1)), "Profile IDs")
            require(np.allclose(local.area_um2.to_numpy(float), areas), "Profile areas")
        return self


def _label(wall, keep_area, pitch):
    # SAUF labels in row-major order irrespective of the worker's thread count.
    n, raw, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        wall.astype(np.uint8), 8, cv2.CV_32S, cv2.CCL_WU
    )
    keep = stats[:, 4] * pitch**2 >= keep_area
    keep[0] = False
    lut = np.zeros(n, np.uint32)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[raw]


def _accept_opening(hole, rim, observed, grid, rules, propose, nuclei, dapi, max_obstruction):
    """Require circumferential evidence around the proposed *inner* interface."""
    coverage = rules["min_angular_coverage"]
    region = hole if propose else hole & observed
    if region.sum() * grid.pitch**2 < rules["min_lumen_um2"]:
        return False
    if not propose and ndimage.label(region, structure=np.ones((3, 3)))[1] != 1:
        return False
    rim_px = ndimage.binary_dilation(region) & ~region
    direct = rim_px & rim
    if not rim_px.any() or direct.sum() < coverage * rim_px.sum():
        return False
    center = np.transpose(np.nonzero(region))[:, ::-1].mean(axis=0)
    if _sectors(np.transpose(np.nonzero(direct))[:, ::-1] - center) < coverage:
        return False
    if not propose:
        return True
    if nuclei is not None and nuclei[region].mean() > max_obstruction:
        return False
    if dapi is not None and np.median(dapi[region]) >= np.median(dapi[direct]):
        return False
    # A requires a credible closed inner curve as well as direct cell support.
    contour = _exteriors(_polygon(region, grid, 0, 0, 0))
    xy, _ = contour_samples(contour, rules["score_contour_step_um"])
    fit = fit_ellipse(xy, grid.pitch, coverage)
    return bool(fit and fit.supported)


def from_masks(
    masks,
    support,
    grid,
    section,
    method,
    protocol,
    *,
    cells=None,
    probabilities=None,
    unknown=None,
    keep_raw=False,
    evidence=None,
    nuclei=None,
    dapi_void=None,
):
    """Filter weakly supported predictions and build a common profile representation.

    Binary mask heads are mutually exclusive. `evidence` supplies the two original
    unbridged cell masks for A to propose closed lumens. Other methods must have
    explicit positive lumen pixels. The raw union does not predict any lumen.
    """
    support = np.asarray(support, bool)
    require(support.shape == tuple(grid.shape), "Grid mismatch")
    require(protocol["label_order"] == LABELS, "Head order mismatch")
    rules = protocol["profiles"]
    require(rules["connectivity"] == 8, "Unsupported connectivity")
    require(masks.shape == (4, *grid.shape) and masks.dtype == bool, "Mask type")
    require(np.max(masks.sum(axis=0, dtype=np.uint8)) <= 1, "Input class overlap")
    unknown = np.zeros_like(masks) if unknown is None else unknown.copy()
    require(unknown.shape == masks.shape and unknown.dtype == bool, "Unknown shape")
    unknown |= ~support[None]
    masks = masks & ~unknown
    ids = np.empty((2, *grid.shape), np.uint32)
    for k in (0, 1):
        h = 2 * k
        ids[k] = _label(masks[h], 0 if keep_raw else rules["min_wall_um2"], grid.pitch)
        unknown[h] |= masks[h] & (ids[k] == 0)
        masks[h] = ids[k] > 0

    propose = evidence is not None
    if propose:
        require(evidence.shape == ids.shape and not masks[1::2].any(), "A requires direct evidence")
        require(cells is not None and nuclei is not None, "Missing cellular evidence")
    for k, lineage in enumerate(LINEAGES):
        h = 2 * k
        observed = masks[h + 1].copy()
        masks[h + 1] = False
        if keep_raw:
            unknown[h + 1] = True
            continue
        source = _source_ids(cells, ids[k], grid, lineage) if propose else {}
        for local_id, sl, wall in _objects(ids[k]):
            holes = ndimage.binary_fill_holes(wall) & ~wall
            if not holes.any():
                continue
            labels, _ = ndimage.label(holes)
            for _, local, hole in _objects(labels):
                roi = tuple(
                    slice(a.start + b.start, a.start + b.stop) for a, b in zip(sl, local, strict=True)
                )
                direct = wall[local]
                others = (ids[k][roi] > 0) | (ids[1 - k][roi] > 0)
                if others[hole].any():
                    # Avoid both promoting an occupied space and masking valid
                    # evidence inside a nested ring.
                    free = hole & ~others
                    unknown[h + 1][roi] |= ndimage.binary_propagation(
                        ndimage.binary_dilation(direct) & free, mask=free
                    )
                    continue
                blocked = unknown[h + 1][roi][hole].any() or (
                    propose and len(source.get(local_id, [])) < 2
                )
                if not blocked and _accept_opening(
                    hole,
                    direct & evidence[k][roi] if propose else direct,
                    observed[roi],
                    grid,
                    rules,
                    propose,
                    nuclei[roi] if nuclei is not None else None,
                    dapi_void[roi] if dapi_void is not None else None,
                    protocol["geometry"]["obstruction_limit"],
                ):
                    masks[h + 1][roi] |= hole if propose else hole & observed[roi]
                unknown[h + 1][roi] |= hole & ~masks[h + 1][roi]
        unknown[h + 1] |= observed & ~masks[h + 1]

    table = vectorize(
        ids, masks, support, grid, section, method, protocol, cells=cells, probabilities=probabilities
    )
    if evidence is not None and len(table):
        # A confidence records the direct (unbridged) fraction of the final wall.
        for k, lineage in enumerate(LINEAGES):
            where = table.lineage == lineage
            observed = np.bincount(ids[k][evidence[k]], minlength=int(ids[k].max()) + 1)[1:]
            table.loc[where, "confidence"] = (
                observed * grid.pitch**2 / table.loc[where, "area_um2"].to_numpy()
            )
    elif keep_raw:
        table.loc[:, "confidence"] = 1.0
    return Prediction(masks, unknown, ids, support, table, grid, section, method).check()


def from_probabilities(
    probabilities, thresholds, support, grid, section, method, protocol, *, cells=None, enabled=None
):
    """Resolve independent sigmoid heads on the full blended raster, before tracing."""
    require(probabilities.shape == (4, *grid.shape), "Expected four physical probability maps")
    require(probabilities.dtype.kind == "f", "Floating probabilities required")
    thresholds = np.asarray(thresholds, float)
    enabled = np.ones(4, bool) if enabled is None else np.asarray(enabled, bool).copy()
    require(thresholds.shape == enabled.shape == (4,), "Head parameter shape")
    support = np.asarray(support, bool)
    require(support.shape == tuple(grid.shape), "Support grid mismatch")
    enabled[1::2] &= enabled[::2]
    best = np.full(grid.shape, -1.0, dtype=probabilities.dtype)
    winner = np.full(grid.shape, -1, dtype=np.int8)
    tie = np.zeros(grid.shape, bool)
    for h in np.flatnonzero(enabled):
        require(0 <= thresholds[h] <= 1, "Active threshold out of range")
        p = probabilities[h]
        require((~support | ((p >= 0) & (p <= 1))).all(), "Invalid probability on deployment support")
        eligible = support & (p >= float(thresholds[h]))
        higher = eligible & (p > best)
        tie |= eligible & (p == best)
        tie[higher] = False
        winner[higher] = h
        np.copyto(best, p, where=higher)
    masks = winner[None] == np.arange(4, dtype=np.int8)[:, None, None]
    unknown = ~enabled[:, None, None] | tie[None]
    return from_masks(
        masks,
        support,
        grid,
        section,
        method,
        protocol,
        cells=cells,
        probabilities=probabilities,
        unknown=unknown,
    )


def export(prediction, directory):
    """Portable, content-checked output manifest. Commit it only after both files."""
    out = output_dir(Path(directory))
    meta = out / "profiles.json"
    arrays, profiles = out / "masks.npz", out / "profiles.parquet"
    p = prediction.check()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(
            folder / arrays.name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True
        ) as archive:
            for key in ("masks", "unknown", "ids", "support"):
                with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, getattr(p, key), allow_pickle=False)
        p.table.to_parquet(folder / profiles.name, index=False, compression="zstd")
        for path in [arrays, profiles]:
            (folder / path.name).replace(path)
    writej(
        meta,
        {
            "version": VERSION,
            "method": p.method,
            "section": p.section,
            "labels": LABELS,
            "lineages": LINEAGES,
            "grid": p.grid.to_dict(),
            "coordinates": "native Xenium XY um, corner origin and YX arrays",
            "ids": "wall only, per lineage, background 0",
            "length_um": "exterior shell before support clipping",
            "confidence": (
                "fraction directly supported by cell polygon"
                if p.method in ("union", "A")
                else "mean blended probability on retained wall"
            ),
            "profiles": len(p.table),
            "sha256": {x.name: sha(x) for x in (arrays, profiles)},
        },
    )
    return [arrays, profiles, meta]


def load(directory, *, verify=True):
    src = Path(directory)
    meta = readj(src / "profiles.json")
    require(
        meta["version"] == VERSION and meta["labels"] == LABELS and meta["lineages"] == LINEAGES,
        "Profile version or head mismatch",
    )
    if verify:
        for name in ("masks.npz", "profiles.parquet"):
            require(sha(src / name) == meta["sha256"][name], f"Changed prediction {name}")
    df = pd.read_parquet(src / "profiles.parquet")
    require(len(df) == meta["profiles"], "Unexpected profile count")
    with np.load(src / "masks.npz", allow_pickle=False) as a:
        return Prediction(
            a["masks"],
            a["unknown"],
            a["ids"],
            a["support"],
            df,
            Grid(**meta["grid"]),
            meta["section"],
            meta["method"],
        ).check()
