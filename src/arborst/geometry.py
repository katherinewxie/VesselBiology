"""ArborST-A, polygon union and nearest-centroid comparators, Step 04.

`load_section`, `build_features`, `predict` and `predict_union` require only the
section-local inference inputs. `profiles.from_masks` traces the same physical
profiles as the learned methods. Only the separate validation routine opens
proxy truth. There is no score lookup in any geometry worker that builds masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from . import profiles
from .common import (
    DER,
    readj,
    require,
    safe_id,
)
from .xenium import Grid

VERSION = "ArborST-A-v1"
FILES = ("grid.json", "support.npz", "cells.parquet", "nuclei.parquet")
CALLS = [*profiles.LINEAGES, "uncertain", "other"]


@dataclass
class Section:
    section: str
    grid: Grid
    cells: pd.DataFrame
    nuclei: pd.DataFrame
    support: np.ndarray
    tissue: np.ndarray
    dapi: np.ndarray | None = None
    mural: np.ndarray | None = None


@dataclass
class Features:
    section: Section
    cells: pd.DataFrame
    properties: pd.DataFrame
    centroids: pd.DataFrame
    candidates: pd.DataFrame
    raw: np.ndarray
    nuclear_mask: np.ndarray
    disputed: np.ndarray
    uncertain: np.ndarray
    dropout: bool


def mural_path(s):
    return DER / "sensitivity" / safe_id(s) / "calls.parquet"


def load_section(section, protocol, *, source=None, dapi=False, mural=False):
    """Load only verified Xenium inputs. Optional variants add no protein or atlas label."""
    folder = Path(source) if source is not None else DER / "inputs" / safe_id(section)
    meta = readj(folder / "grid.json")
    cfg = protocol["grid"]
    require(meta["call_source"] == protocol["training"]["calls"], "Unverified endothelial source")
    g = Grid(**meta["grid"])
    require(g.pitch == cfg["pitch_um"], "Incompatible physical grid")
    with np.load(folder / "support.npz", allow_pickle=False) as f:
        tissue, forbidden = f["tissue"], f["forbidden"]
    require(tissue.shape == forbidden.shape == tuple(g.shape), "Mismatched tissue grid")
    require(
        tissue.dtype == forbidden.dtype == bool and not (forbidden & tissue).any(),
        "Competing tissue exposed",
    )
    wins = profiles.windows(g.shape, forbidden, tissue, cfg["tile_px"], cfg["stride_px"])
    support = profiles.covered(g.shape, wins, cfg["tile_px"]) & tissue
    cell = pd.read_parquet(
        folder / "cells.parquet", columns=["cell_id", "x_um", "y_um", "call", "geometry", "repaired"]
    )
    nuc = pd.read_parquet(folder / "nuclei.parquet", columns=["cell_id", "geometry"])
    require(cell.cell_id.is_unique and cell.call.isin(CALLS).all(), "Invalid endothelial calls")
    require(nuc.cell_id.isin(cell.cell_id).all(), "Unmatched nucleus")
    require(np.isfinite(cell[["x_um", "y_um"]]).all().all(), "Invalid centroids")
    im = None
    if dapi:
        im = np.load(folder / "dapi.npy", mmap_mode="r", allow_pickle=False)
        require(im.shape == tissue.shape and not im[forbidden].any(), "Invalid DAPI")
    points = None
    if mural:
        # Explicit whitelist. Transferred labels in the same file are never read.
        marker = pd.read_parquet(mural_path(section), columns=["cell_id", "mural_evidence"])
        require(
            marker.cell_id.is_unique and set(marker.cell_id) == set(cell.cell_id),
            "Mural evidence key mismatch",
        )
        marker = marker.set_index("cell_id").mural_evidence.reindex(cell.cell_id)
        require(marker.dtype == bool and marker.notna().all(), "Invalid mural calls")
        xy = cell.loc[marker.to_numpy(), ["x_um", "y_um"]].to_numpy()
        points = xy[profiles.supported_points(xy, g, support, margin_px=0)]
    return Section(section, g, cell, nuc, support, tissue, im, points)


def moments(poly):
    """Area moments by Green's theorem about the polygon centroid.

    Use the sign of each ring only to orient it. Interiors always subtract,
    including after a multipart validity repair.
    """
    g = profiles.polygonal(poly)
    if g.is_empty or g.area <= 1e-10:
        return dict(
            geometry=None,
            area_um2=0.0,
            perimeter_um=0.0,
            cx_um=np.nan,
            cy_um=np.nan,
            major_moment_um2=0.0,
            minor_moment_um2=0.0,
            theta_rad=np.nan,
            aspect_ratio=np.nan,
            q=0.0,
            solidity=np.nan,
        )
    center = np.array(g.centroid.coords[0])
    xx = yy = xy = 0.0
    for part in shapely.get_parts(g):
        for j, ring in enumerate((part.exterior, *part.interiors)):
            x, y = (np.array(ring.coords) - center).T
            u, v = x[1:], y[1:]
            x, y = x[:-1], y[:-1]
            det = x * v - y * u
            det *= np.sign(det.sum()) * (-1 if j else 1)
            xx += det @ (x * x + x * u + u * u) / 12
            yy += det @ (y * y + y * v + v * v) / 12
            xy += det @ (2 * x * y + x * v + y * u + 2 * u * v) / 24
    trace = (xx + yy) / g.area
    diff = np.hypot(xx - yy, 2 * xy) / g.area
    major = max(0.0, (trace + diff) / 2)
    minor = max(0.0, (trace - diff) / 2)
    q = np.clip((major - minor) / (major + minor + 1e-12), 0, 1)
    angle = np.arctan2(2 * xy, xx - yy) / 2 % np.pi if q > 1e-8 else np.nan
    return dict(
        geometry=g.wkb,
        area_um2=g.area,
        perimeter_um=g.length,
        cx_um=center[0],
        cy_um=center[1],
        major_moment_um2=major,
        minor_moment_um2=minor,
        theta_rad=angle,
        aspect_ratio=np.sqrt(major / max(1e-12, minor)),
        q=q,
        solidity=g.area / g.convex_hull.area,
    )


def describe(cells, grid, support):
    """Retain degenerate, uncertain and clipped calls in a transparent cell audit."""
    records = []
    for row in cells.loc[cells.call != "other"].sort_values("cell_id").itertuples(index=False):
        original = shapely.from_wkb(row.geometry)
        repaired = bool(getattr(row, "repaired", False)) or (
            original is not None and not original.is_valid
        )
        stats = moments(original)
        flags = []
        if repaired:
            flags.append("repaired")
        if row.call == "uncertain":
            flags.append("uncertain")
        if not stats["area_um2"]:
            flags.append("degenerate")
            count = 0
        else:
            sl, px = profiles.polygon_pixels(shapely.from_wkb(stats["geometry"]), grid)
            count = int(np.sum(px & support[sl]))
            if not count:
                flags.append("no_covered_pixels")
            elif count < px.sum():
                flags.append("clipped")
            if stats["q"] < 0.20:
                flags.append("weak_axis")
        records.append(
            dict(
                cell_id=row.cell_id,
                lineage=row.call,
                x_um=row.x_um,
                y_um=row.y_um,
                usable=bool(count and row.call in profiles.LINEAGES),
                covered_px=count,
                flags="|".join(flags),
                repaired=repaired,
                **stats,
            )
        )
    return pd.DataFrame(
        records,
        columns=[
            "cell_id",
            "lineage",
            "x_um",
            "y_um",
            "usable",
            "covered_px",
            "flags",
            "repaired",
            *moments(None),
        ],
    )


def nearest_centroid(xy, centroids, lineage="blood"):
    """Section-local distance comparator. A missing lineage has infinite distance."""
    require(lineage in profiles.LINEAGES, "Unknown centroid lineage")
    xy = np.asarray(xy, float).reshape(-1, 2)
    require(np.isfinite(xy).all(), "Invalid query points")
    d = centroids[centroids.lineage == lineage]
    if "section" in centroids:
        require(centroids.section.nunique() <= 1, "Never query across sections")
    if not len(d):
        return np.full(len(xy), np.inf)
    return cKDTree(d[["x_um", "y_um"]].to_numpy()).query(xy)[0]


def _obstruction(strip, nu_tree, owners, a, b):
    """Fraction of connecting strip occupied by the union of non-endpoint nuclei."""
    indices = nu_tree.query(strip, predicate="intersects")
    indices = indices[(owners[indices] != a) & (owners[indices] != b)]
    if not len(indices) or strip.area == 0:
        return 0.0
    occupied = shapely.intersection(nu_tree.geometries[indices], strip)
    return float(np.clip(shapely.union_all(occupied).area / strip.area, 0, 1))


def _alignment(row, other):
    direction = np.array([other.cx_um - row.cx_um, other.cy_um - row.cy_um])
    norm = np.linalg.norm(direction)
    direction /= max(norm, 1e-12)
    axes = []
    cosines = []
    turns = []
    for cell in (row, other):
        angle = cell.theta_rad
        axis = np.array([np.cos(angle), np.sin(angle)]) if np.isfinite(angle) else direction.copy()
        if direction @ axis < 0:
            axis *= -1
        axes.append(axis)
        cosines.append(abs(direction @ axis) if cell.q >= 0.2 else 1.0)
        turns.append(direction[0] * axis[1] - direction[1] * axis[0])
    alignment = float(np.clip(abs(axes[0] @ axes[1]), 0, 1))
    # For short arcs two individually oblique tangents can support one chord.
    arc = (
        min(row.q, other.q) >= 0.2
        and min(cosines) >= np.cos(np.deg2rad(67.5))
        and turns[0] * turns[1] < 0
    )
    valid = bool(norm and (min(cosines) >= np.cos(np.pi / 4) - 1e-10 or arc))
    return alignment, float(min(cosines)), bool(arc), valid


EDGE_COLS = [
    "cell_i",
    "cell_j",
    "lineage",
    "lineage_j",
    "distance_um",
    "axial",
    "obstruction",
    "tangent",
    "curved",
    "contact",
    "x0_um",
    "y0_um",
    "x1_um",
    "y1_um",
    "bridge_wkb",
    "screen",
]


def _connector(a, b):
    """Use the midpoint when parallel facing segments have equal nearest gaps."""
    line = shapely.shortest_line(a, b)
    if line.length < 1e-8:
        return line
    p, q = np.asarray(line.coords)
    delta = q - p
    moved = shapely.transform(b.boundary, lambda xy: xy - delta)
    shared = a.boundary.intersection(moved)
    if shared.length > 1e-8:
        overlap = max((g for g in shapely.get_parts(shared) if g.length > 0), key=lambda g: g.length)
        pt = np.array(overlap.interpolate(0.5, normalized=True).coords[0])
        line = shapely.LineString([pt, pt + delta])
    return line


def _edges(nodes, nu_tree, owners, grid, support, uncertain, disputed, rule):
    geoms = shapely.from_wkb(nodes.geometry.to_numpy())
    tree = shapely.STRtree(geoms)
    a, b = tree.query(geoms, predicate="dwithin", distance=max(rule["gaps_um"]))
    pairs = sorted(zip(a[a < b], b[a < b], strict=True))
    rows = list(nodes.itertuples(index=False))
    records = []
    width = rule["bridge_width_um"]
    for i, j in pairs:
        r, t = rows[i], rows[j]
        line = _connector(geoms[i], geoms[j])
        (x0, y0), (x1, y1) = line.coords
        gap = line.length
        contact = gap <= 1e-8
        axial, tangent, curved, tangent_ok = _alignment(r, t)
        axial_penalty = r.q * t.q * (1 - axial)
        reason = ""
        obstruction = 0.0
        bridge = None
        if r.lineage != t.lineage:
            reason = "different_lineage"
        elif contact:
            if not profiles.supported_points([[x0, y0]], grid, support, 0).all():
                reason = "tissue_gap"
        elif not contact:
            strip = line.buffer(width / 2, cap_style="flat")
            bridge = line.buffer(width / 2, quad_segs=8)
            obstruction = _obstruction(strip, nu_tree, owners, r.cell_id, t.cell_id)
            sl, area = profiles.polygon_pixels(bridge, grid)
            # Also check the centerline between pixel centers, including short
            # links with no interior raster centers.
            n = max(2, int(np.ceil(4 * gap / grid.pitch)) + 1)
            samples = np.linspace([x0, y0], [x1, y1], n)
            if (
                not support[sl][area].all()
                or not profiles.supported_points(samples, grid, support, margin_px=0).all()
            ):
                reason = "tissue_gap"
            elif disputed[sl][area].any() or uncertain[sl][area].any():
                reason = "disputed_cells"
            else:
                nearby = tree.query(bridge, predicate="intersects")
                third = [rows[h].lineage for h in nearby if h != i and h != j]
                if third:
                    reason = "cross_lineage" if any(k != r.lineage for k in third) else "competing_wall"
                elif not tangent_ok:
                    reason = "off_axis"
                elif min(r.q, t.q) >= 0.2 and axial >= np.cos(np.pi / 6) and not curved:
                    # Staggered parallel ribbons can have an axial center-to-center
                    # chord even when the actual shortest bridge is transverse.
                    unit = np.array([x1 - x0, y1 - y0]) / gap
                    facing = [abs(unit @ [np.cos(z.theta_rad), np.sin(z.theta_rad)]) for z in (r, t)]
                    if max(facing) < np.cos(np.pi / 4) - 1e-10:
                        reason = "parallel_offset"
                if not reason and obstruction > rule["obstruction_limit"]:
                    reason = "nuclear_obstruction"
        records.append(
            (
                r.cell_id,
                t.cell_id,
                r.lineage,
                t.lineage,
                gap,
                axial_penalty,
                obstruction,
                tangent,
                curved,
                contact,
                x0,
                y0,
                x1,
                y1,
                bridge.wkb if bridge is not None else None,
                reason,
            )
        )
    return pd.DataFrame(records, columns=EDGE_COLS)


def build_features(section, protocol, *, dropout=False):
    """Prepare a common spatial index and gap-independent pair evidence."""
    g, support = section.grid, section.support
    cells = section.cells
    if dropout:
        sens = protocol["training"]["sensitivities"]
        cells = profiles.drop_calls(cells, section.section, sens["call_dropout"], sens["seed"])
    features = describe(cells, g, support)
    raw, disputed = profiles.lineage_masks(cells, g, support, return_conflicts=True)
    uncertain_geoms = shapely.from_wkb(
        features.loc[features.lineage == "uncertain", "geometry"].to_numpy()
    )
    uncertain = profiles.paint(uncertain_geoms, g) & support & ~raw.any(axis=0)
    nodes = features.loc[features.usable.astype(bool)].copy()
    if disputed.any():
        # Suppress a disputed fragment, retaining any unambiguous remainder.
        for idx, row in nodes.iterrows():
            sl, px = profiles.polygon_pixels(shapely.from_wkb(row.geometry), g)
            if disputed[sl][px].any():
                features.loc[idx, "flags"] = (features.loc[idx, "flags"] + "|lineage_conflict").strip(
                    "|"
                )
                if not raw[profiles.LINEAGES.index(row.lineage)][sl][px].any():
                    features.loc[idx, "usable"] = False
        nodes = features.loc[features.usable.astype(bool)].copy()
    coords = nodes[["x_um", "y_um"]].to_numpy(dtype=float)
    centers = nodes.loc[
        profiles.supported_points(coords, g, support, 0), ["cell_id", "lineage", "x_um", "y_um"]
    ].copy()
    centers.insert(0, "section", section.section)
    nuc = section.nuclei
    ng = shapely.from_wkb(nuc.geometry.to_numpy())
    valid = shapely.is_valid(ng) & (shapely.area(ng) > 0)
    ng = ng[valid]
    owners = nuc.cell_id.to_numpy()[valid]
    nuclear_mask = profiles.paint(ng, g) & support
    candidates = _edges(
        nodes, shapely.STRtree(ng), owners, g, support, uncertain, disputed, protocol["geometry"]
    )
    features.insert(0, "section", section.section)
    return Features(
        section, cells, features, centers, candidates, raw, nuclear_mask, disputed, uncertain, dropout
    )


def select_links(features, gap_um, protocol, *, variant="main"):
    """Rank only eligible weak links, bounding both degree and occupied directions."""
    rule = protocol["geometry"]
    require(gap_um in rule["gaps_um"], "Unregistered gap")
    require(variant in ("main", *rule["sensitivities"]), "Unknown geometry variant")
    require(features.dropout == (variant == "call_dropout"), "Dropout feature mismatch")
    f = features
    g = f.section.grid
    mural = None
    if variant == "mural":
        require(f.section.mural is not None, "Missing mural marker for sensitivity")
        mural = cKDTree(f.section.mural)
    edges = f.candidates.copy()
    edges["gap_um"] = gap_um
    edges["cost"] = (
        edges.distance_um / gap_um
        + rule["axial_weight"] * edges.axial
        + rule["obstruction_weight"] * edges.obstruction
    )
    edges["accepted"] = False
    edges["reason"] = edges.screen
    edges["added_um2"] = 0.0
    walls = f.raw.copy()
    repairs = np.zeros(g.shape, bool)
    directions = {}
    center = {r.cell_id: np.array([r.cx_um, r.cy_um]) for r in f.properties.itertuples()}

    def reject(index, reason):
        edges.at[index, "reason"] = reason

    order = edges.sort_values(
        ["contact", "cost", "tangent", "cell_i", "cell_j"],
        ascending=[False, True, False, True, True],
    )
    for edge in order.itertuples():
        i = edge.Index
        if edge.screen:
            continue
        if edge.distance_um > gap_um + 1e-8:
            reject(i, "gap_limit")
            continue
        if edge.cost > rule["max_cost"]:
            reject(i, "excess_cost")
            continue
        if edge.contact:
            edges.at[i, "accepted"] = True
            edges.at[i, "reason"] = "contact"
            continue
        if mural is not None and edge.lineage == "blood":
            xy = [(edge.x0_um + edge.x1_um) / 2, (edge.y0_um + edge.y1_um) / 2]
            if mural.query(xy)[0] > max(rule["gaps_um"]):
                reject(i, "no_mural_support")
                continue
        k = profiles.LINEAGES.index(edge.lineage)
        sl, region = profiles.polygon_pixels(shapely.from_wkb(edge.bridge_wkb), g)
        if not region.any():
            reject(i, "subpixel")
            continue
        if walls[1 - k][sl][region].any() or repairs[sl][region].any():
            reject(i, "crossing_link")
            continue
        added = region & ~walls[k][sl]
        if not added.any():
            edges.at[i, "accepted"] = True
            edges.at[i, "reason"] = "raster_contact"
            continue
        a, b = edge.cell_i, edge.cell_j
        direction = center[b] - center[a]
        direction /= max(1e-12, np.linalg.norm(direction))
        a_dir = directions.setdefault(a, [])
        b_dir = directions.setdefault(b, [])
        if max(len(a_dir), len(b_dir)) >= rule["max_weak_degree"]:
            reject(i, "degree_limit")
            continue
        # Distinct continuations must point into opposite half-planes.
        if any(d @ direction > 1e-8 for d in a_dir) or any(d @ direction < -1e-8 for d in b_dir):
            reject(i, "competing_direction")
            continue
        a_dir.append(direction)
        b_dir.append(-direction)
        edges.at[i, "accepted"] = True
        edges.at[i, "reason"] = "curved_link" if edge.curved else "tangent_link"
        edges.at[i, "added_um2"] = float(added.sum()) * g.pitch**2
        walls[k][sl] |= region
        repairs[sl] |= added
    require(edges.reason.ne("").all(), "Unlogged edge")
    require(
        not (walls[0] & walls[1]).any() and not walls[:, ~f.section.support].any(),
        "Invalid bridge crossing",
    )
    edges.insert(0, "section", f.section.section)
    return walls, edges


def _trace(f, walls, protocol, method, *, dapi_void=False):
    s = f.section
    m = np.zeros((4, *s.grid.shape), bool)
    m[::2] = walls
    unknown = np.broadcast_to(f.disputed | f.uncertain, m.shape)
    return profiles.from_masks(
        m,
        s.support,
        s.grid,
        s.section,
        method,
        protocol,
        cells=f.cells,
        unknown=unknown,
        keep_raw=method == "union",
        evidence=f.raw if method == "A" else None,
        nuclei=f.nuclear_mask,
        dapi_void=s.dapi if dapi_void else None,
    )


def predict_union(features, protocol):
    """The full unsmoothed, undilated input union with conflicting pixels withheld."""
    return _trace(features, features.raw, protocol, "union")


def predict(features, gap_um, protocol, *, variant="main"):
    """Return a standard Prediction and the full edge ledger. No target access."""
    if variant == "dapi_void":
        require(features.section.dapi is not None, "Missing DAPI for requested void check")
    walls, links = select_links(features, gap_um, protocol, variant=variant)
    return _trace(features, walls, protocol, "A", dapi_void=variant == "dapi_void"), links


def worker(args):
    from . import geo_stage

    return geo_stage.worker(args)


def execute(args):
    from . import geo_stage

    return geo_stage.execute(args)
