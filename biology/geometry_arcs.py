"""Equal-length arc denominators on complete single-ring profiles.

This optional calculation has no study-data loader. Its caller must restrict
biological use to independently qualified contours and segment assignments.
"""

import numpy as np
import shapely

from arborst.common import require

from .geometry import Allocation


def arc_indices(arc_um, perimeter_um, bins=8):
    """Left-closed arc bins along the stored ring. Accept a terminal projection."""
    require(isinstance(bins, int) and bins >= 3, "Expected at least three equal arcs")
    s = np.asarray(arc_um, dtype=float)
    length = np.asarray(perimeter_um, dtype=float)
    require(
        np.isfinite(length).all()
        and (length > 0).all()
        and np.isfinite(s).all()
        and (s >= 0).all()
        and (s <= length + 1e-8).all(),
        "Invalid projected arclength",
    )
    return np.minimum(np.floor(s / length * bins).astype(int), bins - 1)


def arc_areas(result: Allocation, bins=8, *, chunk_size=131072):
    """Partition the assigned (0, 40] µm support by the nearest exterior point.

    The first vertex and direction come from each original exterior ring, as
    with result.cells.arc_um. An owner with several disconnected rings has no
    unique circular order and is omitted. Retain zero-area arcs for QC.
    """
    part = result.partition
    require(part is not None, "Arc areas need allocate(..., return_partition=True)")
    require(isinstance(bins, int) and bins >= 3, "Expected at least three equal arcs")
    require(isinstance(chunk_size, int) and chunk_size > 0, "Invalid chunk size")
    rings = shapely.get_exterior_ring(part.polys)
    active = part.keep & shapely.is_ring(rings)
    perimeters = part.table.length_um.to_numpy()
    counts = np.zeros((len(part.table), bins), dtype=np.int64)
    flat = part.labels.ravel()
    for start in range(0, len(flat), chunk_size):
        slab = flat[start : start + chunk_size]
        candidates = np.flatnonzero(slab)
        if not len(candidates) or not active.any():
            continue
        y, x = np.divmod(start + candidates, part.labels.shape[1])
        xy = part.coords(y, x)
        q = part._query(xy, slab[candidates])
        chosen = np.flatnonzero((q.owner >= 0) & (q.distance <= 40))
        chosen = chosen[active[q.owner[chosen]]]
        owners = q.owner[chosen]
        s = shapely.line_locate_point(rings[owners], shapely.points(xy[chosen]))
        arc = arc_indices(s, perimeters[owners], bins)
        np.add.at(counts, (owners, arc), 1)

    keep = part.table.loc[active, ["section", "profile_id", "truncated", "length_um"]]
    target = result.profiles.set_index("profile_id").loc[keep.profile_id, "area_um2"]
    areas = counts[active] * part.pitch**2
    require(
        np.allclose(areas.sum(axis=1), target.to_numpy(), rtol=1e-12, atol=1e-10),
        "Arc areas disagree with the primary allocation",
    )
    out = keep.loc[keep.index.repeat(bins)].reset_index(drop=True)
    out["closed"] = True
    out["arc"] = np.tile(np.arange(bins), len(keep))
    out["length_um"] = out.length_um / bins
    out["area_um2"] = areas.ravel()
    return out
