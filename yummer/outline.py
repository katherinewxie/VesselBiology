"""Export closed blood wall pixel polygons in Xenium native image coordinates.

Method A also supplies a simplified outline for shape statistics. The exchange
polygons instead trace the exact area used in the section comparisons.
"""

import numpy as np
import shapely
from scipy import ndimage

from arborst.common import require


def trace(pixels, x0, y0):
    """Join horizontal runs of whole pixels, retaining holes and point contacts."""
    require(pixels.dtype == bool and pixels.ndim == 2 and pixels.any(), "Empty pixel group")
    delta = np.diff(np.pad(pixels.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, left = np.nonzero(delta == 1)
    endrow, right = np.nonzero(delta == -1)
    require(np.array_equal(rows, endrow) and np.all(right > left), "Run length error")
    strips = shapely.box(x0 + left, y0 + rows, x0 + right, y0 + rows + 1)
    # Removing only collinear vertices retains the exact pixel boundary.
    geom = shapely.union_all(strips).simplify(0, preserve_topology=True)
    require(geom.geom_type in ("Polygon", "MultiPolygon") and geom.is_valid, "Unusable pixel geometry")
    return geom


def validate(geom, pixels, x0, y0, anchor):
    """Confirm pixel support, origin, area, holes and the native anchor on each export."""
    h, w = pixels.shape
    require(
        geom.is_valid and geom.area == int(pixels.sum()) and geom.bounds == (x0, y0, x0 + w, y0 + h),
        "Shape and pixel footprint disagree",
    )
    require(shapely.contains_xy(geom, *anchor), "Anchor off exported wall")
    # Test every pixel center in the bounding box, including the gaps.
    y, x = np.ogrid[:h, :w]
    actual = shapely.contains_xy(geom, x + x0 + 0.5, y + y0 + 0.5)
    require(np.array_equal(actual, pixels), "Rasterization differs from the Method A patch")


def polygons(table, ids, grid):
    require(grid.pitch == 1 and ids.shape == tuple(grid.shape), "Use the native 1 µm wall lattice")
    for k, (row, sl) in enumerate(zip(table.itertuples(), ndimage.find_objects(ids), strict=True), 1):
        require(k == row.local_id and sl is not None, "Mismatch in profile numbering")
        subset = ids[sl] == k
        x0 = grid.x0 + sl[1].start
        y0 = grid.y0 + sl[0].start
        shape = trace(subset, x0, y0)
        validate(shape, subset, x0, y0, (row.anchor_x_um, row.anchor_y_um))
        require(shape.area == row.area_um2, "Profile area mismatch")
        yield shape


def check_features(features, ids, grid):
    """Reconstruct the mask from each serialized GeoJSON feature."""
    for k, (feature, sl) in enumerate(zip(features, ndimage.find_objects(ids), strict=True), 1):
        props = feature["properties"]
        shape = shapely.geometry.shape(feature["geometry"])
        require(
            props["profile_id"].endswith(f".A.blood.{k:06d}")
            and props["area_um2"] == shape.area == props["direct_um2"] + props["added_um2"],
            "Incorrect vector record",
        )
        validate(
            shape,
            ids[sl] == k,
            grid.x0 + sl[1].start,
            grid.y0 + sl[0].start,
            (props["anchor_x_um"], props["anchor_y_um"]),
        )
