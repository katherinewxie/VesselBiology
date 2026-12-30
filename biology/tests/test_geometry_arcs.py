"""Independent arc denominator checks on artificial polygons and pixel centres."""

import numpy as np
import pandas as pd
import pytest
import shapely

from biology.geometry import allocate
from biology.geometry_arcs import arc_areas, arc_indices


def fixture(polys, shape=(6, 6), return_partition=True):
    profiles = pd.DataFrame({"geometry": polys, "profile_id": np.arange(len(polys))})
    y, x = np.indices(shape)
    cells = pd.DataFrame(
        {"x_um": x.ravel() + 0.5, "y_um": y.ravel() + 0.5, "cell_id": np.arange(x.size)}
    )
    return allocate(
        profiles,
        cells,
        np.ones(shape, dtype=bool),
        section="test",
        return_partition=return_partition,
    )


def test_equal_arcs_square_and_boundaries():
    result = fixture([shapely.box(2, 2, 4, 4)])
    arcs = arc_areas(result, 4)
    assert arcs.arc.tolist() == [0, 1, 2, 3]
    assert arcs.length_um.tolist() == [2] * 4
    assert arcs.area_um2.tolist() == [8] * 4
    assert arcs.closed.all() and not arcs.truncated.any()
    np.testing.assert_array_equal(arc_indices([0, 1.999, 2, 4, 6, 8], 8, 4), [0, 0, 1, 2, 3, 3])


def test_arc_denominators_match_unique_nearby_cells():
    result = fixture([shapely.box(48, 22, 53, 37), shapely.box(57, 20, 63, 45)], (70, 122))
    assert (result.cells.distance_um > 40).any()
    picked = result.cells[result.cells.within_40].merge(
        result.profiles[["profile_id", "length_um"]], on="profile_id", validate="many_to_one"
    )
    picked["arc"] = arc_indices(picked.arc_um, picked.length_um)
    counts = picked.groupby(["profile_id", "arc"]).size()
    arcs = arc_areas(result, chunk_size=199).set_index(["profile_id", "arc"])
    assert len(arcs) == 16
    np.testing.assert_array_equal(counts.reindex(arcs.index, fill_value=0), arcs.area_um2)
    pd.testing.assert_frame_equal(arcs, arc_areas(result).set_index(["profile_id", "arc"]))
    result.profiles.at[0, "area_um2"] += 1
    with pytest.raises(ValueError, match="Arc areas disagree"):
        arc_areas(result)


def test_exclude_disconnected_and_truncated_without_reassignment():
    first = shapely.MultiPolygon([shapely.box(1, 1, 2, 2), shapely.box(3, 3, 4, 4)])
    other = shapely.box(0, 4, 1, 5)
    result = fixture([first, other])
    assert result.audit["censored_profiles"] == 1 and result.cells.arc_um.isna().all()
    assert arc_areas(result).empty
    assert arc_areas(fixture([])).empty
    with pytest.raises(ValueError, match="return_partition"):
        arc_areas(fixture([first], return_partition=False))
    for bad in ([-1], [8.5], [np.nan]):
        with pytest.raises(ValueError, match="arclength"):
            arc_indices(bad, 8, 4)
    with pytest.raises(ValueError, match="three"):
        arc_areas(result, bins=1)
