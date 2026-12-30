"""Known-answer physical assignment, support, and denominator tests."""

import numpy as np
import pandas as pd
import pytest
import shapely

from biology import geometry as geo


def cells(xy):
    out = pd.DataFrame(xy, columns=["x_um", "y_um"])
    out["cell_id"] = [f"u{i}" for i in range(len(out))]
    return out


def profiles(*g):
    return pd.DataFrame({"profile_id": [f"v{i}" for i in range(len(g))], "geometry": list(g)})


def run(p, c, viable=None, **kw):
    return geo.allocate(p, c, np.ones((7, 13), bool) if viable is None else viable, section="toy", **kw)


LEFT = shapely.box(2, 1, 4, 6)
RIGHT = shapely.box(9, 1, 11, 6)


def test_exact_rectangles_unique_owners_and_reordering():
    p = profiles(RIGHT, LEFT).assign(fold="held", depth_um=80)
    c = cells([(6.5, 2.5), (6.4999, 2.5), (2.1, 4), (4, 3), (-0.1, 0), (13, 4), (8, 2)])
    a = run(p, c, chunk_size=3)
    b = run(p.iloc[::-1], c, chunk_size=10000)
    pd.testing.assert_frame_equal(a.cells, b.cells)
    pd.testing.assert_frame_equal(a.profiles, b.profiles)
    assert a.cells.profile_id.tolist() == ["v0", "v1", "v0"]
    assert a.cells.tied.tolist() == [True, False, False]
    np.testing.assert_allclose(a.cells.distance_um, [2.5, 2.4999, 1])
    np.testing.assert_allclose(a.cells.wall_x_um, [9, 4, 9])
    assert a.cells.wall_y_um.tolist() == [2.5, 2.5, 2.0]
    assert a.audit["grid_pixels"] == 91 and a.audit["eligible_area_um2"] == 71
    assert a.audit["tied_pixels"] == 7 and a.audit["interior_pixels"] == 20
    assert a.audit["interior_cells"] == a.audit["off_support_cells"] == 2
    assert a.profiles.area_um2.tolist() == [39, 32]
    assert a.profiles.length_um.tolist() == [14, 14]
    assert a.profiles.fold.tolist() == ["held", "held"]
    assert "n_t" not in a.profiles and "n_ccl19" not in a.shells


def test_shell_thresholds_totals_and_optional_counts():
    d = [0.01, 20, 20.01, 40, 40.01, 80, 80.01, 150, 150.01]
    points = cells([(x + 4, 3) for x in d])
    points["t_cell"] = points["immune"] = [1, 1, 0, 0, 0, 1, 1, 1, 1]
    points["fibroblast"] = [0, 0, 1, 1, 0, 0, 0, 0, 0]
    points["ccl19_positive"] = [1, 0, 0, 1, 0, 0, 0, 0, 0]
    out = run(profiles(LEFT), points, np.ones((7, 160), bool))
    assert out.cells.shell.tolist() == [s for s in geo.SHELLS[:4] for _ in range(2)] + ["150+"]
    assert out.shells.n_cells.tolist() == [2, 2, 2, 2, 1, 4, 6]
    assert out.shells.n_t.tolist() == [2, 0, 1, 2, 1, 2, 3]
    assert out.profiles.n_cells.item() == out.audit["primary_cells"] == 4
    assert out.profiles.n_t.item() == out.profiles.n_immune.item() == 2
    assert out.profiles.n_fibroblast.item() == 2
    assert out.profiles.n_ccl19.item() == 1
    assert out.profiles.ccl19_fraction.item() == 0.5
    assert np.isnan(out.shells.ccl19_fraction.iat[0])
    assert out.shells.loc[~out.shells.cumulative, "area_um2"].sum() == 1110
    assert out.shells.area_um2.iat[0] + out.shells.area_um2.iat[1] == out.profiles.area_um2.item()


def test_rescale_translate_and_wall_projection():
    shape = shapely.box(104, 202, 108, 212)
    result = run(
        profiles(shape),
        cells([(111, 216), (110, 207), (110, 213)]),
        pitch_um=2,
        origin_um=(100, 200),
        return_partition=True,
    )
    assert result.audit["eligible_area_um2"] == 4 * (91 - 10)
    assert result.audit["length_um"] == 28
    np.testing.assert_allclose(result.cells.distance_um, [2, np.sqrt(5)])
    np.testing.assert_allclose(result.cells.wall_x_um, [108, 108])
    np.testing.assert_allclose(result.cells.wall_y_um, [207, 212])
    np.testing.assert_allclose(result.partition.coords([1], [2]), [[105, 203]])
    foot = shapely.line_interpolate_point(shape.exterior, result.cells.arc_um.to_numpy())
    np.testing.assert_allclose(shapely.get_coordinates(foot), result.cells[["wall_x_um", "wall_y_um"]])


def test_holes_are_inside_and_do_not_add_perimeter():
    ring = shapely.Polygon(shapely.box(1, 1, 8, 6).exterior, [LEFT.buffer(-0.4).exterior])
    result = run(profiles(ring), cells([(3, 3), (8.01, 3)]))
    assert result.audit["interior_pixels"] == 35
    assert result.audit["interior_cells"] == 1
    assert result.audit["length_um"] == 24
    assert result.cells.distance_um.item() == pytest.approx(0.01)


@pytest.mark.parametrize("how", ["declared", "touch", "damage"])
def test_censor_nearest_incomplete_profile_without_reassignment(how):
    viable = np.ones((7, 13), bool)
    p = profiles(LEFT, RIGHT)
    if how == "declared":
        p["truncated"] = [True, False]
    elif how == "touch":
        p.at[0, "geometry"] = shapely.box(0, 1, 4, 6)
    else:
        viable[2, 2] = False
    result = run(p, cells([(5, 3), (7, 4)]), viable)
    assert result.profiles.profile_id.tolist() == ["v1"]
    assert result.censored.profile_id.tolist() == ["v0"]
    assert result.audit["censored_cells"] == 1 and result.audit["censored_pixels"] > 0
    assert result.audit["length_um"] == 14
    assert result.cells.cell_id.tolist() == ["u1"]


def test_unsupported_components_and_no_corner_leakage():
    viable = np.zeros((14, 15), bool)
    viable[:7, :7] = True
    viable[7:, 7:] = True
    c = cells([(5, 3), (7.5, 7.5), (8, 2)])
    result = run(profiles(LEFT), c, viable)
    assert result.audit["components"] == 2
    assert result.audit["off_support_cells"] == result.audit["unowned_cells"] == 1
    assert result.audit["unowned_pixels"] == 56
    assert result.audit["assigned_pixels"] == 39
    assert result.cells.support_component.tolist() == [1]


def test_empty_profiles_cells_tissue():
    assert run(profiles(), cells([(2.5, 3)])).audit["unowned_pixels"] == 91
    empty = run(profiles(LEFT), cells([]))
    assert empty.profiles.n_cells.item() == 0 and empty.profiles.area_um2.item() == 81
    assert empty.cells.empty and "wall_x_um" in empty.cells
    none = run(profiles(LEFT), cells([(2, 3)]), np.zeros((7, 13), bool))
    assert none.audit["off_support_pixels"] == 91 and none.audit["length_um"] == 0
    assert none.audit["off_support_cells"] == 1 and none.profiles.empty
    assert none.shells.empty and none.audit["eligible_area_um2"] == 0


def test_nested_or_touching_silhouettes_censor_both():
    for other in (shapely.box(4, 3, 5, 5), shapely.box(2.1, 2, 3, 3)):
        result = run(profiles(LEFT, other), cells([(7, 3)]))
        assert result.censored.intersecting.all()
        assert result.audit["censored_profiles"] == 2
        assert result.audit["censored_cells"] == 1
        assert result.audit["length_um"] == 0


def test_segment_distance_against_direct_formula():
    triangle = shapely.Polygon([(1, 1), (5, 1), (1, 5)])
    result = run(profiles(triangle), cells([(3, 4)]))
    assert result.cells.distance_um.item() == pytest.approx(1 / np.sqrt(2))
    np.testing.assert_allclose(result.cells[["wall_x_um", "wall_y_um"]], [[2.5, 3.5]])


def test_rejects_malformed_data():
    p = profiles(LEFT, RIGHT)
    c = cells([(1, 3), (5, 5)])
    for bad in (
        c.assign(section="other"),
        c.assign(cell_id="same"),
        c.assign(x_um=np.nan),
        c.assign(immune=0, t_cell=1),
        c.assign(fibroblast=[True, None]),
        c.assign(ccl19_positive=True),
        c.assign(profile_id="already assigned"),
    ):
        with pytest.raises(ValueError):
            run(p, bad)
    for bad in (
        p.assign(profile_id="duplicate"),
        p.assign(lineage="other"),
        profiles(shapely.Polygon([(1, 1), (4, 4), (1, 4), (4, 1)])),
    ):
        with pytest.raises(ValueError):
            run(bad, c)
    with pytest.raises(ValueError):
        run(p, c, pitch_um=0)
    with pytest.raises(ValueError):
        run(p, c, np.ones((7, 13)))
