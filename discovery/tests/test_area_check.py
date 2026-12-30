"""Synthetic boundary, projection, duplicate mask and molecular safeguards."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely

from arborst.common import verify
from discovery import area_check as audit
from refinement import records


def test_overlap_respects_component_origins_and_half_open_bounds():
    a = np.zeros((7, 9), bool)
    b = np.zeros((10, 4), bool)
    a[3, 5:7] = True
    b[2, 0] = True
    assert audit.overlap((a, [100, 100]), (b, [105, 101])) == (24, 1)
    assert audit.overlap((b, [105, 101]), (a, [100, 100])) == (24, 1)
    assert audit.overlap((a, [100, 100]), (b, [105, 102])) == (20, 0)
    assert audit.overlap((a, [100, 100]), (b, [109, 101])) == (0, 0)
    with pytest.raises(ValueError, match="origin"):
        audit.overlap((a, [100, 100]), (b, [105.5, 101]))


def test_shell_boundaries_include_exact_outer_value():
    d = [0.0001, 20, np.nextafter(20.0, 21.0), 40, 40.01, 80, 81, 150, 151]
    assert audit.shells(d).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4]
    with pytest.raises(ValueError, match="Non-exterior"):
        audit.shells([0.0])


def test_shift_excludes_void_other_islands_and_past_edge():
    b = np.array([[0, 1, 2, 3, -2, 1, 4]], dtype=np.int8)
    comp = np.array([[1, 1, 1, 2, 2, 2, 2]])
    shifted, count = audit.shifted(b, comp, 2)
    assert shifted.tolist() == [[2, -1, -1, 1, -1, -1, -1]]
    assert count == {
        "source": 6,
        "common": 2,
        "different_component": 1,
        "destination_unassigned": 1,
        "past_grid_edge": 2,
    }
    empty, count = audit.shifted(b, comp, 100)
    assert count["past_grid_edge"] == 6 and np.all(empty == audit.VOID)


def test_closed_square_contact_and_grid_clipping():
    cc = np.ones((12, 12), np.int32)
    cc[:, 4:7] = 0
    cc[:, 7:] = 2
    inside = np.zeros_like(cc, dtype=bool)
    # Touch a missing square and a second island exactly at integer x.
    ids, bad = audit.contact(shapely.box(103, 202, 107, 204), cc, [100, 200], inside)
    assert ids == [1, 2] and bad and inside.sum() == 8
    ids, bad = audit.contact(shapely.box(100, 202, 101, 204), cc, [100, 200], inside)
    assert ids == [1] and bad
    ids, bad = audit.contact(shapely.box(108, 205, 109, 207), cc, [100, 200], inside)
    assert ids == [2] and not bad


def test_tied_points_and_multiple_segments_of_one_owner():
    tree = audit.Segments([shapely.box(0, 1, 3, 5), shapely.box(7, 1, 9, 5)], [1, 0])
    xy = np.array([[5.0, 3.0], [3.0, 7.0], [8.0, 8.0], [10.0, 6.0]])
    owner, d, tied = tree.nearest(xy)
    assert owner.tolist() == [0, 0, 1, 1]
    assert tied.tolist() == [True, False, False, False]
    for point, k, dist in zip(xy, owner, d, strict=True):
        assert tree.project(point, k) == pytest.approx(dist)


def test_replay_censors_truncated_owners_and_does_not_reassign():
    profiles = pd.DataFrame(
        {
            "profile_id": ["a", "b", "c", "d"],
            "truncated": [False, True, False, False],
            "geometry": [
                shapely.box(104, 204, 108, 209),
                shapely.box(114, 204, 118, 209),
                shapely.box(150, 204, 160, 209),
                shapely.box(159, 204, 162, 209),
            ],
        }
    )
    mask = np.ones((19, 100), bool)
    mask[:, 68:70] = False
    band, _, qc, _, errors = audit.replay(profiles, mask, [100, 200])
    assert qc["assigned_profiles"] == 1 and qc["censored_profiles"] == 3
    assert qc["components"] == 2
    assert band[6, 5] == audit.INTERIOR
    assert band[6, 9] == 0
    assert band[6, 12] == audit.CENSORED
    assert band[6, 69] == audit.VOID and band[6, 90] == audit.EMPTY
    assert max(errors.values()) < audit.EPS


def test_molecular_flooring_exclusions_and_double_count_detection(tmp_path):
    path = tmp_path / "synthetic.parquet"
    t = pd.DataFrame(
        {
            "cell_id": ["UNASSIGNED"] * 9,
            "is_gene": [True] * 8 + [False],
            "qv": [20.0] * 7 + [19.0, 30.0],
            "feature_name": ["CD3E"] * 6 + ["PECAM1", "CD3G", "CD3E"],
            "x_location": [1.9, 2.0, 2.99, 3.0, 4.0, 5.0, 2.0, 3.0, 2.0],
            "y_location": [6.5] * 9,
        }
    )
    t.to_parquet(path, index=False)
    band = np.array([[0, 2, -2]], dtype=np.int8)
    q = audit.molecular(path, [(np.array([2, 6]), band, np.full_like(band, -1))])
    assert q["all_genic_q20"] == 7 and q["non_input_q20"] == 6
    assert q["on_support"] == 4 and q["assigned"] == 3
    assert q["0-20"] == 2 and q["40-80"] == 1
    with pytest.raises(ValueError, match="Repeated"):
        audit.molecular(path, [(np.array([2, 6]), band, band)] * 2)


def test_exclude_invalid_float_positions_before_binning(tmp_path):
    path = tmp_path / "sentinel.parquet"
    t = pd.DataFrame(
        {
            "cell_id": ["A", "B", "A", "UNASSIGNED", "C", "C", "C", "C", "C"],
            "feature_name": ["CCL19"] * 9,
            "qv": [25.0] * 9,
            "is_gene": [True] * 9,
            "x_location": [0, np.nextafter(2.0, 0.0), 2, -1e32, 1e31, np.nan, -0.2, 1, 1],
            "y_location": [0.5] * 7 + [1.0, -1.0],
        }
    )
    # Preserve IEEE NaN explicitly. DataFrame.to_parquet would replace it
    # with an Arrow null, which is outside the frozen coordinate schema.
    table = pa.table({k: pa.array(t[k].to_numpy(), from_pandas=False) for k in t})
    assert table.column("x_location").null_count == 0
    pq.write_table(table, path)
    band = np.array([[0, 1]], dtype=np.int8)
    with np.errstate(over="raise", invalid="raise"):
        q = audit.molecular(path, [(np.array([0, 0]), band, np.full_like(band, -1))], [2, 1])
    assert q["assigned"] == 2 and q["0-20"] == q["20-40"] == 1
    assert q["outside_native"] == q["outside_native_target_q20"] == 7
    assert q["outside_native_assigned_to_cell_q20"] == 6
    assert q["int64_risk_genic_q20"] == 2


def test_full_receipt_is_current():
    q = records.receipt(audit.OUT)
    verify(q["sources"])
    assert q["status"] == "verified"
    assert [q[k] for k in ("sections", "regions", "shared_regions")] == [20, 14, 4]
    over = q["region_intersection"]
    assert over["pairs"] == 8 and over["intersecting_rectangles"] == 2
    assert over["grid"] == 2223632 and over["supported"] == over["assigned"] == 0
    assert sum(q["bands_um2"].values()) == 58690927
    assert q["segments"]["assigned_or_excluded_pixels_checked"] == 78564938
    assert q["segments"]["owner_or_band_disagreements"] == 0
    assert max(q["segments"]["max_abs_distance_error_um"].values()) < audit.EPS
    mol = q["molecules"]
    assert mol["assigned"] == sum(mol[k] for k in audit.SHELLS) == 23347796
    assert mol["duplicate_supported_rows"] == 0
    assert mol["raw_rows"] == 132010897 and mol["all_genic_q20"] == 121235669
    assert mol["regions_with_outside_native"] == 1
    assert mol["outside_native"] == 77 and mol["outside_native_genic_q20"] == 70
    assert mol["int64_risk"] == 45 and mol["int64_risk_genic_q20"] == 41
    assert mol["outside_native_assigned_to_cell_q20"] == 64 and mol["outside_native_target_q20"] == 0
    assert q["shift_pixels"]["common"] == 38266058 and mol["common"] == 16360889
