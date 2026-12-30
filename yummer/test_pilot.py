"""Small regression cases separate from the private analysis data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .alternative import alternative
from .balance import continuous
from .circles import moving_sum
from .compare import contrast
from .core import GENES, calls
from .infer import representative
from .prepare import islands
from .tiles import by_pixel, compute, edge_distance, overlap, pairs


def markers(*items):
    return pd.DataFrame(items, columns=GENES).fillna(0).astype(int)


def test_marker_rule_is_multi_gene_and_tracks_uncertain_cells():
    base = {"Pecam1": 2, "Cdh5": 1}
    table = markers(
        {},
        {"Pecam1": 4},
        base,
        base | {"Car4": 1},
        base | {"Cdh5": 2},
        {"Erg": 2, "Kdr": 2},
        {"Erg": 2, "Tie1": 2},
        {"Pecam1": 2, "Tie1": 2, "Prox1": 1},
        base | {"Pecam1": 3, "Flt4": 1, "Pdpn": 1},
        {"Flt4": 1, "Pdpn": 1},
    )
    assert list(calls(table)) == [
        "other",
        "uncertain",
        "uncertain",
        "blood",
        "blood",
        "uncertain",
        "blood",
        "uncertain",
        "uncertain",
        "uncertain",
    ]


def test_marker_sensitivities_only_restrict_primary_calls():
    positive = {"Cdh5": 3, "Pecam1": 1}
    table = markers(
        positive,
        positive | {"Ptprc": 1, "Adgre1": 1, "Kdr": 1},
        positive | {"Vwf": 1},
        {"Kdr": 3, "Tie1": 2},
        {"Ecscr": 2, "Clec14a": 2},
    )
    assert list(np.flatnonzero(calls(table) == "blood")) == [0, 1, 2, 3]
    for mode, idx in [("strict", [1]), ("dual", [0, 1, 2]), ("held", [2]), ("immune", [0, 2, 3])]:
        assert list(np.flatnonzero(calls(table, mode) == "blood")) == idx
    assert list(np.flatnonzero(alternative(table) == "blood")) == [4]


def test_profile_anchor_inside_concave_patch_and_tie_break():
    ids = np.array([[1, 1, 1, 0, 2, 2], [1, 0, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=np.int32)
    locations = representative(ids)
    assert locations.tolist() == [[1, 0], [4, 0]]
    assert list(ids[locations[:, 1], locations[:, 0]]) == [1, 2]
    assert representative(np.zeros_like(ids)).shape == (0, 2)


def test_tissue_islands_and_distances_include_holes_and_crop_edges():
    small = np.zeros((6, 8), bool)
    small[:5, :5] = True
    small[2, 2] = False
    small[5, 5] = small[5, 7] = True
    keep, n, area = islands(small.repeat(4, axis=0).repeat(4, axis=1))
    assert n == 2 and area == 25 * 16 and keep.sum() == area
    assert keep[20, 20] and not keep[20, 28] and not keep[10, 10]
    distances = edge_distance(keep)
    assert distances[0, 0] == distances[7, 9] == 1 and distances[10, 10] == 0


@pytest.mark.parametrize("width,offset", [(2, 0), (2, 1), (4, 2), (200, 100)])
def test_shifted_partition_retains_partial_tile_area(width, offset):
    im = np.arange(77).reshape(7, 11)
    grid = by_pixel(im, width, offset)
    row, col = np.indices(im.shape)
    idx = (row + offset) // width * ((im.shape[1] + offset + width - 1) // width) + (
        col + offset
    ) // width
    assert np.array_equal(grid, np.bincount(idx.ravel(), weights=im.ravel()))
    assert grid.sum() == im.sum()


def test_density_weights_and_direction():
    d = pd.DataFrame({"area": [2, 8], "wall_pct": [50, 0], "profile_mm2": [500000, 0]})
    out = compute(d)
    assert out["wall_pct"] == 10 and out["profile_mm2"] == 100000 and out["area_mm2"] == 1e-5
    c = contrast([{"a": 1, "b": 0}, {"a": 0.25, "b": 1}])
    assert c == {"a": {"delta": -0.75, "ratio": 0.25}, "b": {"delta": 1, "ratio": None}}


def test_bins_match_common_mass_and_drop_sparse_context():
    groups = []
    for areas in ([1, 1, 1, 4, 4, 4, 8, 8], [1, 2, 3, 1, 2, 3, 4, 4]):
        groups.append(pd.DataFrame({"stratum": list("aaabbbcc"), "area": areas, "eligible": True}))
    weights, summary = overlap(groups)
    for w in weights:
        assert w[:3].sum() == pytest.approx(2) and w[3:6].sum() == pytest.approx(4) and w[6:].sum() == 0
    assert summary.weight.tolist() == pytest.approx([1 / 3, 2 / 3, 0])
    assert all((w == 0).all() for w in overlap(groups, minimum=4)[0])


def test_overlap_means_equal_without_using_vascular_outcomes():
    frames = [
        pd.DataFrame(
            {
                "eligible": [True] * 6 + [False],
                "area": [2, 3, 2, 2, 1, 3, 4],
                "width_um": 2,
                "x": np.arange(7) + i,
                "wall_pct": 100 * i,
            }
        )
        for i in (0, 1)
    ]
    ws = continuous(frames, ["x"])
    means = [np.average(d.x, weights=w) for d, w in zip(frames, ws, strict=True)]
    assert abs(means[0] - means[1]) < 1e-8 and all(w[-1] == 0 for w in ws)
    frames[0]["wall_pct"] = 900
    for u, v in zip(ws, continuous(frames, ["x"]), strict=True):
        assert np.array_equal(u, v)
    assert continuous([d.iloc[:1] for d in frames], ["x"]) is None


def test_calipers_do_not_reuse_or_force_distant_fields():
    frames = [
        pd.DataFrame(
            {
                "eligible": True,
                "edge_um": edge,
                "immune": 0.1,
                "matrix": 0.2,
                "epithelial": 0,
                "cell_mm2": density,
                "median_counts": 500,
            }
        )
        for edge, density in [([20, 40, 800], [1e4] * 3), ([19, 42, 500], [1e4, 6e3, 1e4])]
    ]
    assert pairs(frames)[1].tolist() == [[0, 0], [1, 1]]
    assert pairs(frames, technical=True)[1].tolist() == [[0, 0]]


def test_disk_sum_does_not_wrap_opposite_boundaries():
    pts = np.zeros((5, 5))
    pts[0, 0] = pts[4, 4] = 1
    d = moving_sum(pts, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    assert d[0, 0] == d[1, 0] == d[4, 4] == 1 and d.sum() == 6
    assert d[0, 4] == d[4, 0] == 0


def test_molecular_compositions_and_subsampling():
    from .context_audit import hellinger, thin_distances

    c = np.array([[8, 4, 0], [80, 40, 0], [0, 0, 12]], int)
    h = hellinger(c)
    assert np.isclose(h[0, 1], 0, atol=2e-8) and h[0, 2] == 1 and np.allclose(h, h.T)
    assert np.array_equal(thin_distances(c, 10, 5, 7), thin_distances(c, 10, 5, 7))
    assert thin_distances(c, 10, 5, 7)[1, 2] == 1
    with pytest.raises(ValueError, match="Insufficient"):
        thin_distances(c, 13, 5, 7)


def test_molecular_matches_never_exceed_limits_or_reuse_fields():
    from .context_audit import match

    distance = np.array([[0.1, 0.2, 0.5], [0.2, 0.8, 0.6], [0.8, 0.9, 0.4]])
    valid = np.ones((3, 3), bool)
    valid[2, 2] = False
    i, j = match(distance, valid, 0.45)
    # Taking the shortest pair greedily would block the second admissible match.
    assert i.tolist() == [0, 1] and j.tolist() == [1, 0]
    assert not len(match(distance, valid, 0.01)[0])
