"""Small, deterministic checks of the tumor-region calculations and safeguards."""

from itertools import product

import numpy as np
import pytest

from ..core import GENES
from . import domains, equalize, pairs, spatial, spread
from .discover import DROP


def test_score_excludes_original_detection_and_tissue_markers():
    assert len(domains.A) == len(set(domains.A)) == 12
    assert set(domains.A).isdisjoint(DROP)
    assert {"Bmp2", "Ptprc", *GENES} <= DROP


def test_weighted_split_is_optimal_and_does_not_break_ties():
    y = np.array([10.0, 31.0, 9.0, 10.0, 49.0, 0.0, 0.0, 18.0, 31.0])
    w = np.array([0.1, 0.2, 0.03, 0.07, 0.01, 0.12, 0.3, 0.11, 0.06])

    def within(c):
        loss = 0.0
        for take in (y < c, y >= c):
            loss += np.sum(w[take] * (y[take] - np.average(y[take], weights=w[take])) ** 2)
        return loss

    s = np.unique(y)
    cut = domains.split(y, w)
    assert cut not in s
    assert within(cut) == pytest.approx(min(within(x) for x in 0.5 * (s[1:] + s[:-1])))
    assert cut == pytest.approx(domains.split(y[::-1], w[::-1]))
    with pytest.raises(ValueError, match="constant field"):
        domains.split(np.ones(3), np.ones(3))


def test_common_cutoff_gives_equal_weight_to_each_section():
    def side(y, a):
        return {"disk": np.array(y), "disk_ok": np.array(y) >= 0, "area": np.array(a)}

    a = side([0, 10, -1], [1, 4, 300])
    b = side([16, 30, 55], [9, 7, 8])
    ref = domains.cutoff([a, b], "disk")
    a["area"] *= 1000
    assert domains.cutoff([b, a], "disk") == pytest.approx(ref)


def test_partial_edge_pixels_and_supported_holes():
    tissue = np.ones((39, 56), bool)
    tissue[24, 24] = False
    areas = domains.counts(tissue)
    assert areas.tolist() == [[624, 625, 150], [350, 350, 84]]
    chosen = np.array([[1, 0, 1], [1, 0, 0]], bool)
    full = domains.expand(chosen, tissue)
    assert full.sum() == areas[chosen].sum()
    assert not full[24, 24] and full.shape == tissue.shape
    tissue = np.ones((20, 23), int) * 625
    choice = np.zeros_like(tissue, dtype=bool)
    choice[1:9, 1:9] = True  # 64 squares pass the 40,000 µm² minimum.
    choice[11:19, 1:9] = True
    choice[12, 3] = False  # 63 squares are below the minimum.
    choice[1:19, 12:22] = True
    choice[4, 14] = False
    choice[10, 14] = False
    tissue[10, 14] = 0
    clean = domains.clean(choice, tissue)
    assert clean[1:9, 1:9].all() and not clean[11:19, 1:9].any()
    assert clean[4, 14] and not clean[10, 14]
    with pytest.raises(ValueError, match="Outside tissue"):
        domains.clean(np.ones_like(choice), tissue)


def test_center_leave_out_and_no_cells_at_distant_position():
    xy = np.array([[0, 0], [3, 4], [0, 10], [0, 11]], float)
    sites = np.array([[0, 0], [500, 500]], float)
    values = np.c_[np.ones(len(xy), int), np.array([1, 2, 4, 8])]
    assert domains.aggregate(xy, values, sites, 10, 5).tolist() == [[1, 4], [0, 0]]
    assert domains.aggregate(xy, values, sites, 10, 0).tolist() == [[3, 7], [0, 0]]


def test_disputed_area_extrema_equal_full_enumeration():
    rng = np.random.default_rng(192)
    base = np.r_[200, rng.integers(1, 180, len(spatial.TARGETS))].astype(float)
    choices = rng.integers(1, 100, (7, len(base))).astype(float)
    choices[:, 0] += 100
    actual = spatial.worst_ratio(base, choices)
    exhaustive = spatial.rates(base + np.array(list(product((0, 1), repeat=len(choices)))) @ choices)
    np.testing.assert_allclose(actual[0], exhaustive.min(axis=0))
    np.testing.assert_allclose(actual[1], exhaustive.max(axis=0))


def test_variable_block_areas_are_retained_in_resampling():
    z = np.zeros((3, len(spatial.TARGETS) + 1))
    z[:, 0] = [1, 1, 10]
    z[:, 1] = [1, 0, 0]
    np.testing.assert_allclose(spatial.delete_one(z)[:, 0], [0, 100 / 11, 50])
    a = spatial.bootstrap(z, 1000, np.random.default_rng(31))
    assert (a[:, 0] >= 0).all() and (a[:, 0] <= 100).all()
    assert np.any(np.isclose(a[:, 0], 100 / 12))  # one occurrence of each block
    assert np.any(np.isclose(a[:, 0], 100 / 3))  # one small positive, two small negative


def test_pair_algorithm_preserves_cardinality_before_distance():
    # Both left rows can match the first right row, but the second has no other match.
    i, j, cost = pairs.match(np.array([[0.0], [1.0]]), np.array([[0.1], [-1.0]]))
    assert i.tolist() == [0, 1] and j.tolist() == [1, 0]
    assert cost.sum() == pytest.approx(1.81)
    i, j, _ = pairs.match(np.array([[0.0], [4.0]]), np.array([[0.1], [2.0]]))
    assert i.tolist() == [0] and j.tolist() == [0]
    i, j, _ = pairs.match(np.array([[4.0, 1.0]]), np.array([[4.0, 3.0]]))
    assert len(i) == len(j) == 0
    with pytest.raises(ValueError, match="Match input"):
        pairs.match(np.array([[np.nan]]), np.array([[2.0]]))


def test_count_matching_never_adds_molecules():
    own = np.array([1, 2, 2, 4, 20, 38, 100])
    target = np.array([0, 1, 2, 2, 3, 4, 17, 27])
    requested = np.array([0, 1, 2, 2, 5, 92, 110])
    z = equalize.calibrate(own, target, requested)
    assert (np.diff(z) >= 0).all() and (z <= requested).all()
    assert z[-1] == 27 and z[2] == z[3]
    np.testing.assert_array_equal(equalize.calibrate(own, own, own), own)


def test_joint_hypergeometric_limits_and_expected_counts():
    rng = np.random.default_rng(381)
    x = np.array([[0, 0, 0], [5, 0, 2], [5, 0, 2], [4, 1, 3]])
    totals = np.array([0, 10, 7, 9])
    np.testing.assert_array_equal(equalize.marginal(x, totals, totals, rng), x)
    np.testing.assert_array_equal(equalize.marginal(x, totals, totals * 0, rng), x * 0)
    with pytest.raises(ValueError, match="Invalid cell depth"):
        equalize.marginal(x, totals, totals + 1, rng)
    m = np.tile([7, 3, 4], (20000, 1))
    total = np.full(len(m), 20)
    out = equalize.marginal(m, total, total // 2, rng)
    assert (out <= m).all() and (out.sum(axis=1) <= 10).all()
    np.testing.assert_allclose(out.mean(axis=0), [3.5, 1.5, 2], atol=0.04)


def test_second_nearest_uses_distinct_gene_planes():
    a = np.full(3, np.inf)
    b = a.copy()
    stack = np.array([[7, 4, 1], [6, 7, 2], [7, 1, 1], [15, 9, 11]])
    for value in stack:
        a, b = spread.add_dist(a, b, value)
    np.testing.assert_array_equal(a, np.sort(stack, axis=0)[0])
    np.testing.assert_array_equal(b, np.sort(stack, axis=0)[1])


def test_fragment_groups_use_true_pixel_gaps_and_transitive_links():
    from .fragmentation import close_pairs, components

    pieces = [
        np.array([[0, 0], [3, 0], [3, 1]]),
        np.array([[6, 5], [6, 6]]),
        np.array([[6, 11]]),
        np.array([[30, 20]]),
    ]
    edges = close_pairs(pieces, 10)
    assert edges.tolist() == [[0, 1, 25], [1, 2, 25]]
    all_patches = np.ones(4, bool)
    assert components(edges, all_patches, 4).tolist() == [1, 1, 1, 1]
    assert sorted(components(edges, all_patches, 5).tolist()) == [1, 3]
    assert sorted(components(edges, np.array([1, 0, 1, 1], bool), 5).tolist()) == [1, 1, 1]
    assert components(close_pairs(pieces[:1], 10), np.array([True]), 10).tolist() == [1]
