"""Independent known-answer tests for the pooled design audits."""

import itertools
import math

import numpy as np
import pandas as pd
import pytest
import shapely as sg
from scipy.stats import binom, binomtest

from . import arcs, diagnostic, distance, pairing, points, support
from .freeze import OUT, read


def test_equal_count_does_not_fix_expected_coverage():
    areas = np.array([3, 1, 0])
    lengths = np.array([2.0, 3.0, 7.0])
    v = arcs.expected(areas, lengths, [1, 2])
    for i, n in enumerate([3, 6]):
        # Exact enumeration on four equal-area sites with three in the same bin.
        grid = [0, 0, 0, 1]
        exact = sum(sum(lengths[j] for j in set(p)) for p in itertools.product(grid, repeat=n)) / (4**n)
        assert v[i, 1] == pytest.approx(exact)
        assert v[i, 0] == pytest.approx(sum(lengths) * (1 - (2 / 3) ** n))


def test_projection_origin_and_zero_area():
    idx = np.array([0, 0, 0, 1, 2])
    positions = np.array([0.0, 19.0, 40.0, 0.0, 0.0])
    for phase, answer in [(0, [3, 0, 1, 0]), (0.5, [2, 1, 1, 0])]:
        area, seg = arcs.partition(
            idx,
            positions,
            np.array([40.0, 70.0, 44.0]),
            np.array([2, 0, 2]),
            np.array([True, False, True]),
            phase,
        )
        assert area.tolist() == answer and seg.tolist() == [20, 20, 22, 22]


@pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.71, 1.0])
def test_independent_loss_against_full_enumeration(p):
    labels = [0, 0, 1, 2, 2, 3]
    expected = 0.0
    for keep in itertools.product([False, True], repeat=len(labels)):
        if len(set(itertools.compress(labels, keep))) >= 2:
            expected += p ** sum(keep) * (1 - p) ** (len(keep) - sum(keep))
    assert diagnostic.at_least_two([2, 1, 2, 1], p) == pytest.approx(expected, abs=1e-12)
    assert diagnostic.at_least_two([13], p) == pytest.approx(0.0, abs=1e-12)


def test_tie_between_groups_not_reallocated_to_eligible_group():
    shapes = np.array([sg.box(x, 0, x + 1, 1) for x in [0, 2, 8, 5, -2, -4, 10]])
    e = np.arange(len(shapes)) < 3
    i, g, j, h, ties = support.assignment(shapes, e, ~e, 1.0, 12.0)
    assert i.tolist() == [0, 1, 2] and ties == 1 and set(j) == {4, 5, 6}
    assert g[0] == g[1] != g[2]
    assert dict(zip(j, h, strict=True)) == {4: g[0], 5: g[0], 6: g[2]}
    groups, _ = diagnostic.linked(shapes, (~e).astype(int), 1.0, 12.0)
    assert list(groups.values()) == [([0, 1], [4, 5])]


def test_molecule_denominator_and_competitor():
    shapes = pd.Series(
        [sg.box(0, 0, 6, 6), sg.box(4, 1, 9, 6), sg.box(18, 0, 22, 4)], index=["a", "b", "c"]
    )
    tx = pd.DataFrame(
        {
            "cell_id": ["a", "a", "b", "UNASSIGNED", "c", "UNASSIGNED"],
            "x_location": [2, 4.5, 7, 11, 20, 24],
            "y_location": [3] * 6,
            "overlaps_nucleus": [1, 1, 1, 0, 1, 0],
        }
    )
    v = points.tally(tx, shapes, pd.Series([0, 2], index=["a", "b"]), [0, 5, 15])
    assert v["assigned_and_unknown"].sum(axis=1).tolist() == [2, 2, 1, 1]
    assert v["assigned_and_unknown"][:, 5].sum() == 2
    assert v["nuclear_interior1"].sum() == 4
    assert v["no_competitor"].sum() == 2


def test_tail_overlap_and_support():
    x = np.arange(1, 21, dtype=float)
    y = x.copy()
    y[-1] = 0
    record = distance.pooled([distance.summary(x, y)])
    assert record["tail"] == 2 and record["shared_fraction"] == 0.5
    # Each site can see only blood cells in its own tissue component.
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [6.0, 8.0]])
    comp = np.array([1, 2, 3])
    raw = np.array([[1.0, 1.0], [4.0, 4.0]])
    out = distance.component_queries(xy, comp, raw, np.array([1, 2]), sg.buffer(sg.points(raw), 0.5))
    assert out[1, 1] == pytest.approx(math.sqrt(18))
    assert np.isnan(out[2]).all()


def test_sign_resolution_by_independent_cdf():
    data = pairing.collect()
    assert data == read(OUT / "pairing.json")
    for row in data["values"]:
        n = row["n"]
        for den in [20, 40]:
            entry = row[str(den)]
            k = entry["max_minority"]
            if k >= 0:
                assert binomtest(k, n).pvalue <= 1 / den
            assert binomtest(k + 1, n).pvalue > 1 / den
            q = np.array(data["labels"]) / 100
            np.testing.assert_allclose(
                entry["probability"], binom.cdf(k, n, q) + binom.sf(n - k - 1, n, q), atol=1e-13
            )
