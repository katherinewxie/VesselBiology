"""Reference calculations for the conditional and paired-profile follow-ups."""

from itertools import combinations, permutations

import numpy as np
import pytest

from yummer.perivascular import compartments
from yummer.perivascular.coupling import compare, draws
from yummer.perivascular.paired_profiles import assignment, effects


def test_conditional_reference_keeps_fixed_strata():
    # A certain double positive, a stratum with fixed zero, and one with a random overlap.
    n, a, b = [np.array(x) for x in ([2, 3, 7], [2, 0, 3], [1, 1, 4])]
    sim = draws(n, a, b, np.random.default_rng(272), 30000)
    exact = np.array([1 + len(set(combo) & {0, 1, 2}) for combo in combinations(range(7), 4)])
    assert np.isclose(sim.mean(), exact.mean(), atol=0.015)
    assert np.isclose(sim.std(), exact.std(), atol=0.015)
    assert set(sim) == set(exact)
    D = np.r_[1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0].astype(bool)
    I = np.r_[1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0].astype(bool)
    keys = np.repeat(np.arange(3), n)
    r = compare(D, I, [keys], keys, np.random.default_rng(272), 3000)
    assert r["both"] == 3 and r["expected"] == pytest.approx(exact.mean())
    assert r["conditional_sd"] == pytest.approx(exact.std())
    assert r["variable_cells"] == 7 and r["eligible"] == 12 and r["variable_strata"] == 1
    w = [1 / 2, 2 / 3, 12 / 7]
    assert r["delta"] == pytest.approx(np.average([0.0, 0.0, 100 * (2 / 4 - 1 / 3)], weights=w))


def test_fixed_positive_ifn_does_not_inform_matched_gap():
    d = np.array([True, False, True])
    out = compare(d, np.ones(3, bool), [np.zeros(3)], np.zeros(3), np.random.default_rng(2), 1000)
    assert out["both"] == out["expected"] == out["null_hi"] == out["null_lo"] == 2
    assert out["weight"] == out["conditional_sd"] == out["eligible"] == 0 and "delta" not in out


def test_anchor_assignment_independently_optimizes_pair_count_then_cost():
    rng = np.random.default_rng(113)
    for n, m in [(1, 2), (4, 5), (5, 2), (3, 3)]:
        for _ in range(20):
            valid = rng.random((n, m)) < 0.5
            cost = rng.random((n, m)) * 100
            i, j = assignment(valid, cost)
            brute = min(
                (-k, sum(cost[u, v] for u, v in zip(rows, cols, strict=True)))
                for k in range(min(n, m) + 1)
                for rows in combinations(range(n), k)
                for cols in permutations(range(m), k)
                if all(valid[u, v] for u, v in zip(rows, cols, strict=True))
            )
            assert -len(i) == brute[0] and cost[i, j].sum() == pytest.approx(brute[1])
            assert len(i) == len(set(i)) == len(set(j)) and valid[i, j].all()


def test_omission_removes_pair_if_either_member_in_block():
    left = np.array([4, 0, 3, 1])[:, None]
    right = np.array([3, 2, 2, 1])[:, None]
    r = effects(left, right, np.array([1, 2, 3, 4]), np.array([2, 2, 4, 5]))
    assert r["higher"][0] == 2 and r["lower"][0] == 1
    assert r["delta"][0] == pytest.approx(0)
    assert r["drop_min"][0] == pytest.approx(-0.5)
    assert r["drop_max"][0] == pytest.approx(0.5)
    assert r["largest_share"] == pytest.approx(0.5)


def test_outcome_markers_and_source_evidence_disjoint():
    panels = compartments.PANEL
    sets = [set(v) for v in panels.values()]
    assert len(set.union(*sets)) == sum(map(len, sets)) == 26
    a = np.zeros((4, 12), int)
    a[0, 0] = 5
    a[1, :2] = 1
    a[2, :3] = 1
    a[3, :2] = [1, 2]
    assert compartments.score(a).tolist() == [False, False, True, True]
    assert compartments.score(a[:, :2]).all()
