"""Analytic checks for overlap, donor weighting, missingness and multiplicity."""

import numpy as np
import pytest

from discovery.atlas_stats import holm, match, summarize


def test_balances_mixed_strata_and_skips_nonoverlap():
    # Left and right have the same outcome within strata but opposite mixes.
    g = np.array([0] * 10 + [1] * 10 + [2] * 5)
    left = np.array([True] * 9 + [False] + [True] + [False] * 9 + [True] * 5)
    out = match(left, ~left, g > 0, g[:, None])
    assert out["left"] == out["right"] == 0.5
    assert out["matched_left"] == out["matched_right"] == 10
    assert out["matched_events_left"] == 1 and out["matched_events_right"] == 9
    assert out["eligible"] == 25 and out["matched_strata"] == 2
    assert out["overlap"] == pytest.approx(1.8)


def test_weights_match_direct_sum_and_include_zeros():
    g = np.array([0, 0, 0, 1, 1])
    left = np.array([True, False, True, True, False])
    out = match(left, ~left, (g == 0) & left, g[:, None])
    assert out["delta"] == pytest.approx((2 / 3) / (2 / 3 + 1 / 2))
    assert out["right"] == 0
    assert match(left, ~left, left, np.arange(5)[:, None])["delta"] is None
    with pytest.raises(ValueError, match="Invalid contrast"):
        match(left, left, left, g[:, None])


def test_samples_before_donors_and_no_double_counting():
    def row(donor, positive, count):
        g = np.zeros((2 * count, 1))
        left = np.arange(2 * count) < count
        event = left if positive else ~left
        return dict(donor=donor, run=donor // 2, group="new", **match(left, ~left, event, g))

    rows = [row(1, True, 500), row(1, False, 10), row(2, True, 10), row(3, False, 1)]
    result = summarize(rows, minimum_overlap=2, uncertainty=True)
    assert result["delta"] == 0.5
    assert result["n"] == 2 and result["samples"] == 3
    assert result["donors_in_scope"] == 3 and result["samples_in_scope"] == 4
    assert result["ties"] == 1 and result["positive"] == 1 and result["sign_p"] == 1
    assert result["leave_donor"] == result["leave_run"] == [0.0, 1.0]
    assert summarize([], minimum_overlap=5)["delta"] is None
    many = summarize([row(i, True, 3) for i in range(1, 10)], minimum_overlap=1, uncertainty=True)
    assert many["delta"] == 1 and many["sign_p"] == pytest.approx(2 / 2**9)


def test_holm_preserves_empty_slot_and_monotonicity():
    original = {"a": 0.01, "b": 0.012, "c": 0.08, "d": None}
    assert holm(original) == {"a": 0.04, "b": 0.04, "c": 0.16, "d": None}
