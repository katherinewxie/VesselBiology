"""Closed-form cases and independent data-integrity checks for geometry A."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from arborst.common import verify as check_files
from discovery import verify
from refinement import records


def test_uneven_arms_and_unsupported_strata():
    use = np.array([1, 1, 1, 1, 1, 1, 1, 0], bool)
    group = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    high = np.array([1, 1, 0, 1, 0, 0, 1, 0], bool)
    event = np.array([1, 0, 1, 1, 0, 0, 1, 0], bool)
    observed = verify.balanced(use, high, event, group)
    assert observed == {
        "eligible": 7,
        "used1": 3,
        "used0": 3,
        "strata": 2,
        "weight": 4 / 3,
        "left": 0.75,
        "right": 0.5,
        "delta": 0.25,
        "y1": 2,
        "y0": 1,
    }
    reverse = verify.balanced(use, ~high, event, group)
    assert reverse["delta"] == -0.25
    empty = verify.balanced(use, high, event, range(len(group)))
    assert empty["weight"] == 0 and empty["delta"] is None


def test_confirm_source_order_mixed_types_and_missing_annotations():
    raw = pd.DataFrame({"cell_id": ["e", "b", "c", "u", "z"], "call": ["blood"] * 5})
    atlas = pd.DataFrame(
        {
            "annotation": ["VE3_Ven", "VE4_Cap", "VE3_Ven_APLN+", None, "VE1_Art"],
            "SELE": [0, 0, 0, 1, 0],
            "SELP": [0, 1, 0, 0, 0],
            "ICAM1": [0] * 5,
        }
    )
    profiles = pd.DataFrame(
        {"source_cell_ids": [["e", "u"], ["b"], ["e", "z"], ["e", "c"], ["u"]]},
        index=["A", "B", "C", "D", "E"],
    )
    pairs = pd.DataFrame({"profile_id": list("AABCCDDE"), "cell_id": [0, 3, 1, 0, 4, 0, 2, 3]})
    marks = verify.profile_markers(raw, atlas, profiles, pairs, list("EDCBA"))
    assert list(marks["type"]) == [0, 3, 0, 4, 3]
    assert list(marks.active) == [True, False, False, True, True]
    with pytest.raises(ValueError, match="Source index"):
        verify.profile_markers(raw, atlas, profiles, pairs.iloc[:-1], ["B"])


def test_closed_radius_and_self_exclusion():
    t = pd.DataFrame(
        {
            "x_um": [0.0, 30.0, 30.01, 1.0, 100.0],
            "y_um": [0.0] * 5,
            "profile_id": list("AAABC"),
            "t_cell": [True, False, False, True, True],
        }
    )
    assert verify.neighbor(t).tolist() == [False, True, False, False, False]


def test_concentration_and_conditional_null_against_complete_enumeration():
    # One mixed stratum with six cells and three positives. Two additional strata are fixed.
    owners = np.array([0, 0, 0, 2, 3, 4, 1, 1, 5])
    labels = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0], bool)
    groups = [0] * 6 + [1, 1, 2]
    exact = []
    for choice in combinations(range(6), 3):
        counts = [0, 1, 0, 0, 0, 0]
        for i in choice:
            counts[owners[i]] += 1
        exact.append(sum(sorted(counts)[-2:]) / 4)
        assert verify.concentration(counts) == exact[-1]
    a, b, movable, bins = verify.shuffled(owners, labels, groups, 6, [114], 8192, 8192)
    assert bins == 3 and movable == 6
    for sample in (a, b):
        assert set(sample) == set(exact)
        assert abs(np.mean(sample) - np.mean(exact)) < 0.01
    with pytest.raises(ValueError, match="denominator"):
        verify.concentration([0] * 12)


def test_donor_weights_ties_sign_flips_and_loo():
    def one(d, high, weight):
        return (
            d,
            "S1",
            {
                "weight": weight,
                "left": high,
                "right": 0,
                "delta": high,
                "eligible": 40,
                "used1": 8,
                "used0": 16,
                "strata": 2,
            },
        )

    rows = [one("a", 1, 5), one("a", 0.5, 11), one("b", 0.25, 5), one("c", 0.0, 4.99)]
    donors, s = verify.reduce_sections(rows, 5)
    assert s["available"] == 160 and s["eligible"] == 120 and s["left"] == 0.5
    assert [d["delta"] for d in donors] == [0.75, 0.25]
    assert s["sections"] == 3 and s["strata"] == 6
    results = verify.inference([0.25, 0.5, 0.75, 0.0], 1, 2000)
    assert (results["n"], results["pos"], results["neg"], results["ties"]) == (4, 3, 0, 1)
    assert results["sign"] == results["flip"] == 0.25
    assert results["loo"] == [0.25, 0.5]
    assert verify.inference([0, 0], 1, 50)["sign"] is None
    assert verify.inference([], 1, 50)["mean"] is None


def test_adjusted_pvalues_for_ties_and_missing_slots():
    test = verify.adjusted({"a": 0.01, "b": 0.01, "c": 0.04, "d": None})
    assert test["a"] == test["b"] == {"bh": 0.02, "holm": 0.04}
    assert test["c"] == pytest.approx({"bh": 0.16 / 3, "holm": 0.08}, abs=1e-15)
    assert test["d"] == {"bh": None, "holm": None}
    with pytest.raises(ValueError, match="Mismatch"):
        verify.compare({"test": [1.0, 0.6]}, {"test": [1.0, 0.8]})


def test_published_audit_is_current():
    record = records.receipt(verify.OUT)
    check_files(record["sources"])
    assert record["status"] == "verified"
    assert (record["sections"], record["donors"], record["retained_profiles"]) == (20, 8, 4755)
    assert (record["primary_tests"], record["measurement_checks"]) == (18, 9)
    assert record["section_comparisons"] == 20 * 27
    assert record["assigned_centroids"] == 127178 and record["analysis_centroids"] == 127177
    assert record["max_wall_distance_error_um"] < 1e-8
    assert record["max_statistic_error"] <= verify.TOL
    null = record["nulls"]
    assert null["sections_by_target"] == 40
    assert null["max_abs_difference_in_pooled_mc_se"] < null["tolerance_mc_se"]
    assert (
        null["replayed_draws_each"] == 4999
        and null["independent_cell_permutations_each"] == verify.N_NEW
    )
