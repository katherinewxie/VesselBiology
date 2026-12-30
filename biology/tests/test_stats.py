"""Known-answer tests for conditional randomization and donor-level uncertainty."""

import numpy as np
import pandas as pd
import pytest

from biology import stats
from biology import stats_h20 as concentration


@pytest.fixture
def plan():
    result = stats.read_plan()
    result["primary"]["donor_resamples"] = 500
    return result


def test_h20_reranks_ceiling_zeros_ties_and_empty():
    values = [[6, 1, 1, 1, 1], [1, 1, 6, 1, 1], [2, 2, 2, 2, 2]]
    np.testing.assert_allclose(concentration.h20(values), [0.6, 0.6, 0.2])
    assert concentration.h20([4, 3, 1, 0, 0, 0]) == 7 / 8
    assert np.isnan(concentration.h20([0, 0, 0]))
    for bad in [[], [1, -1], [1, 2.5], [3, np.nan]]:
        with pytest.raises(ValueError):
            concentration.h20(bad)
    assert concentration.upper_tail(2, [1, 2, 3]) == 0.75
    assert concentration.upper_tail(4, [1, 2, 3]) == 0.25


def test_cell_sampling_matches_exact_combinatorics_without_replacement():
    # Drawing two of four AA/BB cells yields counts (0,2), (1,1), (2,0) in ratio 1:4:1.
    draws = concentration.draw_counts([2, 0, 2], 2, 30000, stats.rng(47))
    assert np.all(draws.sum(axis=1) == 2) and not draws[:, 1].any()
    np.testing.assert_allclose(np.bincount(draws[:, 0]) / len(draws), np.array([1, 4, 1]) / 6, atol=0.01)
    with pytest.raises(ValueError):
        concentration.draw_counts([1, 2], 4, 10, stats.rng(48))


def test_blocks_conserve_vectors_and_never_cross_locked_strata():
    cells = pd.DataFrame({"x_um": [1, 2, 51, 52, 101, 102, 151, 152], "y_um": 1})
    owners = np.repeat([0, 1, 2, 3], 2)
    labels = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
    strata = np.repeat([0, 1], 4)[:, None]
    draw, diag = concentration.shuffled_counts(cells, owners, labels, 4, strata, 200, stats.rng(11), 50)
    assert set(draw[:, 0]) == {0, 2} and set(draw[:, 2]) == {0, 1}
    assert np.all(draw[:, :2].sum(axis=1) == 2) and np.all(draw[:, 2:].sum(axis=1) == 1)
    assert diag["movable_cells"] == 6 and diag["movable_strata"] == 2


def fixture_section():
    p = pd.DataFrame(
        {
            "profile_id": np.arange(10),
            "section": "s",
            "donor": "sim",
            "fold": "held",
            "biopsy": "b",
            "length_um": 30,
            "area_um2": 500,
            "background_t_mm2": 1,
        }
    )
    c = pd.DataFrame(
        {
            "cell_id": np.arange(240),
            "profile_id": np.repeat(np.arange(10), 24),
            "section": "s",
            "x_um": np.arange(240),
            "y_um": 1,
            "support_component": 1,
            "appendage_um": 25,
            "depth_um": 50,
            "inflammation": 1,
            "distance_um": 40,
            "immune": np.tile(np.arange(24) < 20, 10),
            "t_cell": np.repeat(np.arange(10) < 2, 24) & np.tile(np.arange(24) < 20, 10),
            "dendritic": np.repeat(np.arange(10) == 9, 24) & np.tile(np.arange(24) < 20, 10),
        }
    )
    return p, c


def test_assignment_and_support(plan):
    p, c = fixture_section()
    threshold = {"min_profiles": 10, "min_t": 30}
    a = concentration.section_test(p, c, threshold, plan, draws=999, curve=True)
    assert a.details["eligible_cells"] == 200 and a.details["target_count"] == 40
    assert a.details["profiles_with_zero"] == 8 and a.details["observed"] == 1
    assert a.details["movable_fraction"] == 1 and a.details["null_mean"] < 0.5
    assert np.all(a.curve[:, 0] == 0) and np.all(a.curve[:, -1] == 1)
    np.testing.assert_equal(a.curve[:, 4], a.shares)
    b = concentration.section_test(p.iloc[::-1], c.iloc[::-1], threshold, plan, draws=999)
    np.testing.assert_equal(a.shares, b.shares)
    b = concentration.section_test(p, c, threshold, plan, kind="immune", draws=20)
    assert b.details["eligible_cells"] == 240 and b.details["target_count"] == 200
    b = concentration.section_test(p, c, threshold, plan, kind="dendritic", draws=20)
    assert b.details["reason"] == "sparse_profiles_or_targets"
    b = concentration.section_test(p, c, None, plan, draws=20)
    assert b.details["reason"] == "calibration_failed"
    b = concentration.section_test(p, c, threshold, plan, radius=20, draws=20)
    assert b.details["observed"] is None and b.details["reason"] == "no_target_cells"
    b = concentration.section_test(p.assign(area_um2=0), c, threshold, plan, draws=20)
    assert b.details["reason"] == "no_profiles" and b.details["section"] == "s"
    p.loc[0, "background_t_mm2"] = np.nan
    b = concentration.section_test(p, c, threshold, plan, matched=True, draws=20)
    assert b.details["profiles"] == 9 and not b.details["included"]


def test_strata_distinguish_boundaries_and_report_stationary_donors(plan):
    p, c = fixture_section()
    c.loc[0, "inflammation"] = np.nan
    c.loc[1, "appendage_um"] = 50
    c.loc[2, "depth_um"] = 150
    c.loc[3, "x_um"] = 500
    c.loc[4, "support_component"] = 2
    key = concentration.strata(c.iloc[:6], plan["direction1"]["strata"])
    assert len(np.unique(key, axis=0)) == 6
    c["support_component"] = c.profile_id
    stat = concentration.section_test(p, c, {"min_profiles": 10, "min_t": 30}, plan, draws=20)
    assert stat.details["reason"] == "limited_exchangeability" and stat.shares is None
    assert concentration.aggregate([stat], plan, "empty")["p"] is None
    c.loc[23, "t_cell"] = True
    with pytest.raises(ValueError, match="outside immune"):
        concentration.section_test(p, c, {}, plan, draws=20)


def test_nested_levels_do_not_inflate_donor_weight(plan):
    meta = pd.DataFrame({"donor": list("aaab"), "biopsy": list("xxyz"), "section": list("abcd")})
    estimates = stats.donor_hierarchy(meta, [0, 4, 8, 3])
    assert estimates == {"a": 5, "b": 3}
    sections = []
    for i in range(6):
        copies = 2 if i == 0 else 1
        for j in range(copies):
            info = {"donor": str(i), "section": f"{i}-{j}", "fold": str(i), "biopsy": str(i)}
            null = np.linspace(0.1, 0.4, 999)
            sections.append(concentration.Section(info, np.r_[0.5 + i * 0.08, null]))
    expected = concentration.aggregate(sections, plan, "nested")
    assert expected["n_donors"] == 6 and expected["n_sections"] == 7
    assert expected["mean_excess"] == pytest.approx(0.45)
    assert expected["p"] == 0.001 and len(expected["delete_one"]) == 6
    assert concentration.aggregate(sections[:-1], plan, "sparse")["p"] is None
    sections[0].details["fold"] = "other"
    with pytest.raises(ValueError, match="fold changed"):
        concentration.aggregate(sections, plan, "invalid")


def test_exact_sign_zeros_holm_and_predeclared_bh(plan):
    assert stats.sign_test([0, 1e-13, -1e-13])["p"] == 1
    assert stats.sign_test([])["p"] is None
    result = stats.sign_test([1] * 6 + [0])
    assert result["ties"] == 1 and result["p"] == 2 / 64
    family = stats.multiplicity(plan, None, 0.023, {"stromal": {"arcs": 0.03}})
    assert family["holm"]["week12_minus_lesion"]["adjusted"] == 0.046
    assert family["holm"]["excess_h20"] == {"p_raw": None, "adjusted": None, "tested": False}
    assert family["benjamini_hochberg"]["stromal"]["arcs"]["adjusted"] == 0.06
    corr = stats.adjust({"x": 0.02, "y": 0.01, "z": 0.05}, "holm")
    assert [corr[k]["adjusted"] for k in ("x", "y", "z")] == [0.04, 0.03, 0.05]
    with pytest.raises(ValueError, match="Unplanned"):
        stats.multiplicity(plan, 0.2, 0.3, {"stromal": {"other": 0.01}})
    with pytest.raises(ValueError, match="Invalid p-value"):
        stats.adjust({"unknown": np.nan}, "holm")


def test_resampling_keeps_pairs_and_missing_slots(plan):
    left = {str(i): float(i) for i in range(7)}
    right = {str(i): float(i) + 4 for i in range(1, 8)}
    result = stats.paired_delta(left, right, plan, "pairs")
    assert result["estimate"] == 4 and result["interval"] == [4, 4]
    assert result["missing_before"] == ["7"] and result["missing_after"] == ["0"]
    assert result["n"] == 6 and len(result["delete_one"]) == 6
    assert stats.clean(result) == result
    with pytest.raises(ValueError, match="explicitly"):
        stats.clean({"invalid": np.array([np.inf])})
