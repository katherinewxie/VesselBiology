"""Synthetic positive controls for the paired, stromal and segment estimators."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from biology import stats
from biology import stats_count as count
from biology import stats_paired as paired


@pytest.fixture
def plan():
    result = stats.read_plan()
    result["primary"]["donor_resamples"] = 500
    result["direction1"]["permutations"] = 999
    return result


def sections():
    rows = []
    for i in range(7):
        donor = f"SYN-{i}"
        for condition in ["lesion", "week12", "nonlesion"]:
            if condition == "nonlesion" and i == 6:
                continue
            before = condition != "week12"
            n = 10 if before else (0 if i == 6 else 4)
            length = 2 if before else 1
            biopsy = f"{donor}-{condition}"
            rows.append(
                dict(
                    donor=donor,
                    biopsy=biopsy,
                    section=biopsy + "-1",
                    fold=donor,
                    therapy="dupilumab",
                    condition=condition,
                    level_order=1,
                    area_mm2=3.0,
                    length_mm=length,
                    n_t=n,
                    n_t80=n + 1,
                    n_ccl19=3,
                    band_area_mm2=1.0,
                    **dict.fromkeys(paired.FLAGS, True),
                )
            )
    return pd.DataFrame(rows)


def test_zeros_missing_nonlesion_and_factorization(plan):
    out = paired.paired_analysis(sections(), plan, synthetic=True)
    effect = out["contrasts"]["week12_minus_lesion"]
    assert effect["t_per_mm"]["n"] == 7
    assert effect["t_per_mm"]["estimate"] == -1
    assert effect["t_per_mm"]["p"] == 2 / 128
    assert effect["zero_t_count"] == ["SYN-6"]
    assert effect["log_t_per_mm"]["n"] == 6
    assert effect["log_t_per_mm"]["estimate"] == pytest.approx(np.log(4 / 5))
    assert effect["log_component_difference"]["estimate"] == pytest.approx(np.log(4 / 5) - np.log(1 / 2))
    assert effect["absolute_log_component_difference"]["estimate"] == pytest.approx(
        abs(np.log(4 / 5)) - abs(np.log(1 / 2))
    )
    assert max(row["identity_error"] for row in out["pooled"]) <= 1e-12
    residual = out["contrasts"]["week12_minus_nonlesion"]
    assert residual["missing_conditions"] == {"SYN-6": ["nonlesion"]}
    assert out["conditional_poisson"]["rate_ratio"] == pytest.approx((24 / 7) / (70 / 14))
    assert len(out["bias_sensitivity"]) == 9
    assert out["bias_sensitivity"][4]["estimate"] == -1


def test_level_order_and_label_protocol(plan):
    frame = sections()
    repeated = frame.iloc[[0]].assign(level_order=2, section="later", length_mm=10, n_t=14, n_t80=19)
    frame = pd.concat([repeated, frame], ignore_index=True)
    all_levels = paired.pooled_sections(frame, plan, synthetic=True)
    one_level = paired.pooled_sections(frame, plan, synthetic=True, one_level=True)
    assert paired.pairs(all_levels, "week12", "lesion")[0]["SYN-0"][1]["t_per_mm"] == 2
    assert paired.pairs(one_level, "week12", "lesion")[0]["SYN-0"][1]["t_per_mm"] == 5
    assert one_level["excluded_sections"] == [
        {"section": "later", "donor": "SYN-0", "reasons": ["one_level"]}
    ]
    frame.loc[0, "fold"] = "changed"
    frame.loc[5, "batch_separable"] = False
    out = paired.pooled_sections(frame, plan, synthetic=True)
    assert not any(row["donor"] == "SYN-0" for row in out["pooled"])
    assert any("batch_separable" in row["reasons"] for row in out["excluded_sections"])
    frame.loc[0, "donor"] = "BK27"
    with pytest.raises(ValueError, match="Synthetic IDs"):
        paired.pooled_sections(frame, plan, synthetic=True)
    out = paired.pooled_sections(frame, plan)
    assert out["pooled"] == [] and "other_therapy" in out["excluded_sections"][0]["reasons"]
    with pytest.raises(ValueError, match="Duplicate"):
        paired.pooled_sections(pd.concat([frame, frame.iloc[[0]]]), plan)


def test_undefined_rate_does_not_erase_absolute_zero(plan):
    frame = sections()
    frame.loc[1, ["length_mm", "n_t", "n_t80", "band_area_mm2", "n_ccl19"]] = 0
    frame.loc[2, ["area_mm2", "band_area_mm2"]] = 0
    frame = frame.drop(columns=["n_ccl19"])
    out = paired.paired_analysis(frame, plan, synthetic=True)
    effect = out["contrasts"]["week12_minus_lesion"]
    assert effect["n_complete"] == 7 and effect["t_per_mm"]["n"] == 6
    assert effect["t_density"]["n"] == 7 and effect["wall_density"]["n"] == 7
    assert effect["zero_length"] == ["SYN-0"]
    assert effect["ccl19_density"]["n"] == 0
    assert effect["ccl19_density"]["estimate"] is None
    assert out["excluded_sections"][0]["reasons"] == ["zero_area"]
    assert out["conditional_poisson"]["excluded"] == ["SYN-0"]


def test_separation_is_reported_without_pseudocount(plan):
    items = {str(i): ({"n_t": 0, "length_mm": 1}, {"n_t": 3, "length_mm": 1}) for i in range(6)}
    result = paired.conditional_poisson(items, plan)
    assert result["status"] == "separated_counts" and result["rate_ratio"] is None


def test_background_never_crosses_tissue_or_section(plan):
    p = pd.DataFrame(
        {
            "section": ["a", "a", "a", "b"],
            "profile_id": [0, 1, 2, 0],
            "depth_um": 40,
            "appendage_um": 100,
            "support_component": [1, 1, 2, 1],
        }
    )
    r = p[["section", "profile_id"]].assign(
        shell="80-150", area_um2=[1e6, 1e6, 0, 1e6], n_t=[1, 3, 0, 8], n_immune=[4, 6, 0, 12]
    )
    bg = count.background(p, r, plan)
    np.testing.assert_allclose(bg.background_t_mm2, [2, 2, np.nan, 8], equal_nan=True)
    np.testing.assert_allclose(bg.inflammation, [5, 5, np.nan, 12], equal_nan=True)


def test_nb2_gradient_matches_finite_differences():
    x = np.array([[1, 0], [1, 1], [1, -0.4], [1, 0.3]])
    y = np.array([0, 4, 1, 0], float)
    offset = np.log([0.2, 0.3, 0.9, 0.4])
    err = check_grad(
        lambda b: count._objective(b, x, y, offset)[0],
        lambda b: count._objective(b, x, y, offset)[1],
        np.array([1.3, 0.1, -1.1]),
        epsilon=1e-7,
    )
    assert err < 1e-5


def nb_fixture():
    g = stats.rng(514)
    n = 640
    group = np.repeat(np.arange(8), 80)
    fraction = g.uniform(0.1, 0.9, n)
    area = g.uniform(1000, 5000, n)
    mu = area * 0.003 * np.exp(1.6 * fraction)
    return pd.DataFrame(
        {
            "donor": group,
            "biopsy": group,
            "section": group,
            "fold": group,
            "profile_id": np.arange(n),
            "n_t": g.negative_binomial(5, 5 / (5 + mu)),
            "area_um2": area,
            "length_um": 40,
            "n_fibroblast": 100,
            "n_ccl19": np.rint(100 * fraction),
            "caliber_um": g.uniform(6, 28, n),
            "depth_um": g.uniform(0, 300, n),
            "appendage_um": g.uniform(0, 200, n),
            "background_t_mm2": g.uniform(5, 100, n),
            "subtype": np.where(g.random(n) < 0.5, "venular", "capillary"),
            "x_um": g.uniform(0, 500, n),
            "y_um": g.uniform(0, 500, n),
        }
    )


def test_nb2_estimand_recovery_and_area_units(plan):
    data = nb_fixture()
    fit = count.count_model(data, plan, caliber_qualified=True, marker_verified=True)
    assert fit["method"] == "NB2" and fit["n_donors"] == 8
    assert fit["diagnostics"]["converged"] and len(fit["diagnostics"]["spatial"]) == 8
    assert fit["log_rate_ratio"] / fit["fraction_iqr"] == pytest.approx(1.6, abs=0.35)
    assert fit["interval"][0] > 1 and len(fit["delete_one_rr"]) == 8
    assert fit["fallback"]["p"] is None
    assert count.subtype(data, plan)["n"] == 8


def test_count_missing_marker_collinearity_and_denominator(plan):
    data = nb_fixture()
    failure = count.count_model(data, plan, caliber_qualified=True, marker_verified=False)
    assert failure["method"] == "unavailable" and failure["p"] is None
    data.loc[0, ["n_fibroblast", "n_ccl19"]] = 0
    data["appendage_um"] = data.depth_um
    fit = count.count_model(data, plan, caliber_qualified=True, marker_verified=True)
    assert fit["method"] == "within_section_split" and fit["reason"] == "rank_deficient"
    assert fit["no_fibroblasts"] == 1 and fit["n_complete"] == 639
    assert fit["fallback"]["n"] == 8 and fit["rate_ratio"] is None
    no_caliber = count.count_model(data, plan, caliber_qualified=False, marker_verified=True)
    assert no_caliber["reason"] == "caliber_unqualified"
    data.loc[0, "n_ccl19"] = 1
    with pytest.raises(ValueError, match="Invalid fibroblast"):
        count.count_model(data, plan, caliber_qualified=True, marker_verified=True)


def test_circular_shifts_exclude_truncated_and_zero_area_profiles(plan):
    section = np.repeat(np.arange(8), 4)
    data = pd.DataFrame(
        {
            "section": section,
            "profile_id": "A",
            "arc": np.tile(np.arange(4), 8),
            "n_t": np.tile([4, 2, 1, 0], 8),
            "n_ccl19": np.tile([4, 2, 1, 0], 8),
            "donor": section,
            "biopsy": section,
            "truncated": section == 6,
            "closed": True,
            "length_um": 10,
            "area_um2": np.where(section == 7, 0, 100),
        }
    )
    assert count.arc_test(data, plan, segments_qualified=False)["p"] is None
    fit = count.arc_test(data, plan, segments_qualified=True)
    assert fit["n_donors"] == 6 and fit["n_excluded"] == 2 and fit["n_profiles"] == 6
    assert fit["estimate"] == pytest.approx(1.0) and fit["p"] <= 0.01
