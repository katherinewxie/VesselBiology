"""Paired tissue contexts and absolute versus relative enrichment."""

import numpy as np
import pandas as pd
import pytest

from discovery import context, context_scale


def test_each_distance_boundary_and_missing_mask():
    d = np.array([0.0, 20.0, 40.0, 80.0, 81.0, np.nan, 6.0, 10.0])
    epi = np.array([21.0, 20.0, 149.9, 150.0, 0.0, np.nan, np.inf, 181.0])
    m = context.selection(d, epi, 150)
    assert np.flatnonzero(m["adjacent"]).tolist() == [0, 2]
    assert np.flatnonzero(m["remote"]).tolist() == [3, 7]
    assert np.flatnonzero(m["near"]).tolist() == [1, 6, 7]
    assert np.flatnonzero(m["far"]).tolist() == [3]
    assert not (m["near"] & m["far"]).any()


def test_missing_opposite_arm_in_same_region():
    t = pd.DataFrame(
        {
            "distance_um": [10.0, 55.0, 15.0, 50.0, 5.0, 52.0],
            "epi_um": [100.0, 100.0, 170.0, 170.0, 170.0, 170.0],
            "x_um": [0, 2, 6, 8, 260, 600],
            "y_um": 0,
            "support_component": 1,
            "depth": [1, 1, 2, 2, 2, 2],
            "fibroblast": True,
            "rna_fibroblast": True,
            "frc": [True, False, False, True, True, False],
            "ccl": [False, True, True, True, False, True],
            "nonccl": [0, 0, 1, 2, 3, 3],
        }
    )
    a = context.contrast(t, "base")
    assert a["frc"]["remote"]["eligible"] == 4
    assert a["frc"]["remote"]["used1"] == 1
    assert a["frc"]["remote"]["delta"] == -1
    assert a["frc"]["adjacent"]["delta"] == 1
    assert a["ccl"]["remote"]["delta"] == 0
    assert context.contrast(t, "capture")["frc"]["remote"]["delta"] is None


def arm(near, far=0, weight=5):
    return {
        "left": near,
        "right": far,
        "delta": near - far,
        "weight": weight,
        "used0": 10,
        "used1": 10,
        "strata": 1,
    }


def data():
    return [
        {"section": 0, "donor": "D1", "adjacent": arm(0.25), "remote": arm(0.5)},
        {"section": 1, "donor": "D1", "adjacent": arm(0.1), "remote": arm(0.85)},
        {"section": 2, "donor": "D2", "adjacent": arm(0.3, 0.1), "remote": arm(0.3, 0.3)},
        {"section": 3, "donor": "D2", "adjacent": arm(0), "remote": arm(1, weight=4)},
        {"section": 4, "donor": "D3", "adjacent": arm(0, weight=2), "remote": arm(1)},
        {"section": 5, "donor": "D3", "adjacent": arm(0), "remote": arm(1, weight=3)},
    ]


def test_only_paired_sections_then_equal_donors():
    result, groups = context.paired(data(), 5)
    assert len(groups) == result["n"] == 2
    assert result["sections"] == 3
    assert result["positive"] == result["negative"] == 1
    assert result["delta"] == pytest.approx((0.5 - 0.2) / 2)
    assert result["adjacent"]["used1"] == 30
    assert context.paired(data(), 1)[0]["sections"] == 6


def test_duplicate_section_is_rejected():
    with pytest.raises(ValueError, match="Duplicate section"):
        context.paired(data() + data()[:1], 5)


def test_density_keeps_zero_cells_and_corrects_for_area():
    rows = data()
    for row, n, a in zip(
        rows, [0, 50, 5, 1000, 1000, 1000], [1000, 500000, 500000, 100, 100, 100], strict=True
    ):
        row["counts"] = {
            s: {b: {"area": a, "frc": n, "other": 0} for b in context.BANDS} for s in context.SIDES
        }
    _, groups = context.paired(rows, 5)
    g = context.density_summary(groups, "frc")["remote"]["near"]
    assert g["frc"]["count"] == 55
    assert g["frc"]["mean"] == 30
    assert g["other"]["mean"] == 0
    assert g["area_um2"] == 1001000


def test_fold_and_additive_gradients_can_disagree():
    a = context_scale.scales(np.array([0.2, 0.1, 0.4, 0.2]))
    assert a["points"] == pytest.approx(0.1)
    assert a["ratio"] == pytest.approx(1)
    assert np.isnan(context_scale.scales([0.1, 0, 0.4, 0.2])["ratio"])
    assert np.isnan(context_scale.scales([0.1, 0.03, 0.4, 0])["ratio"])
    assert context_scale.scales([0.1, 0.03, 0, 0.2])["ratio"] == 0


def test_ratio_is_calculated_from_paired_marginal_means():
    rows = data()
    rows[0]["adjacent"] = arm(0.25, 0.1)
    rows[1]["remote"] = arm(0.6, 0.1)
    rec, _ = context.paired(rows, 5)
    out = context_scale.scale_check(rec, 583492, 20000)
    ratios = [
        (v["remote"]["near"] / v["remote"]["far"]) / (v["adjacent"]["near"] / v["adjacent"]["far"])
        for v in rec["values"]
    ]
    expected = (rec["remote"]["near"] / rec["remote"]["far"]) / (
        rec["adjacent"]["near"] / rec["adjacent"]["far"]
    )
    assert out["ratio"]["estimate"] == pytest.approx(expected)
    assert out["ratio"]["estimate"] != pytest.approx(np.mean(ratios))
    assert out["ratio"]["undefined_draws"] == 0
