"""Validate the frozen calibration and independent simulation bookkeeping."""

import copy
import json

import numpy as np
import pytest

from biology import sim, stats


def test_cutoffs_require_entire_passing_rectangle_with_deterministic_tie():
    cfg = {"profile_grid": [5, 10, 15], "t_grid": [10, 20, 30]}
    grid = [
        {"profiles": m, "t_cells": n, "passes": (m, n) != (5, 10)}
        for m in cfg["profile_grid"]
        for n in cfg["t_grid"]
    ]
    assert sim.select_cutoffs(grid, cfg) == {"min_profiles": 10, "min_t": 10}
    grid[-1]["passes"] = False
    assert sim.select_cutoffs(grid, cfg) is None
    assert not any(c["all_larger_pass"] for c in grid)
    with pytest.raises(ValueError, match="Incomplete"):
        sim.select_cutoffs(grid[:-1], cfg)


def test_calibration_is_independent_of_planted_effects():
    plan = stats.read_plan()
    plan["direction1"]["cutoffs"].update(
        scenarios_per_cell=3, draws_per_scenario=50, profile_grid=[10, 15], t_grid=[30, 60]
    )
    altered = copy.deepcopy(plan)
    altered["simulation"].update(focal_odds_weight=500, treatment_shift_sd=-20)
    assert stats.clean(sim.calibrate(plan)) == stats.clean(sim.calibrate(altered))


def test_injected_labels_do_not_change_fixed_stratum_totals():
    gen = stats.rng(53)
    cap = [np.array([12, 4, 0, 0]), np.array([0, 0, 12, 4])]
    for _ in range(20):
        y = sim.weighted_counts(cap, 11, np.array([3, 1, 1, 1]), gen)
        assert y[:2].sum() == 5 and y[2:].sum() == 6
        assert np.all(y <= np.sum(cap, axis=0))


def test_repeated_independent_streams_and_nominal_sign_size():
    plan = stats.read_plan()
    plan["simulation"].update(cohorts=6, permutations_per_cohort=49)
    thresholds = {"min_profiles": 10, "min_t": 30}
    out = sim.repeated(plan, thresholds)
    assert out["nominal_paired_size"] == pytest.approx(20 / 512)
    plan["simulation"].update(focal_odds_weight=45, treatment_shift_sd=2)
    changed = sim.repeated(plan, thresholds)
    assert stats.clean(out["null"]) == stats.clean(changed["null"])
    assert stats.clean(out["planted"]) != stats.clean(changed["planted"])


def test_archived_calibration_pins_and_denominators():
    data = json.loads((sim.OUT / "calibration.json").read_text())
    assert data["sources"] == sim.sources(sim.BASE_FILES)
    assert data["synthetic_only"] and not data["patient_inference"]
    assert data["total_draws"] == 32 * 2048 * 5 * 6
    assert data["cutoffs"] == {"min_profiles": 10, "min_t": 30}
    assert stats.clean(sim.calibrate(stats.read_plan()))["grid"] == data["grid"]


def test_archived_validation_rejection_rates_and_raw_probabilities():
    data = json.loads((sim.OUT / "validation.json").read_text())
    assert data["sources"] == sim.sources([*sim.BASE_FILES, *sim.VALIDATION_FILES])
    assert data["arc_sources"] == sim.sources(["biology/geometry_arcs.py"])
    assert data["synthetic_only"] and not data["patient_inference"]
    r = data["repeated"]
    for scenario in ["null", "planted"]:
        tests = r[scenario]
        p, q = np.array(tests["p"]["h20"]), np.array(tests["p"]["paired"])
        h_adj = np.minimum(1, np.maximum(2 * np.minimum(p, q), p))
        t_adj = np.minimum(1, np.maximum(2 * np.minimum(p, q), q))
        assert len(p) == len(q) == r["cohorts"]
        np.testing.assert_allclose(tests["adjusted"]["h20"], h_adj)
        np.testing.assert_allclose(tests["adjusted"]["paired"], t_adj)
        assert tests["any_holm_rejection"] == sim.rejection(np.minimum(h_adj, t_adj), r["alpha"])
        for k in ["h20", "paired"]:
            for name, source in [("p", "raw_rejection"), ("adjusted", "holm_rejection")]:
                assert tests[source][k] == sim.rejection(tests[name][k], r["alpha"])


def test_archived_end_to_end_exclusions_and_log_identity():
    data = json.loads((sim.OUT / "validation.json").read_text())
    lesion = data["direction1"]["lesion"]
    assert lesion["n_donors"] == 9 and lesion["n_sections"] == 12 and lesion["draws"] == 9999
    curve = lesion["curve"]
    assert curve["observed"][4] == pytest.approx(lesion["observed"])
    assert curve["null_mean"][4] == pytest.approx(lesion["null_mean"])
    assert np.all(np.diff(curve["observed"]) >= 0)
    assert np.all(np.diff(curve["pointwise_95"], axis=0) >= 0)
    paired = data["direction2"]["contrasts"]["week12_minus_lesion"]
    assert paired["t_per_mm"]["n"] == 9 and paired["log_t_per_mm"]["n"] == 8
    assert paired["zero_t_count"] == data["demonstration"]["zero_week12"]
    for d, change in paired["log_t_density"]["differences"].items():
        assert change == pytest.approx(
            paired["log_t_per_mm"]["differences"][d] + paired["log_wall_density"]["differences"][d]
        )
    assert data["direction1"]["ccl19"]["method"] == "NB2"
    assert [v["scenario"] for v in data["sensitivity"]] == [
        "base",
        *stats.read_plan()["direction2"]["scenarios"],
    ]
