"""Known-answer conditional rank and rejection diagnostics."""

import json

import numpy as np
import pytest

from biology import sim, sim_checks


def test_all_rotations_replay_exact_tie_rule():
    scores = np.array([10, 7, 7, 7, 4, 1, 1, 0, 0, 0])
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 0.95]:
        explicit = np.mean([np.mean(scores >= v) <= alpha for v in scores])
        assert sim_checks.attainable(scores, alpha) == explicit
    assert sim_checks.attainable(scores, 0.3) == 0.1
    assert sim_checks.attainable(np.ones(100), 0.05) == 0
    assert sim_checks.attainable(np.arange(100), 0.05) == 0.05


def test_poisson_binomial_probability_and_exact_sign_cutoff():
    # Two independent but unequal success probabilities give P(0)=0.375 and P(2)=0.125.
    result = sim_checks.rejection_reference([0.25, 0.5], 1)
    assert result["expected"] == 0.75
    assert result["probability_at_or_below_observed"] == 0.875
    assert result["probability_at_or_above_observed"] == 0.625
    assert result["central_95_rejections"] == [0, 2]
    assert sim_checks.sign_size(9, 0.05) == 20 / 512
    assert sim_checks.sign_size(9, 0.025) == 2 / 512


def test_post_validation_summary_matches_banks_and_leaves_plan_unchanged():
    data = json.loads((sim.OUT / "diagnostics.json").read_text())
    assert data["sources"] == sim.sources(sim_checks.FILES)
    assert data["synthetic_only"] and not data["patient_inference"] and not data["changes_thresholds"]
    reference = data["reference"]
    assert reference["matched_null_p_values"] == 1000
    assert reference["ranks_per_cohort"] == 1000
    assert reference["h20"]["expected"] == pytest.approx(sum(reference["attainable_h20_per_cohort"]))
    assert max(reference["attainable_h20_per_cohort"]) <= reference["untied_size"]
    assert all(row["ranked_profiles"] == (row["profiles"] + 4) // 5 for row in data["off_grid"]["rows"])
    assert all(row["t_cells"] == 30 for row in data["off_grid"]["rows"])
    assert len(data["off_grid"]["rows"]) == 22
