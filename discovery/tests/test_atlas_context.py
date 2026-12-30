"""Coverage, direction and donor resampling checks for epithelial proximity."""

import json
import re

import numpy as np
import pytest

from arborst.common import verify
from discovery import atlas
from discovery import atlas_context as context
from refinement import records


def synthetic(epi, distance, flags):
    n = len(epi)
    return {
        "xy": np.zeros((n, 2)),
        "island": np.zeros(n, dtype=int),
        "distance": np.array(distance, dtype=float),
        "epithelial_distance": np.array(epi, dtype=float),
        "nonve": np.ones(n, dtype=bool),
        "connected": np.ones(n, dtype=bool),
        "fibroblast": np.ones(n, dtype=bool),
        "frc": np.asarray(flags, dtype=bool),
    }


@pytest.mark.parametrize("cut", [100, 150, 200])
def test_exact_boundaries_exclusions_and_zero_outcomes(cut):
    epi = [cut - 1, cut - 1, cut, cut, 20, np.inf, np.nan, cut, cut, cut, cut]
    d = synthetic(epi, [25, 85, 22, 46, 15, 10, 14, 45, 86, 0, 10], [0, 0, 1, 0] + [1] * 7)
    d["connected"][-1] = False
    observed = context.sample(d, cut)
    assert observed["adjacent"]["eligible"] == observed["remote"]["eligible"] == 2
    assert observed["adjacent"]["delta"] == 0 and observed["remote"]["delta"] == 1
    assert context.supported(observed, 1) == "neither"


def test_respects_grid_epithelial_bins_and_connected_island():
    d = synthetic([45, 70, 120, 120, 150, 150, 205, 205], [5, 70] * 4, [1, 0] * 4)
    d["xy"][3, 0] = 250
    d["island"][5] = 1
    result = context.sample(d, 150)
    assert result["adjacent"]["delta"] is None
    assert result["remote"]["matched_left"] == 1
    assert result["remote"]["matched_right"] == 1
    # Changing the near cell's epithelial bin allows a match to the 70 µm
    # far cell in the same square despite its former partner being absent.
    d["epithelial_distance"][2] = 90
    assert context.sample(d, 150)["adjacent"]["delta"] == 1.0


def row(donor, adjacent, remote, weight=5):
    def arm(v):
        return {
            "overlap": weight if v is not None else 0.0,
            "matched_strata": int(v is not None),
            "eligible": 20,
            "matched_left": 10,
            "matched_right": 10,
            "left": v,
            "right": 0.0 if v is not None else None,
            "delta": v,
        }

    return {
        "group": "new_ad",
        "donor": donor,
        "adjacent": arm(adjacent),
        "remote": arm(remote),
    }


def test_two_single_sided_samples_are_not_one_pair():
    q = context.aggregate([row("A", 0.1, None), row("A", None, 0.3)], 150, 5)
    assert q["n"] == q["samples"] == 0
    assert q["delta"] is q["adjacent"]["near"] is q["interval"] is None
    assert q["support"] == {"adjacent_only": 1, "remote_only": 1, "neither": 0, "both": 0}
    assert q["values"][0]["delta"] is None


def test_paired_resampling_and_equal_donor_weights():
    # Eligible donor means are (0.2, 0.4) and (0.6, 0.8), exactly +0.2 for both.
    data = [
        row("A", 0.1, 0.2),
        row("A", 0.3, 0.6),
        row("B", 0.6, 0.8),
        row("C", 0.9, 0, weight=1),
        row("A", None, 0.9),
    ]
    q = context.aggregate(data, 150, 5)
    assert q["n"] == 2 and q["samples"] == 3 and q["donors_in_scope"] == 3
    assert q["adjacent"]["delta"] == pytest.approx(0.4)
    assert q["remote"]["delta"] == pytest.approx(0.6)
    assert q["delta"] == pytest.approx(0.2)
    assert q["interval"] == pytest.approx([0.2, 0.2])
    assert q["adjacent"]["interval"] == pytest.approx([0.2, 0.6])
    assert q["groups"]["new_remission"]["n"] == 0
    assert context.aggregate(data, 150, 1)["n"] == 3
    single = context.aggregate(data[:2], 150, 5)
    assert single["n"] == 1 and single["delta"] is not None and single["interval"] is None


def test_retains_all_donors_and_links_only_public_receipts():
    r = records.receipt(context.OUT)
    verify(r["sources"])
    assert r["post_hoc"] and r["status"] == "verified"
    assert set(r["checks"]) == set(context.SETTINGS)
    assert not re.search(
        r"(?:BK|CE)\d+|XETG\d+|data/raw|atlas_sample|sign_p|holm_p|p_value", json.dumps(r)
    )
    assert all(k.startswith(("results/discovery/", "discovery/")) for k in r["sources"])
    prior = records.receipt(atlas.OUT)["tests"]["radial_frc_fibro"]["primary"]
    for k, q in r["checks"].items():
        assert (q["threshold_um"], q["minimum_overlap"]) == context.SETTINGS[k]
        assert q["donors_in_scope"] == len(q["values"]) == 9
        assert q["samples_in_scope"] == sum(q["support"].values()) == 22
        assert q["samples"] == q["support"]["both"] == sum(v["samples"] for v in q["values"])
        assert sum(v["n"] for v in q["groups"].values()) == q["n"]
        assert q["n"] == q["positive"] + q["negative"] + q["ties"]
        assert sum(q[a]["eligible_in_scope"] for a in context.ARMS) == prior["eligible_in_scope"]
        if q["n"]:
            assert q["delta"] == pytest.approx(q["remote"]["delta"] - q["adjacent"]["delta"])
        for v in q["values"]:
            assert (v["delta"] is None) == (v["samples"] == 0)
