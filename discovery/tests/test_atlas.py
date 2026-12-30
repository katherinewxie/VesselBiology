"""Exposure and denominator checks for the extra atlas analysis."""

import json
import re

import numpy as np
import pytest

from arborst.common import digest, verify
from discovery import atlas, atlas_verify
from refinement import records


def synthetic():
    # Four near observations and four far observations. The two VE3 cells
    # are T cells, the two VE4 cells are non-T immune and non-F3 fibroblast.
    # Construct two more near observations to ensure supported F3 and
    # subtype comparisons within a genuine common stratum.
    r = np.array([5, 8, 9, 11, 60, 52, 64, 72, 5, 12], dtype=float)
    n = len(r)
    z = np.ones(n, dtype=bool)
    label = np.array(["T", "T", "B", "F", "F3", "B", "B", "F", "F3", "F"])
    immune = np.isin(label, ["T", "B"])
    return {
        "xy": np.ones((n, 2)),
        "island": np.zeros(n, dtype=int),
        "distance": r,
        "connected": z,
        "second": r + 10,
        "connected_second": z,
        "same_type": z,
        "nonve": z,
        "epithelial_distance": np.full(n, 30, dtype=float),
        "subtype": np.array([3, 3, 4, 4, 0, 0, 0, 0, 3, 4]),
        "immune": immune,
        "t_cell": label == "T",
        "fibroblast": ~immune,
        "frc": label == "F3",
    }


def test_eight_compositions_and_count_support():
    d = synthetic()
    q = atlas.sample_counts(d, "base")
    assert set(q) == set(atlas.TESTS) and len(q) == 8
    assert q["radial_t_immune"]["delta"] == pytest.approx(2 / 3)
    assert q["radial_t_pool"]["delta"] == pytest.approx(2 / 6)
    assert q["radial_frc_fibro"]["delta"] == pytest.approx(1 / 3 - 1 / 2)
    assert q["radial_immune_pool"]["delta"] == 0
    assert q["subtype_t_immune"]["delta"] == 1
    assert q["subtype_immune_pool"]["delta"] == pytest.approx(1 / 3)
    assert q["subtype_t_pool"]["delta"] == pytest.approx(2 / 3)
    assert q["subtype_frc_fibro"]["delta"] == 1
    assert q["subtype_t_pool"]["matched_left"] == 3
    assert q["subtype_t_pool"]["matched_right"] == 3
    assert q["radial_t_pool"]["eligible"] == 10


def test_boundaries_and_same_type_requirement():
    d = synthetic()
    d["distance"] = np.array([0, 25, 25.01, 45, 45.01, 85, 85.01, 12, 20, 15])
    d["epithelial_distance"][-1] = 20
    d["connected"] = np.arange(10) != 7
    radial, subtype = atlas.contrasts(d, "base")
    assert np.flatnonzero(radial[1]).tolist() == [1, 8]
    assert np.flatnonzero(radial[2]).tolist() == [4, 5]
    assert np.flatnonzero(subtype[1]).tolist() == [1, 8]
    assert np.flatnonzero(subtype[2]).tolist() == [2, 3]
    d["same_type"] = np.arange(10) != 2
    d["second"] = d["distance"] + 1
    d["connected_second"] = np.arange(10) != 8
    (strict,) = atlas.contrasts(d, "concordant_subtype")
    assert np.flatnonzero(strict[1]).tolist() == [1]
    assert not strict[2].any()


@pytest.mark.parametrize("variable", ["island", "xy", "epithelial_distance", "distance"])
def test_mismatched_subtype_strata_do_not_contribute(variable):
    d = synthetic()
    capillary = d["subtype"] == 4
    d[variable][capillary] += {
        "island": 1,
        "xy": 250,
        "epithelial_distance": 30,
        "distance": 15,
    }[variable]
    assert atlas.sample_counts(d, "base")["subtype_t_pool"]["delta"] is None


def test_excludes_seen_donors_and_anonymizes_results():
    sample = synthetic()
    many = {key: np.repeat(value, 30, axis=0) for key, value in sample.items()}
    observed = {
        "s1": {"donor": "PRIVATE_1", "group": "new_ad", "run": "RUN_1", "shared": False},
        "s2": {"donor": "PRIVATE_1", "group": "new_ad", "run": "RUN_1", "shared": True},
        "s3": {"donor": "PRIVATE_2", "group": "seen_ad", "run": "RUN_2", "shared": True},
    }
    results = atlas.summarize(observed, {s: many for s in observed})
    assert len(results) == 8
    for row in results.values():
        assert row["primary"]["n"] == 1 and row["primary"]["samples"] == 2
        assert row["strata"]["seen_ad"]["n"] == 1
        assert row["sensitivity"]["single"]["samples"] == 1
    assert "PRIVATE_" not in json.dumps(results)
    assert "RUN_" not in json.dumps(results)


def test_sealed_aggregates_and_alternate_replay():
    report = records.receipt(atlas.OUT)
    check = records.receipt(atlas_verify.OUT)
    verify(check["sources"])
    verify(report["sources"])
    assert report["plan_sha256"] == digest(atlas.PLAN) == digest(report["plan"])
    assert report["status"] == check["status"] == "verified"
    assert not report["independent_clinical_evidence"]
    assert not report["deployment_allowed"]
    assert set(report["tests"]) == set(atlas.TESTS)
    assert check["aggregate_and_uncertainty_checks"] == 8
    assert check["fixed_effect_checks"] == 8 * check["samples"]
    assert check["max_distance_difference_um"] < 1e-9
    assert check["max_proportion_difference"] < 1e-12
    assert not re.search(r"(?:BK|CE)\d+|XETG\d+|data/raw|atlas_sample|barcode", json.dumps(report))
    new = report["labels"]["new"]
    seen = report["labels"]["seen_ad"]
    assert new["donors"] == 9 and seen["donors"] == 3
    assert new["cells"] + seen["cells"] == report["linkage"]["matched"]
    assert new["samples"] + seen["samples"] == check["samples"]
    assert all(n == new["samples"] for n in new["samples_present"].values())
    for name, result in report["tests"].items():
        q = result["primary"]
        assert q["n"] == len(q["values"]) == len({r["donor"] for r in q["values"]})
        assert all(r["group"] != "seen_ad" for r in q["values"])
        assert q["delta"] == pytest.approx(q["left"] - q["right"])
        assert q["matched_left"] + q["matched_right"] <= q["eligible"] <= q["eligible_in_scope"]
        assert q["positive"] + q["negative"] + q["ties"] == q["n"]
        assert 0 <= q["sign_p"] <= q["holm_p"] <= 1
        assert len(result["sensitivity"]) == (8 if name.startswith("subtype") else 7)
