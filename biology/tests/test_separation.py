"""Analytic centroid fixtures, direct graph comparisons and portable audit invariants."""

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from biology import separation as sep


def test_match_checks_both_coordinates_and_rounding_and_rejects_conflicts():
    raw = pd.DataFrame(
        [
            ("a", 1.0, 2.0, 1),
            ("a", 2.0, 2.0, 2),
            ("a", 1.0, 3.0, 3),
            ("b", 0.00049, 0.00049, 1),
            ("c", 0.00049, 0.0, 1),
        ],
        columns=sep.RAW_COLS + ["region"],
    )
    atlas = pd.DataFrame(
        [
            ("a", 1.0, 2.0003, "s"),
            ("a", 1.0, 3.0, "t"),
            ("b", -0.00049, -0.00049, "s"),
            ("c", 0.00051, 0.0, "s"),
        ],
        columns=sep.ATLAS_COLS,
    )
    found = sep.match(raw, atlas)
    # b fails the Euclidean tolerance and c fails the rounded coordinate test.
    assert set(zip(found.row, found["sample"], strict=True)) == {(0, "s"), (2, "t")}
    with pytest.raises(ValueError, match="Ambiguous"):
        sep.match(raw, pd.concat([atlas, atlas.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="Ambiguous"):
        sep.match(pd.concat([raw, raw.iloc[[0]]]), atlas)
    with pytest.raises(ValueError, match="coordinate"):
        sep.match(raw.assign(y_centroid=np.nan), atlas)


def test_collinear_support_guard_and_incidental_exclusion():
    xy = np.column_stack(([0, 20, 30, 50, 70, 80, 95, 100], np.zeros(8)))
    result = sep.inspect(xy, np.array([1, 0, 0, 0, 0, 0, -1, 2]))
    assert result["guards"]["20"] == {
        "far": 3,
        "uncertified": 3,
        "uncertified_anchors": 0,
        "uncertified_unanchored": 3,
        "opposite_within": 0,
        "held_union": 4,
        "remaining": 4,
    }
    pair = result["two_groups"]
    assert pair["linear"]["hull_gap_um"] == 100
    assert pair["linear"]["guards"]["20"] == {"inside": 3, "anchor_inside": 0}
    assert pair["blocked"]["total"]["unscored"] == 2
    assert pair["ties"] == 1
    assert result["connectivity"]["20"]["raw_in_mixed"] == 8
    assert result["guards"]["80"]["uncertified_anchors"] == 2
    assert result["guards"]["80"]["opposite_within"] == 0


def test_single_group_no_opposite_counterfactual():
    xy = np.array([[0.0, 0.0], [21.0, 0.0], [23.0, 0.0]])
    result = sep.inspect(xy, np.array([1, 0, -1]))
    assert "two_groups" not in result
    assert result["guards"]["20"]["uncertified"] is None
    assert result["guards"]["20"]["far"] == 2
    assert result["guards"]["40"]["held_union"] == 1
    assert result["connectivity"]["20"]["raw_without_anchor_component"] == 2
    assert result["connectivity"]["40"]["raw_without_anchor_component"] == 0


def test_shared_parallel_and_intersecting_hulls_and_holdout():
    xy = np.array([[x, y] for x in (0.0, 1000.0) for y in (0.0, 200.0, 400.0, 600.0)])
    group = np.repeat([1, 2], 4)
    result = sep.inspect(xy, group)["two_groups"]
    assert result["linear"]["disjoint"]
    assert result["nearest_other_um"]["min"] == pytest.approx(1000)
    assert result["margin_lower_bound_um"]["min"] == pytest.approx(500)
    assert result["blocked"]["total"]["correct"] == 8
    assert result["blocked"]["A"]["correct"] == 4
    other = sep.inspect(xy, np.array([1, 2, 2, 1, 2, 1, 1, 2]))["two_groups"]
    assert other["linear"] == {"hull_gap_um": 0.0, "disjoint": False, "guards": None}
    assert other["blocked"]["total"]["wrong"] > 0


def test_graph_matches_all_pairs_with_duplicates():
    rng = np.random.default_rng(220)
    xy = rng.uniform(0, 1000, size=(240, 2))
    xy[:3] = xy[0]
    group = rng.integers(-1, 3, len(xy))
    group[:2] = [1, 2]
    measured = sep.components(xy, group)
    for g in sep.GUARDS:
        n, ids = connected_components(cdist(xy, xy) <= g, directed=False)
        mixed = set(ids[group == 1]) & set(ids[group == 2])
        assert measured[str(g)] == {
            "components": n,
            "mixed_components": len(mixed),
            "raw_in_mixed": sum(i in mixed for i in ids),
            "raw_without_anchor_component": sum(i not in set(ids[group > 0]) for i in ids),
        }


def test_portable_spatial_receipt_no_private_linkage():
    raw = sep.SUMMARY.read_text()
    report = json.loads(raw)
    seal = report.pop("digest")
    assert hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest() == seal
    assert report["status"] == "verified" and not report["deployment_allowed"]
    assert not report["stage_ii_allowed"] and report["biological_estimates"] is None
    assert report["qualified_tissues"] == 0 and report["private_files"] == 16
    assert not re.search(r"BK[0-9]+|S-BIAD|data/raw|data/derived|\.parquet/|[a-p]{8}-1", raw)
    assert report["columns"] == {
        "atlas": ["cell_id", "x_um", "y_um", "sample"],
        "centroids": ["cell_id", "x_centroid", "y_centroid"],
    }
    assert report["all"]["groups"] == 18 and len(report["regions"]) == 15
    assert report["single"]["regions"] == 12 and report["shared"]["regions"] == 3
    assert report["all"]["anchors"] == sum(r["anchors"] for r in report["regions"])
    for r in report["regions"]:
        assert re.fullmatch("[SM][0-9]{2}", r["id"])
        assert r["raw"] == r["anchors"] + r["unanchored"]
        assert r["unanchored"] == r["incidental"] + r["unmatched"]
        assert r["anchors"] == sum(k["anchors"] for k in r["groups"].values())
        assert r["atlas"] == sum(k["atlas"] for k in r["groups"].values())
        if r["id"].startswith("M"):
            assert sum(r["two_groups"]["blocked"]["total"].values()) == r["anchors"]
        for x in r["guards"].values():
            assert x["held_union"] + x["remaining"] == r["raw"]
            assert x["far"] <= x["held_union"]
            if x["uncertified"] is not None:
                assert x["uncertified"] == x["uncertified_anchors"] + x["uncertified_unanchored"]
                assert x["uncertified"] <= x["held_union"]
                assert x["opposite_within"] <= x["uncertified_anchors"]
