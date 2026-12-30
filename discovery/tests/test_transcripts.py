"""Independent checks of native-coordinate RNA contrasts and public totals."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely

from arborst.common import verify
from biology import geometry
from discovery import transcripts as tx
from refinement import records


def test_q20_noninputs_and_unassigned():
    batch = pa.record_batch(
        {
            "is_gene": [True, True, True, True, True, False, None, True],
            "qv": [20, 19, 20, 35, 22, 50, 20, 22],
            "feature_name": ["CD3E", "CCL19", "PECAM1", "PDGFRA", "OTHER", "CD68", "CD3G", "CD163"],
            "cell_id": ["UNASSIGNED", "a", "UNASSIGNED", "a", "UNASSIGNED", "a", "a", "a"],
            "x_location": np.arange(8) + 0.37,
            "y_location": np.arange(8) - 0.03,
        }
    )
    xy, codes, missing, rows, q20, all_unassigned = tx.molecular_batch(batch, 34)
    assert (q20, all_unassigned) == (5, 3)
    assert rows.tolist() == [34, 37, 38, 41]
    assert missing.tolist() == [True, False, True, False]
    assert codes.tolist() == [tx.CODE["CD3E"], tx.CODE["PDGFRA"], 0, tx.CODE["CD163"]]
    np.testing.assert_allclose(xy[:, 0], [0.37, 3.37, 4.37, 7.37])


def test_projection_native_precision_and_thresholds():
    polys = pd.DataFrame({"profile_id": ["p"], "geometry": [shapely.box(235.1, 11, 240.2, 15)]})
    mask = np.ones((20, 120), bool)
    mask[2, 19] = False
    part = geometry.Partition(polys, mask, origin_um=(230, 10), section="synthetic")
    x = np.array([229.99, 238, 240.2, 249.3, 249.99, 250, 260.19, 260.21, 280.2, 280.21, 320.19, 320.21])
    xy = np.column_stack([x, np.full(len(x), 12.2)])
    xy[4, 1] = 13.2
    epi = np.zeros(mask.shape)
    epi[:, 20:] = 50
    frame = tx.project(part, epi, xy, np.ones(len(x)), np.zeros(len(x), bool), np.arange(len(x)))
    assert frame.row.tolist() == list(range(4, 12))
    assert frame.square_x.tolist() == [0] + [1] * 7
    assert frame.depth.tolist() == [0] + [1] * 7
    np.testing.assert_allclose(frame.distance, x[4:] - 240.2)
    near, far = tx.arms(frame.distance)
    assert frame.row[near].tolist() == [4, 5, 6]
    assert frame.row[far].tolist() == [9, 10]
    near, far = tx.arms([0, 5, 20, 20.1, 40, 40.01, 80, 80.01], 5)
    assert np.flatnonzero(near).tolist() == [2]
    assert np.flatnonzero(far).tolist() == [5, 6]


def test_overlap_removes_disjoint_and_reweights():
    k = np.repeat([0, 1, 2], [4, 6, 3])
    near = np.array([1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], bool)
    hits = np.array([1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], bool)
    result = tx.matched(near, ~near, hits, k)
    assert (result["strata"], result["eligible"], result["used1"], result["used0"]) == (2, 13, 4, 6)
    assert result["weight"] == pytest.approx(0.75 + 1.5)
    assert result["delta"] == pytest.approx(-1 / 3)
    assert result["y1"] == 1 and result["y0"] == 3


def test_displacement_compares_same_supported_strata():
    d = np.array([10, 70, 10, 70, 10, 70], float)
    distances = np.stack([d, 80 - d, 80 - d, 80 - d, 80 - d])
    distances[2, 2] = np.nan
    distances[3, 4] = 10  # Both points now share the near band in this shift.
    base, shift = tx.spatial(np.array([0, 0, 1, 1, 2, 2]), distances, d == 10)
    assert (base["strata"], base["weight"], base["used1"], base["used0"]) == (1, 0.5, 1, 1)
    assert base["delta"] == 1 and shift["delta"] == -1
    assert (shift["used1"], shift["used0"]) == (4, 4)
    distances[1, 0] = np.nan
    assert all(x["delta"] is None for x in tx.spatial(np.repeat(range(3), 2), distances, d == 10))


def test_same_molecule_cannot_enter_sibling_section():
    covered = np.array([0], np.uint8)
    tx.combine_bits(covered, np.array([3], np.uint8), 2)
    tx.combine_bits(covered, np.array([4], np.uint8), 1)
    with pytest.raises(ValueError, match="reused"):
        tx.combine_bits(covered, np.array([8 + 2], np.uint8), 2)
    with pytest.raises(ValueError, match="count mismatch"):
        tx.combine_bits(covered, np.array([8], np.uint8), 3)


def test_common_shift_weight_is_harmonic_across_placements():
    near = np.array([10, 10, 60, 60, 10, 10, 60, 60])
    shifted = np.tile(near, (5, 1))
    shifted[2, 1] = 60
    # Only one of five placements changes counts from 2,2 to 1,3 in block zero.
    first = 5 / (4 + 1 + 1 / 3)
    expected = first / (1 + first)
    outcome = np.array([True, True, False, False, False, False, False, False])
    base, moved = tx.spatial(np.repeat([0, 1], 4), shifted, outcome)
    assert base["weight"] == pytest.approx(first + 1)
    assert moved["weight"] == base["weight"]
    assert base["delta"] == pytest.approx(expected)
    assert moved["delta"] == pytest.approx(expected * (3 + 2 / 3) / 4)


def test_donor_and_section_normalization():
    units = [
        {"section": i, "donor": d, "scan": "S1" if d == "a" else "S2"} for i, d in enumerate("aabbc")
    ]
    near = np.repeat([True, False], 10)
    rows = [tx.matched(near, ~near, y, np.zeros(20, int)) for y in (near, ~near, near, near, ~near)]
    rows[2]["weight"] = 4.9
    rows[4]["weight"] = 0
    report = tx.aggregate(units, rows)
    assert report["sections"] == 3 and report["n"] == 2
    assert report["left"] == 0.75 and report["right"] == 0.25
    assert report["mean"] == 0.5 and report["loo"] == [0, 1] and report["ci"] == [0, 1]
    assert report["scan_means"] == {"S1": 0, "S2": 1}
    assert tx.aggregate(units, rows, scale=10000)["mean"] == 5000
    assert tx.aggregate(units, rows, threshold=10)["mean"] is None
    assert "sign" not in report and "flip" not in report


def test_panel_denominators_with_native_positions():
    geometry_table = pd.DataFrame({"profile_id": ["p"], "geometry": [shapely.box(149, 100, 150, 200)]})
    part = geometry.Partition(geometry_table, np.ones((300, 360), bool), section="synthetic")
    genes = [
        "CD3E",
        "CD3G",
        "CD68",
        "CD163",
        "CCL19",
        "PDGFRA",
        "PI16",
        "COL5A1",
        "CDH11",
        "DPT",
        "COL5A2",
        "X",
    ]
    x = np.array([160, 160, 160, 201, 202, 160, 160, 201, 202, 201, 160, 160], float)
    ids = np.array([tx.CODE.get(gene, 0) for gene in genes])
    f = tx.project(
        part,
        np.zeros_like(part.labels),
        np.column_stack([x, np.full(len(x), 150)]),
        ids,
        np.arange(len(x)) % 2 == 0,
        np.arange(len(x)),
    )
    out, counts = tx.analyze(f, part)
    assert counts["near"]["total"]["all"] == 7
    assert out["CD3"]["base"]["delta"] == pytest.approx(2 / 3)
    assert out["CD3"]["omit_CD68"]["delta"] == 1
    assert out["CD3"]["omit_CD163"]["delta"] is None
    assert out["CD3"]["target_per_10k"]["left"] == pytest.approx(2 / 7)
    assert out["CCL19"]["base"]["delta"] == -0.25
    assert out["CCL19"]["reference_per_10k"]["right"] == pytest.approx(3 / 5)
    assert counts["far"]["unassigned"]["CCL19"] == 1


@pytest.mark.skipif(not tx.PUBLIC.exists(), reason="No measured RNA release available")
def test_verified_transcript_record():
    release = records.receipt(tx.PUBLIC)
    verify(release["sources"])
    assert release["sources"] == tx.sources()
    assert release["sections"] == 20 and release["regions"] == 14 and release["donors"] == 8
    assert release["raw"]["unassigned"] > release["counts"]["exterior"]["unassigned"]["all"] > 0
    assert release["max_projection_error_um"] <= 1e-8 and release["checked_projections"] == 1280
    encoded = json.dumps(release)
    for token in ('"sign"', '"flip"', '"donor"', '"section"', "cell_id", "data/raw/", "X007"):
        assert token not in encoded
    for name, (target, ref) in tx.PANELS.items():
        effects = release["results"][name]
        for arm, k in (("near", "1"), ("far", "0")):
            counts = release["counts"][arm]["total"]
            assert effects["base"]["used" + k] <= sum(counts[g] for g in target + ref)
            assert effects["target_per_10k"]["used" + k] == counts["all"]
            assert effects["target_per_10k"]["y" + k] == sum(counts[g] for g in target)
            assert effects["reference_per_10k"]["y" + k] == sum(counts[g] for g in ref)
        for r in effects.values():
            if r["n"] > 0:
                assert r["left"] - r["right"] == pytest.approx(r["mean"])
                assert 0 <= r["y1"] <= r["used1"] and 0 <= r["y0"] <= r["used0"]
        assert effects["common"]["sections"] == effects["shift80"]["sections"]
