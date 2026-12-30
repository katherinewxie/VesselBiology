"""Audit the private replay and public release structure for immune proteins."""

import numpy as np
import pandas as pd
import pytest

from arborst.common import verify
from discovery import protein, protein_review, protein_stats
from refinement import records


def test_table_validation_and_independent_replay():
    rng = np.random.default_rng(9234)
    images = {name: rng.integers(0, 65536, (38, 64), dtype=np.uint16) for name in protein.CHANNELS}
    valid = rng.random((38, 64)) > 0.12
    xy = rng.uniform([0, 0], [64, 38], (86, 2))
    table = protein.measurements(xy, (0, 0), valid, images)
    protein_review.check_table(table, len(xy))
    assert protein_review.sample_disks(xy, table, valid, images, 1) == len(xy)
    with pytest.raises(ValueError):
        protein_review.check_table(table.iloc[::-1], len(xy))
    with pytest.raises(ValueError):
        protein_review.check_table(table.drop(columns="support_r6"), len(xy))
    with pytest.raises(ValueError):
        protein_review.check_table(table.assign(cd45_r2=1000.0), len(xy))
    with pytest.raises(ValueError):
        protein_review.sample_disks(xy, table.assign(cd3e=0), valid, images, 1)


def test_secondary_matching_without_codes():
    rng = np.random.default_rng(144)
    epi = np.repeat([5, 50, 151, 310, 600, np.inf], 400)
    d = np.tile([10, 20, 40, 50, 80], 480)
    values = rng.integers(0, 4, len(epi)).astype(float)
    values[::7] = np.nan
    sample = pd.DataFrame(
        {
            "x_um": rng.uniform(0, 400, len(epi)),
            "y_um": 100,
            "support_component": 1,
            "epi_um": epi,
            "depth": np.digitize(epi, [50, 150, 300, 600]),
            "distance_um": d,
            "cd3e": values,
            "cd45": -values,
        }
    )
    key = protein_stats.radial_groups(sample)
    results = {
        marker: {
            "primary": protein_stats.radial(sample, protein_stats.percentile(sample[marker]), key)[0]
        }
        for marker in protein_stats.STUDY
    }
    protein_review.check_matching(sample, results)
    results["cd45"]["primary"]["left"] += 0.001
    with pytest.raises(ValueError, match="Overlap estimate"):
        protein_review.check_matching(sample, results)


def test_verified_protein_summary():
    if not protein_review.PUBLIC.exists():
        pytest.skip("Optional independent protein measurement has not been released")
    rec = records.receipt(protein_review.PUBLIC)
    assert rec["schema"] == "arborst.discovery.protein.v1"
    assert rec["status"] == "verified"
    verify(rec["sources"])
    assert (rec["sections"], rec["donors"]) == (20, 8)
    assert rec["qc"]["total"] == 344696 and rec["qc"]["cd31_replay"] == 20
    assert rec["qc"]["audit"] == 20 * protein_review.AUDIT_SAMPLE
    assert rec["acquisition"]["strips"] == 182 and rec["acquisition"]["bytes"] == 1028289241
    assert set(rec["markers"]) == set(protein_stats.STUDY)
    for result in rec["markers"].values():
        primary = result["primary"]
        assert primary["n"] == len(primary["donors"])
        assert primary["mean"] == pytest.approx(np.mean([r["delta"] for r in primary["donors"]]))
        assert primary["n"] == result["auc"]["n"]
        assert 0 <= primary["sign"] <= primary["holm"] <= 1
        assert 0 <= result["auc"]["mean"] <= 1
        ref = result["sensitivity"]["shift_common"]
        other = result["sensitivity"]["shift40"]
        for key in ["n", "used1", "used0", "strata", "sections"]:
            assert ref[key] == other[key]
    for check in rec["agreement"].values():
        assert check["all"]["n"] <= rec["donors"]
        assert check["shift_common"]["n"] == check["shift40"]["n"]
        assert 0 <= check["all"]["mean"] <= 1
    serialized = protein_review.PUBLIC.read_text()
    for key in ("cell_id", "x_um", "y_um", "runs/cache", "data/derived", "R680", "R677", "BK2", "X007"):
        assert key not in serialized
