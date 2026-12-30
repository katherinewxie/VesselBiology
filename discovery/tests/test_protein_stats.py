"""Independent concordance calculations and donor aggregation for the protein checks."""

import numpy as np
import pandas as pd
import pytest

from discovery import protein
from discovery import protein_stats as ps


def test_percentile_missing_and_average_ties():
    np.testing.assert_allclose(
        ps.percentile([1, 2, np.nan, 2, 4]), [0.125, 0.5, np.nan, 0.5, 0.875], equal_nan=True
    )
    assert np.isnan(ps.percentile([np.nan])[0])
    with pytest.raises(ValueError):
        ps.percentile([1, np.inf])


def test_auc_and_unavailable():
    assert ps.protein_auc([2, 2, 1], [True, False, False]) == 0.75
    assert ps.protein_auc([0, 1], [True, False]) == 0
    assert ps.protein_auc([1], [False]) is None
    with pytest.raises(ValueError):
        ps.protein_auc([1, np.nan], [True, False])


def test_matched_auc_by_exhaustive_pairs():
    rng = np.random.default_rng(7035)
    n = 453
    values = rng.integers(0, 4, n)
    classes = rng.integers(-1, 2, n)
    group = rng.integers(0, 65, n)
    total = used = 0.0
    for g in np.unique(group):
        a = values[(group == g) & (classes == 1)]
        b = values[(group == g) & (classes == 0)]
        if not len(a) or not len(b):
            continue
        wins = sum(float(i > j) + 0.5 * (i == j) for i in a for j in b)
        total += wins / (len(a) + len(b))
        used += len(a) * len(b) / (len(a) + len(b))
    assert ps.conditional_auc(classes == 1, classes == 0, values, group) == pytest.approx(total / used)
    assert ps.conditional_auc(classes == 1, classes == 0, values, np.arange(n)) is None
    assert ps.conditional_auc(classes == 2, classes == 3, values, group) is None


def sample():
    x = np.array([1, 5.0, 20.0, 40.0, 40.01, 80.0, 81.0] * 14)
    t = pd.DataFrame(
        {
            "x_um": np.arange(len(x)),
            "y_um": 10.0,
            "distance_um": x,
            "support_component": 1,
            "depth": 0,
            "input_blood": False,
            "n_src": 1,
            "type": 3,
            "adhesion": 1,
            "matched": True,
            "t_cell": x <= 20,
            "immune": x <= 20,
            "rna_t": x <= 20,
        }
    )
    for k in protein.CHANNELS:
        t[k] = (x <= 20).astype(float)
        t[k + "_r2"] = t[k]
        t[k + "_r6"] = t[k]
        for i in ps.SHIFT_KEYS:
            t[f"{k}_s{i}"] = (x > 20).astype(float)
    return t


def test_endpoints_match_overlap_and_shifts():
    t = sample()
    primary = ps.section(t)["cd3e"]
    assert primary["primary"]["used1"] == 42 and primary["primary"]["used0"] == 28
    assert primary["omit5"]["used1"] == 14
    assert primary["primary"]["auc"] == pytest.approx(1.0)
    assert primary["primary"]["delta"] == pytest.approx(0.5)
    assert primary["shift40"]["delta"] == pytest.approx(-0.5)
    assert primary["r2"]["delta"] == primary["r6"]["delta"]
    assert primary["type"]["delta"] is None and primary["adhesion"]["delta"] is None
    assert primary["match_dapi"]["delta"] is None
    t.loc[0, "input_blood"] = True
    with pytest.raises(ValueError):
        ps.section(t)


def test_shift_complete_and_labels():
    t = sample()
    t.loc[0, "cd3e_s3"] = np.nan
    t.loc[1, "matched"] = False
    t.loc[1, "t_cell"] = False
    t.loc[1, "immune"] = False
    qc = ps.agreement(t)
    assert qc["atlas_t"]["positive"] == 41 and qc["atlas_t"]["shift_positive"] == 40
    assert qc["rna_t"]["positive"] == 42
    assert qc["atlas_immune"]["shift_positive"] == 41
    assert qc["atlas_t"]["all"] == 1.0 and qc["atlas_t"]["shift40"] == 0.0
    repeated = ps.section(t)["cd3e"]
    assert repeated["shift_common"]["used1"] == repeated["shift40"]["used1"] == 41
    assert repeated["primary"]["used1"] == 42


def test_match_profile_multiplicity():
    t = sample().iloc[:4].copy()
    t["distance_um"] = 5.0
    t["type"] = [3, 4, 3, 0]
    t["adhesion"] = [1, 0, 1, 0]
    t["n_src"] = [1, 2, 3, 4]
    a = ps.section(t)["cd3e"]
    assert a["adhesion"]["weight"] == 0 and a["type"]["used1"] == 2
    t["n_src"] = 1
    a = ps.section(t)["cd3e"]["adhesion"]
    assert a["used1"] == a["used0"] == 2


def test_equal_donors_and_adjustment():
    repeated = []
    for i in range(9):
        t = sample()
        if i == 0:
            t["cd3e"] = 1 - t["cd3e"]
        unit = {
            "section": str(i),
            "donor": str(max(0, i - 1)),
            "scan": "S1" if i < 4 else "S2",
            "condition": "AD_Lesional" if i < 3 else "other",
        }
        repeated.append({"unit": unit, "assays": ps.section(t), "agreement": ps.agreement(t)})
    out = ps.merge(repeated)
    ref = out["markers"]["cd3e"]
    assert ref["primary"]["mean"] == pytest.approx(0.5 * 7 / 8)
    assert ref["primary"]["n"] == 8
    assert ref["primary"]["ties"] == 1 and ref["primary"]["pos"] == 7
    assert ref["auc"]["mean"] == pytest.approx(7.5 / 8)
    assert ref["sensitivity"]["AD_Lesional"]["n"] == 2
    assert ref["sensitivity"]["S2"]["n"] == 5
    assert out["markers"]["cd45"]["primary"]["holm"] == pytest.approx(2 / 128)
