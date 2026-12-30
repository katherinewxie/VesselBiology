"""Design and arithmetic checks for direct comparisons within fibroblasts."""

import numpy as np
import pandas as pd
import pytest

from ..response.base import GATES
from . import context_cells, stroma, stroma_local


def test_exclusive_detection_omits_cells_with_both_or_neither():
    data = pd.DataFrame({"Rhoq": [0, 1, 2, 0], "Rhoj": [0, 0, 1, 2], "Cdc42": [0, 1, 2, 0]})
    left, right = stroma.arm(data, ("Rhoq", "Rhoj"))
    np.testing.assert_array_equal(left, [False, True, False, False])
    np.testing.assert_array_equal(right, [False, False, False, True])
    a, b = stroma.arm(data, ("Rhoq",))
    np.testing.assert_array_equal(a, [False, True, True, False])
    np.testing.assert_array_equal(~a, b)


def test_stromal_weights_and_strata_with_one_arm():
    # Stratum 1 has five cases and five references. Stratum 2 has 3 and 9.
    # The last four cases have no comparable references.
    n = 26
    background = np.repeat([200, 500, 1000], [10, 12, 4])
    left = np.arange(n)
    left = (left < 5) | ((left >= 10) & (left < 13)) | (left >= 22)
    y = np.zeros((n, 4))
    y[:5, :2] = [2.0, 1.0]
    y[10:13, :2] = [0.0, 2.0]
    y[22:, :] = 1000.0
    actual = stroma.contrast(background, y, left, ~left)
    assert actual["supported"] and actual["strata"] == 2
    assert actual["matched_left"] == 8 and actual["matched_right"] == 14
    assert actual["mass"] == pytest.approx(4.75)
    assert actual["delta"] == pytest.approx((2.5 * 1.0 - 2.25 * 2.0) / 4.75)
    empty = stroma.contrast(background, y, left, ~left, [left])
    assert empty["strata"] == 0 and not empty["supported"] and "delta" not in empty
    with pytest.raises(ValueError, match="Comparison inputs"):
        stroma.contrast(background, y, left, left)


def test_stromal_sign_test_has_one_vote_per_library():
    rows = pd.DataFrame(
        {
            "source": ["GSE208205"] * 6,
            "unit": list("abcdef"),
            "variant": "main",
            "design": "depth",
            "comparison": stroma.PRIMARY,
            "delta": [0.2] * 6,
        }
    )
    x = pd.concat([rows, rows.assign(source="atlas", delta=-50)], ignore_index=True)
    test = stroma.primary(x).iloc[0]
    assert test.p == pytest.approx(2 / 64) and test.success
    rows.loc[:1, "delta"] = -0.05
    test = stroma.primary(rows).iloc[0]
    assert test.p == pytest.approx(44 / 64) and not test.success
    rows.loc[0, "delta"] = np.nan
    rows.loc[1, "delta"] = 0
    test = stroma.primary(rows).iloc[0]
    assert test.eligible == 5 and test.zero == 1 and test.p == pytest.approx(2 / 16) and not test.success
    with pytest.raises(ValueError, match="series"):
        stroma.primary(rows.assign(unit="a"))


def test_fibroblast_score_disjoint_from_measurement_rules():
    both = set(stroma.FULL[0] + stroma.FULL[1])
    markers = set().union(*(set(context_cells.SETS[t]) for t in context_cells.OTHER))
    gates = {k for spec in GATES.values() for k in spec["genes"].split()}
    assert not (both & markers or both & set(stroma.TARGETS))
    assert not gates.intersection(stroma.MAPGENES) and "Rhoq" not in stroma.MAPGENES
    assert "Ccl8" not in stroma_local.READOUTS["Ccl2+Ccl7"]
    d = pd.DataFrame({"marker_" + g: [0, 0] for g in both})
    d["other"] = [10000, 20000]
    d["marker_Il6"] = [1, 2]
    d["marker_Mfap5"] = [2, 4]
    v = stroma.scores(d, stroma.FULL)
    np.testing.assert_allclose(v[0, :2], np.log([2, 3]))
    np.testing.assert_allclose(v[0], v[1])
    np.testing.assert_allclose(stroma.scores(d, stroma.SHARED)[:, 0], [0, 0])
