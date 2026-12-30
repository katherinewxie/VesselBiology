"""Unit tests for codeword combinations, exposure-weighted strata and z ranks."""

import numpy as np
import pandas as pd
import pytest

from . import CONTROLS
from .verify import background, common_rates, quintiles


def test_control_pairs_include_zero_counts():
    records = [(k, symbol, n) for k in CONTROLS for symbol, n in [("a", 0), ("a", 2), ("b", 7)]]
    d = pd.DataFrame(records, columns=["category", "symbol", "Q20"])
    result = background(d, 2)
    for panel in result.values():
        assert panel["codes"] == 3 and panel["zero_codes"] == 1 and panel["targets"] == 2
        assert panel["pair"]["median"] == 7 and panel["pair"]["max"] == 9
        assert panel["pair"]["mean"] == 6 and panel["pair_mm2"]["max"] == 4.5


def test_midrank_groups_respect_fields():
    hist = np.zeros((3, 10, 2), dtype=int)
    hist[0, :5, 0] = 10
    hist[1, 5:, 0] = 5
    hist[1, 5:, 1] = np.arange(5)
    pooled = quintiles(hist)
    assert pooled[:, 0].tolist() == [15] * 5
    assert pooled[:, 1].tolist() == [0, 1, 2, 3, 4]


def test_native_depth_requires_shared_support():
    frames = [
        {
            "depth": pd.DataFrame(
                {"genic": [100, 200, 1], "gene": [5, 10, 0], "substantial": [True, True, False]}
            )
        },
        {
            "depth": pd.DataFrame(
                {"genic": [200, 100, 30], "gene": [20, 10, 17], "substantial": [True, True, True]}
            )
        },
    ]
    for record in frames:
        d = record["depth"]
        d["share"] = d.genic / d.genic.sum()
    row = common_rates(frames, "depth", "gene")
    assert row["bins"] == [0, 1]
    assert row["folds"] == [2, 2]
    assert row["genic_share_pct"] == pytest.approx([30000 / 301, 30000 / 330])
    assert row["standardized_fold"] == pytest.approx(2)
