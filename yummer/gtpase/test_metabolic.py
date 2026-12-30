"""Library-level sign tests and tied-rank correlations for cross-model transfer."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import metabolic as m


def test_signed_mean_and_sign_count_have_distinct_nulls():
    a = np.array([-1, -2, -3, 0, 1], dtype=float)
    b = m.exact(a)
    flips = [
        abs(sum(-x if s else x for x, s in zip(a, choices, strict=True)))
        for choices in product([True, False], repeat=len(a))
    ]
    assert b["tail"] == sum(t >= abs(a.sum()) for t in flips)
    assert b["assignments"] == 32
    assert b["sign_p"] == 0.625
    assert m.exact(np.zeros(5))["sign_p"] == 1.0


def test_tied_ranks_and_absent_rhoq():
    # Every cell has the same background complexity despite different panel detection.
    a = np.arange(100) % 7
    b = np.arange(100) % 4
    frame = pd.DataFrame({k: a for k in m.OUTCOMES if k != "Rhoq"})
    frame["Rhoj"] = b
    frame["detected"] = 250 + frame.gt(0).sum(axis=1)
    row = m.summarize(frame)
    assert row["occupied"] == 1 and "Rhoq_glycolysis" not in row
    assert np.isclose(row["Rhoj_glycolysis"], spearmanr(a, b).statistic)
    assert np.isclose(row["Cdc42_glycolysis"], 1.0)
    assert np.isclose(row["gap"], row["Rhoj_glycolysis"] - 1.0)


def test_small_and_transplanted_samples_do_not_enter_inference():
    rows = []
    for i in range(10):
        y = 0.1 if i >= 8 else -0.005
        vals = {g + "_" + p: y for g in m.TARGETS for p in (m.MET, m.SYN)}
        for scenario in [m.MAIN, *["omit_" + g for g in m.FEATURES[m.MET]]]:
            rows.append(
                {
                    "source": m.STUDY,
                    "sample": i,
                    "kind": "primary" if i != 8 else "transplant",
                    "scenario": scenario,
                    "n": 199 if i == 9 else 240,
                    "gap": y,
                    **vals,
                }
            )
    _, tests, passed = m.evaluate(rows)
    primary = tests[tests.family.eq("primary")].iloc[0]
    assert passed and primary.n == 8 and primary.p == 2 / 256
    assert (tests.loc[tests.family.eq("secondary"), "q"] == 2 / 256).all()
    for row in rows:
        if row["scenario"] == "omit_Hk2":
            row["gap"] = 0.005
    assert not m.evaluate(rows)[2]
