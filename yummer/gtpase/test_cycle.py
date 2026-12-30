"""Independent examples for the exploratory RNA-breadth computation."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from . import cycle_cells as cc


def test_tied_rank_projection_with_singletons():
    x = np.array([[1, 0], [0, 0], [1, 1], [0, 1], [0, 1], [1, 0], [1, 0]])
    y = rankdata(np.array([0, 1, 1, 2, 6, 2, 3]))
    bins = np.array([[1, 0], [1, 0], [1, 1], [1, 1], [2, 0], [2, 0], [2, 1]])
    g = pd.get_dummies(pd.Series(list(map(tuple, bins))), dtype=float).to_numpy()
    full = np.column_stack([y, x])
    u = full - g @ np.linalg.lstsq(g, full, rcond=None)[0]
    np.testing.assert_allclose(cc.correlations(x, y, bins), np.corrcoef(u.T)[0, 1:])


def test_dropped_features_and_minimum_support():
    rng = np.random.default_rng(816)
    genes = pd.Index([*cc.PANEL, "Mki67", "Rhoj", "Cdc42", *[f"background_{i:03d}" for i in range(140)]])
    x = sparse.csr_matrix(rng.binomial(1, 0.4, size=(200, len(genes))))
    base, tests, refs = cc.evaluate(x, genes, cc.met.SPATIAL, "S", "tumor-like")
    assert all(a["supported"] for a in base) and len(base) == 2
    assert len(tests) == 8 and len(refs) == 198
    assert {a["gene"] for a in refs} == {"Rhoj", "Cdc42"}
    assert not {a["control"] for a in refs}.intersection([*cc.PANEL, *cc.TARGETS, "Mki67"])
    for target in ("Rhoj", "Cdc42"):
        assert len({a["control"] for a in refs if a["gene"] == target}) == 99
    base, tests, refs = cc.evaluate(x[:199], genes, cc.met.SPATIAL, "S", "tumor-like")
    assert not any(a["supported"] for a in base) and not tests and not refs
