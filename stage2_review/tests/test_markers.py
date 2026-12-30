"""Check count matching, support and equal weighting without study data."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from stage2_review import markers


def test_only_compare_cells_with_both_groups_at_equal_yield():
    total = np.array([3, 3, 3, 4, 4, 6, 7])
    gene = np.array([1, 0, 2, 2, 0, 4, 1])
    positive = np.array([1, 0, 0, 0, 1, 1, 0], bool)
    r = markers.exact(total, gene, positive)
    assert r == {
        "cells": 7,
        "total_events": 10,
        "shared_cells": 5,
        "positive_cells": 2,
        "events": 5,
        "observed": 1,
        "expected": 2,
    }
    assert markers.exact(total[::-1], gene[::-1], positive[::-1]) == r


def test_multiple_reads_of_one_marker_do_not_qualify():
    g = pd.Index([markers.GENE, *markers.MARKERS, "other"])
    x = np.zeros((3, len(g)), np.int64)
    x[:, :3] = [[0, 5, 0], [2, 2, 1], [4, 0, 0]]
    x[:, -1] = 7 - x.sum(1)
    rows = markers.measure(sparse.csr_matrix(x), g)
    assert rows["all"]["positive_cells"] == 1
    assert rows["all"]["observed"] == rows["all"]["expected"] == 2
    assert rows[markers.MARKERS[0]]["shared_cells"] == 0
    assert rows[markers.MARKERS[-1]] == rows["all"]


def test_within_donor_counts_precede_between_donor_ratios():
    r = markers.exact(np.array([5, 5]), np.array([2, 0]), np.array([True, False]))
    s = markers.exact(np.array([5, 5]), np.array([0, 2]), np.array([True, False]))
    rows = [r | {"donor": "a"}, r | {"donor": "a"}, s | {"donor": "b"}]
    stats = markers.combine(rows)
    assert stats["samples"] == 3 and stats["n"] == 2
    np.testing.assert_allclose(stats["values"], np.log2([4.5 / 2.5, 0.5 / 1.5]))
    assert stats["positive"] == stats["negative"] == 1
    assert "p_sign" not in stats


def test_absent_coverage_is_not_an_estimate():
    r = markers.exact(np.array([5, 6]), np.array([2, 1]), np.array([True, False]))
    assert r["shared_cells"] == 0
    with pytest.raises(ValueError, match="No supported signal"):
        markers.combine([r | {"donor": "one"}])
