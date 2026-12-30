"""Occupancy and immune composition are different estimands in the same tissue."""

import numpy as np
import pytest

from discovery import neighbors as nb


def test_neighbors_exclude_self_and_different_owners():
    xy = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [0.0, 0.0], [6.0, 8.0]])
    # A duplicate location with a distinct identity is still a different cell.
    labels = np.array([[1, 0, 1], [0, 1, 1], [1, 0, 1], [0, 0, 1], [0, 0, 0]], dtype=bool)
    c = nb.counts(xy, np.array(["x", "x", "y", "x", "x"]), labels, 5, True)
    np.testing.assert_array_equal(c, [[0, 1, 2], [1, 0, 2], [0, 0, 0], [1, 1, 2], [0, 1, 1]])


def test_counts_include_singletons_and_empty_fields():
    for n in (0, 1):
        out = nb.counts(np.ones((n, 2)), np.ones(n), np.ones((n, 3), dtype=bool), 2, True)
        assert out.shape == (n, 3)
        assert not out.any()


def test_zero_immune_does_not_mean_zero_fraction():
    out = nb.endpoints(np.array([[0, 0, 0], [0, 0, 1], [2, 2, 5], [1, 0, 1], [0, 2, 3]]))
    assert out["either"][0].all()
    assert out["either"][1].tolist() == [False, False, True, True, True]
    assert out["t_mix"][0].tolist() == [False, False, True, True, True]
    assert out["t_immune"][0].tolist() == [False, True, True, True, True]
    assert out["t_mix"][1][2:] == pytest.approx([0.5, 1, 0])
    assert out["t_immune"][1][1:] == pytest.approx([0, 0.4, 1, 0])
    with pytest.raises(ValueError, match="Overlapping"):
        nb.endpoints(np.array([[4, 3, 5]]))


def test_comparison_differs_with_radial_matching():
    # One fibroblast of each type and their respective T/macro neighbor.
    xy = np.array([[0.0, 0.0], [65.0, 0.0], [1.0, 0.0], [66.0, 0.0]])
    labels = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 1], [0, 1, 1]], dtype=bool)
    groups = {"A": (np.array([1, 1, 0, 0], dtype=bool), np.array([1, 0, 0, 0], dtype=bool))}
    results = nb.comparison(xy, np.ones(4), np.array([5.0, 10.0, 4.0, 11.0]), labels, groups)["results"][
        "A"
    ]
    base = results["base"]
    assert base["either"]["delta"] == 0
    assert base["t"]["delta"] == 1
    assert base["mac"]["delta"] == -1
    assert base["t_mix"]["delta"] == 1
    assert results["thin"]["t_mix"]["delta"] is None
    assert "capture" not in results


def test_one_fibroblast_counts_once_even_with_multiple_neighbors():
    xy = np.array(
        [
            [0.0, 0.0],
            [80.0, 0.0],
            [160.0, 0.0],
            [1.0, 0.0],
            [81.0, 0.0],
            [82.0, 0.0],
            [83.0, 0.0],
            [161.0, 0.0],
        ]
    )
    labels = np.array([[0, 0, 0]] * 3 + [[1, 0, 1]] + [[0, 1, 1]] * 4, dtype=bool)
    g = {"F": (np.arange(8) < 3, np.arange(8) < 2)}
    out = nb.comparison(xy, np.ones(8), np.ones(8), labels, g)["results"]["F"]["base"]
    assert out["t_mix"]["delta"] == 0.5
    assert out["t_mix"]["used1"] == 2


def test_reduce_sections_uses_donor_and_minimum_weight():
    rows = [
        {
            "section": i,
            "donor": k,
            "left": v,
            "right": 0.0,
            "delta": v,
            "used1": 3,
            "used0": 4,
            "strata": 1,
            "weight": wt,
        }
        for i, (k, v, wt) in enumerate(
            (("A", 1.0, 1.0), ("A", 0.5, 2.0), ("B", 0.0, 1.0), ("C", 0.2, 0.99))
        )
    ]
    check = nb.reduce_sections(rows)
    assert check["mean"] == 0.375 and check["n"] == 2
    assert check["samples"] == 3 and check["used1"] == 9
    with pytest.raises(ValueError, match="Duplicate"):
        nb.reduce_sections(rows + [rows[0]])
