"""Spatial controls using small synthetic arrays and hand-counted interfaces."""

from collections import Counter

import numpy as np
import pytest

from . import interfaces as it
from .within import standardized


@pytest.mark.parametrize("stride", [1, 2, 17])
def test_interfaces(stride):
    # A repeated neighbor can span multiple rows and cross a slab seam.
    grid = np.array([[1, 1, 0, 3], [1, 2, 0, 1], [1, 2, 2, 1], [1, 2, 0, 4]], dtype=np.uint32)
    a, b, widths = it.adjacent_sides(grid, 4, stride=stride)
    truth = Counter()
    for (i, j), x in np.ndenumerate(grid):
        for y in [grid[i - 1, j] if i else 0, grid[i, j - 1] if j else 0]:
            if x and y and x != y:
                truth[tuple(sorted((int(x), int(y))))] += 1
    assert dict(zip(zip(a, b, strict=True), widths, strict=True)) == truth
    assert truth[1, 2] == 5 and (2, 4) not in truth


def test_absent_and_diagonal():
    for im in (np.eye(3, dtype=np.uint32), np.array([[0, 1], [2, 0]], dtype=np.uint32)):
        assert all(len(v) == 0 for v in it.adjacent_sides(im, 2))


def test_interface_counts_keep_both_directions_and_no_self():
    u, v = np.array([0, 0, 0, 1, 2]), np.array([1, 2, 3, 3, 3])
    use = np.array([True, True, False, True])
    sites = np.array([True, False, False, True])
    src, dst, near = it.neighbors(u, v, use, sites, len(sites))
    assert set(zip(src, dst, strict=True)) == {(0, 1), (0, 3), (3, 0), (3, 1)}
    assert near.tolist() == [True, True, False, True]
    assert sum(near & ~sites) == 1


def test_location_null_with_fixed_cells():
    adjacent = np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
    cycle = np.array([0, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    strata = np.array([[0], [0], [1], [1], [1], [1], [2], [2]])
    info = it.local_null(adjacent, cycle, strata, 830, 9999)
    assert info["exposed"] == 5 and info["movable"] == 3 and info["observed"] == 2
    assert info["expected"] == 2 and info["lo"] == 1 and info["hi"] == 3
    const = it.local_null(adjacent, cycle, np.arange(8)[:, None], 830, 30)
    assert const["movable"] == 0 and const["lo"] == const["hi"] == 2


def test_site_composition_excludes_adjacent_and_self():
    sites = np.array([True, False, False, False, False, False])
    xy = np.array([[0, 0], [2, 0], [7, 0], [9, 0], [100, 0], [3, 0]])
    roi = np.array([1, 1, 1, 1, 1, 0], dtype=bool)
    lines = {"target": np.array([0, 1, 0, 1, 1, 0], dtype=bool)}
    (one,) = it.site_context(np.array([0]), np.array([1]), sites, xy, roi, lines)
    assert one["matched_sites"] == one["n_border"] == 1
    assert one["n_local"] == 2 and one["border"] == 1 and one["vicinity"] == 0.5


def test_background_balance_excludes_unmatched_and_checks_omissions():
    # Two shared strata with mass 2/3 and one discarded control.
    flag = np.array([True, False, False, True, True, False, False])
    keys = np.array([[1], [1], [1], [2], [2], [2], [3]])
    values = np.array([6, 1, 3, 9, 5, 4, 99], dtype=float)[:, None]
    x = standardized(flag, keys, values, keys)
    assert x["n1"] == x["n0"] == 3 and x["blocks"] == x["strata"] == 2
    assert x["first"][0] == pytest.approx(6.5) and x["second"][0] == pytest.approx(3)
    assert x["min_omit"][0] == pytest.approx(3) and x["max_omit"][0] == pytest.approx(4)
    with pytest.raises(ValueError, match="No matched"):
        standardized(flag, np.arange(7)[:, None], values, keys)
