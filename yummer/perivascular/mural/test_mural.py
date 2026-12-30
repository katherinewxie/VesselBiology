"""Small algorithmic tests with no archived data dependencies."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from .base import GATE_PANEL, classify, groups, read_panel
from .depth import sample_counts
from .match import match
from .native import boundaries
from .profiles import expected, links, relation
from .robust import compare, omissions, pool


def test_band_endpoints():
    b = groups(np.array([0, 10, 11, 25, 26, 50, 51, 100, 101]))
    assert b["immediate"].sum() == 2
    assert b["near"].sum() == 4
    assert np.array_equal(b["immediate"] | b["adjacent"], b["near"])
    assert np.array_equal(b["within50"], b["near"] | b["mid"])
    assert np.array_equal(sum(b[k].astype(int) for k in ["near", "mid", "outer", "far"]), np.ones(9))
    assert np.array_equal(np.flatnonzero(b["outer"]), [6, 7])


def test_identity_is_not_a_single_marker_or_location():
    markers = pd.Index(GATE_PANEL)
    z = np.zeros((6, len(markers)), dtype=int)
    z[:, markers.get_loc("Kcnj8")] = 2
    z[0, markers.get_loc("Kcnj8")] = 20
    z[1:, markers.get_loc("Des")] = 1
    z[3:, markers.get_loc("Col1a1")] = 3
    z[3:, markers.get_loc("Lum")] = 2
    z[5, markers.get_loc("Notch3")] = 3
    lib = np.array([50, 500, 501, 500, 500, 500])
    calls = read_panel(z, markers, lib)
    assert np.array_equal(calls["mural"], [0, 1, 0, 1, 1, 1])
    assert np.array_equal(calls["fibro"], [0, 0, 0, 1, 1, 1])
    eligible = np.array([1, 1, 1, 1, 1, 0], bool)
    clean = np.array([1, 1, 0, 0, 1, 0], bool)
    out = classify(calls, eligible, clean)
    assert np.array_equal(out["double"], [0, 0, 0, 1, 1, 0])
    assert np.array_equal(out["clean_mural"], [0, 1, 0, 0, 1, 0])
    assert np.array_equal(out["mural_only"], [0, 1, 0, 0, 0, 0])


def test_all_pixels_are_compared_and_ties_have_one_owner():
    ids = np.zeros((7, 20), dtype="i4")
    ids[0, :10] = 1
    ids[0, 15] = 2
    xy = np.array([[9, 0], [12, 0], [9, 4], [15, 0], [14, 4]])
    r, c, d2 = links(ids, [1, 2], xy, 4)
    observed = relation(r, c, d2, 4, (2, len(xy)))
    assert np.array_equal(observed.toarray(), [[1, 1, 1, 0, 0], [0, 1, 0, 1, 0]])
    tie = relation(r, c, d2, 4, (2, len(xy)), True)
    assert np.array_equal(tie.toarray(), [[1, 1, 1, 0, 0], [0, 0, 0, 1, 0]])
    assert relation(r, c, d2, 0, (2, len(xy))).sum() == 2


def test_chance_support_matches_exhaustive_strata():
    link = sparse.csr_matrix([[1, 0, 0, 1, 0], [0, 0, 0, 0, 0], [0, 1, 1, 1, 1], [1, 0, 1, 0, 0]])
    labels = np.array([[1, 0], [0, 1], [0, 1], [1, 0], [0, 0]])
    z = np.array([5, 5, 5, 12, 12])
    draws = [
        (link @ labels[list(a + b)] > 0)
        for a in itertools.permutations(range(3))
        for b in itertools.permutations(range(3, 5))
    ]
    assert np.allclose(expected(link, labels, z), np.mean(draws, axis=0))


def test_native_sides_include_seams_and_omit_diagonals():
    image = np.array([[1, 1, 5, 3], [1, 1, 5, 3], [4, 4, 6, 3], [2, 2, 2, 3]])
    lut = np.array([-1, 0, 1, -1, -1, -1, -1])
    chunks = [(i, j, image[i : i + 2, j : j + 2]) for i in (0, 2) for j in (0, 2)]
    a, b, c, d = boundaries(chunks, image.shape, lut)
    assert np.array_equal(a, np.bincount(image.ravel()))
    assert dict(zip(zip(b, c, strict=True), d, strict=True)) == {
        (0, 4): 2,
        (0, 5): 2,
        (1, 4): 2,
        (1, 6): 1,
        (1, 3): 1,
    }
    for x, y in zip((a, b, c, d), boundaries([(0, 0, image)], image.shape, lut), strict=True):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError):
        boundaries(chunks[:-1], image.shape, lut)


def test_sampling_conserves_counts_without_replacement():
    rng = np.random.default_rng(7)
    a = np.array([[2, 3, 4], [1, 0, 3], [0, 0, 1], [1, 0, 0]])
    selected = sample_counts(a, np.array([9, 4, 1, 14]), 4, rng)
    assert np.array_equal(selected.sum(1)[:3], [4, 4, 1])
    assert np.all((selected <= a) & (selected >= 0))


def test_matching_retains_only_comparable_profiles():
    a = pd.DataFrame(
        {
            "n_cells": [2, 2, 4],
            "area_um2": [100, 120, 190],
            "length_um": [33, 40, 55],
            "profile_class": ["a", "b", "a"],
            "eligible_n": [7, 8, 9],
            "eligible_depth": [310, 420, 510],
        }
    )
    b = a.iloc[[2, 1, 0]].reset_index(drop=True)
    b.loc[0, "n_cells"] = 3
    b.loc[2, "eligible_depth"] = 800
    i, j = match(a, b, "neighborhood")
    assert list(i) == list(j) == [1]
    i, j = match(a, b, "shape")
    assert list(i) == [0, 1] and list(j) == [2, 1]


def test_matched_gradients_omit_unshared_strata():
    x = np.array([[1], [2], [3], [4]])
    z = np.array([0, 0, 1, 2])
    a = pool(x, np.ones(len(x)), z, np.array([1, 0, 1, 0], bool))
    b = pool(x, np.ones(len(x)), z, np.array([0, 1, 0, 1], bool))
    result = compare(a, b, 1, 1, ["readout"])
    assert result[0]["a"] == 1 and result[0]["b"] == 2 and result[0]["bins"] == 1
    assert not compare(a, b, 2, 1, ["readout"])
    q = omissions([[1], [2], [0]], [2, 3, 1], ["g"], 100)[0]
    assert q["estimate"] == 50 and q["positive"] == 2 and q["blocks"] == 3
    assert np.isclose(q["omit_low"], 100 / 3) and np.isclose(q["omit_high"], 60)
