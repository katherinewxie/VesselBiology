"""Deterministic arithmetic checks. Tiny fixtures are used only for software tests."""

from itertools import combinations, product

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from .aggregate import GROUPS, SPOTS, grouped, ratio
from .audit import independent_grid
from .coverage import eligibility, no_hit, occupancy
from .extract import bins
from .spots import assignment, impact, pair


@pytest.mark.parametrize("genes", [(2,), (2, 0), (2, 1, 3), (1, 1, 2, 1)])
def test_rarefaction_against_every_draw(genes):
    pool = [g for g, count in enumerate(genes) for _ in range(count)] + [-1, -1]
    n = len(pool)
    c = np.array([genes])
    for d in range(n + 1):
        enumerated = [len(set(z) - {-1}) >= min(2, len(genes)) for z in combinations(pool, d)]
        expect = occupancy(c, lambda x, draw=d: no_hit(np.array([[n]]), x, draw))
        assert expect[0] == pytest.approx(np.mean(enumerated), abs=1e-12)


def test_independent_thinning():
    pool = [0, 0, 1, 2, 2]
    p = 0.31
    probability = 0.0
    for flags in product([0, 1], repeat=len(pool)):
        h = {pool[i] for i, yes in enumerate(flags) if yes}
        if len(h) >= 2:
            probability += p ** sum(flags) * (1 - p) ** (len(pool) - sum(flags))
    assert occupancy(np.array([[2, 1, 2]]), lambda k: (1 - p) ** k)[0] == pytest.approx(probability)
    assert ratio(0, 0) is None
    assert ratio(0, 10) == 0


def test_pixel_and_tile_edges():
    b = pa.record_batch(
        {
            "x_location": [-0.01, 0, 24.99, 25, 27, 49, 50, 3],
            "y_location": [0.0, 0, 0, 0, 0, 25, 25, 50],
        }
    )
    tissue = np.ones((50, 50), bool)
    tissue[0, 27] = False
    valid, keys = bins(b, tissue, np.array([[0, 1], [2, 3]]))
    assert valid.tolist() == [False, True, True, True, False, True, False, False]
    assert keys.tolist() == [0, 0, 1, 3]


def test_area_partial_squares_and_origin():
    f = pd.DataFrame(
        {
            "y": [0, 0, 25, 25],
            "x": [0, 25, 0, 25],
            "area": [625, 625, 500, 250],
            "genic": [1250, 1250, 1250, 1250],
            "gene": [1, 3, 9, 1],
        }
    )
    a = grouped(f, 50)
    assert a.iloc[0].tolist() == [0, 0, 2000, 5000, 14]
    d, ok = eligibility(a, 50)
    assert d == 5000 and ok.all()
    a["area"] = 1999
    assert not eligibility(a, 50)[1].any()
    shift = grouped(f, 50, 25, 25)
    pd.testing.assert_frame_equal(shift, independent_grid(f, 50, 25, 25))


def test_pair_cardinality_first():
    good = np.array([[True, True], [True, False]])
    d = np.array([[0.0, 4.0], [4.0, 0.0]])
    a, b = assignment(good, d)
    assert list(zip(a, b, strict=True)) == [(0, 1), (1, 0)]
    a, b = assignment(np.ones_like(good), d)
    assert list(zip(a, b, strict=True)) == [(0, 0), (1, 1)]


def test_geography_and_myeloid_balance():
    f = pd.DataFrame(
        {
            "y": [0] * 6,
            "x": [300, 350, 400, 150, 100, 50],
            "area": [2500] * 6,
            "genic": [10000] * 6,
            "tumor12": [100, 100, 100, 100, 170, 100],
            "myeloid": [0, 25, 0, 0, 0, 0],
        }
    )
    rich = np.array([True, False, False, False, False, False])
    i, j, _, n = pair(f, rich, ~rich, 50)
    assert n == 1 and i.tolist() == [0] and j.tolist() == [1]
    i, j, _, n = pair(f, rich, ~rich, 50, True)
    assert n == 1 and i.tolist() == [0] and j.tolist() == [3]
    f.loc[3, "genic"] = 20000
    i, j, _, n = pair(f, rich, ~rich, 50, True)
    assert n == len(i) == len(j) == 0


def test_complete_block_deletion():
    t = impact(np.array([4.0, 6.0, 1.0]), np.array([0.0, 2.0, 3.0]), np.array([9, 9, 1]))
    assert t["mean_diff"] == 2 and t["loo_min"] == -2 and t["loo_max"] == 4


def test_endpoint_disjointness():
    for key in ["T_core", "CD3"]:
        for endpoint in SPOTS["endpoints"]:
            assert not set(GROUPS[key]) & set(GROUPS[endpoint])
