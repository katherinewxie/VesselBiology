"""Arithmetic and guard-rail tests. Tiny arrays here do not enter any report."""

import itertools

import numpy as np
import pytest
from scipy import sparse

from arborst.common import readj, sha
from yummer.core import ROOT
from yummer.response.pathways.aggregate import tile_counts
from yummer.response.pathways.common import DEST, P
from yummer.response.pathways.context import weights
from yummer.response.pathways.screen import (
    calibration,
    centered_ranks,
    contrast,
    membership,
    rate,
    reductions,
)


def test_rate_is_a_proportion_and_ratio_is_symmetric():
    x = np.array([[4, 2, 3], [0, 0, 8]])
    y = np.array([[2, 2, 5], [0, 3, 1]])
    np.testing.assert_allclose(rate(x).sum(1), 1e4)
    np.testing.assert_allclose(rate(x), rate(x * 60))
    np.testing.assert_allclose(contrast(rate(x), rate(y)), -contrast(rate(y), rate(x)), atol=1e-12)
    with pytest.raises(ValueError, match="Empty"):
        rate(np.zeros(3))


def test_centered_midrank_and_exact_random_set_sd():
    mean = np.arange(9)
    x = np.array([-0.4, 0.1, 0.1, 0.2, 0.2, 0.3, 0.8, 1, 100])
    z, strata, bins = centered_ranks(mean, x, mean < 8, n_bins=2)
    np.testing.assert_array_equal(strata, [0] * 4 + [1] * 4 + [-1])
    np.testing.assert_allclose(z, [-37.5, 0, 0, 37.5, -37.5, -12.5, 12.5, 37.5, 0])
    m = membership({"one": np.array([1, 2, 4]), "two": np.array([3, 4, 5])}, 9)
    a = calibration(m, z, bins, 442, trials=1024)
    b = calibration(m, z, bins, 442, trials=1024)
    np.testing.assert_array_equal(a, b)
    assert np.all(a.matched_exceed <= a.screen_exceed)
    values = np.array(
        [
            (f[1] + f[2] + h[0]) / 3
            for f in itertools.permutations(z[:4])
            for h in itertools.permutations(z[4:8])
        ]
    )
    assert a.matched_sd.iloc[0] == pytest.approx(values.std())


def test_balancing_uses_minimum_mass_and_rejects_unshared_bins():
    a = np.array([[1, 1], [1, 1], [1, 1], [2, 2], [2, 2], [3, 3]])
    b = np.array([[1, 1], [1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [4, 4]])
    (wa, wb), mass, n = weights(a, b, 2)
    assert mass == 4 and n == 2
    assert wa[:3].sum() == pytest.approx(0.5)
    assert wb[2:6].sum() == pytest.approx(0.5)
    assert wa[-1] == wb[-1] == 0
    with pytest.raises(ValueError, match="joint support"):
        weights(a, b, 4)


def test_deletions_agree_with_direct_centroid_exclusions():
    xy = np.array(
        [[0, 0], [199.9, 1], [200, 0], [399, 0], [400, 220], [777, 233], [1222, 1444], [2900, 300]]
    )
    a = np.arange(len(xy) * 3).reshape(len(xy), 3)
    b = np.flip(a, axis=1) + 5
    data = []
    for x in [a, b]:
        tiles, n, counts = tile_counts(sparse.csr_matrix(x), xy)
        assert n.sum() == len(x)
        data.append({"tile": tiles, "counts": counts, "main": x.sum(axis=0)})
    observed, grids = reductions(data)
    assert len(grids) == 24
    for width in P["block_um"]:
        expected = []
        for side, x in enumerate([a, b]):
            for offset in P["origin_fractions"]:
                pairs = np.floor((xy + np.asarray(offset) * width) / width).astype(int)
                for key in sorted(set(map(tuple, pairs))):
                    omit = (pairs == key).all(axis=1)
                    rates = [rate(a.sum(axis=0)), rate(b.sum(axis=0))]
                    rates[side] = rate(x[~omit].sum(axis=0))
                    expected.append(contrast(*rates))
        np.testing.assert_allclose(observed[width], expected)


@pytest.mark.skipif(not (DEST / "verification.json").is_file(), reason="Private mouse output missing")
def test_verified_pathway_ledger():
    proof = readj(DEST / "verification.json")
    assert proof["status"] == "verified"
    for path, h in {**proof["inputs"], **proof["files"]}.items():
        assert sha(ROOT / path) == h, path
    out = readj(DEST / "summary.json")
    for group, s in out["strata"].items():
        assert proof["checks"][group]["all_rows"] == s["n_sets"]
        assert s["n_omitted"] == 89
        assert s["focus"]["R-MMU-2555396"]["rank_order"] == 1
        assert s["checks"]["repair_noncycle"]["n"] < s["checks"]["repair"]["n"]
        assert s["checks"]["induced_strict"]["n"] <= s["checks"]["induced_both"]["n"]
        assert all(v > 0 for v in s["omissions"].values())
