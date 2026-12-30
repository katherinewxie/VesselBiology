"""Exercise fixed margins, single assignment, and source-level reconciliation."""

from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

from . import coincidence_verify as audit
from . import endothelial_sites as ec
from .overlap_check import exact
from .paired_profiles import METRICS


def test_exact_overlap_including_fixed_strata_and_skew():
    n, d, i = ([5, 6, 3, 4], [3, 4, 3, 0], [2, 5, 1, 3])
    totals = []
    for arrangement in product(*(combinations(range(k), r) for k, r in zip(n, i, strict=True))):
        totals.append(
            sum(sum(j < limit for j in cell) for cell, limit in zip(arrangement, d, strict=True))
        )
    law = exact(n, d, i)
    assert law["expect"] == pytest.approx(np.mean(totals))
    assert law["sd"] == pytest.approx(np.std(totals))
    assert [law["ref_lo"], law["ref_hi"]] == np.quantile(
        totals, [0.025, 0.975], method="inverted_cdf"
    ).tolist()
    assert exact([3, 5], [3, 0], [2, 2]) == {"expect": 2.0, "sd": 0.0, "ref_lo": 2, "ref_hi": 2}
    with pytest.raises(ValueError, match="Fixed margins"):
        exact([1], [2], [1])


def test_other_transcripts_same_detection_and_yield():
    signal = np.array([0, 1, 1, 0, 0, 1, 0, 0], int)
    genes = pd.Index(["control", "excluded", "weak", "rare", "zero", "always"])
    q = np.stack(
        [
            signal,
            signal,
            signal * 2,
            signal * np.array([0, 1, 0, 0, 0, 0, 0, 0]),
            signal * 0,
            signal * 0 + 1,
        ],
        axis=1,
    )
    depth = np.arange(10, 18, dtype=float)
    selected, stats, target = ec.similar(genes, q, depth, signal, {"excluded"}, number=2)
    assert list(selected) == [0, 2]
    assert target[2] == pytest.approx(np.corrcoef(depth, signal)[0, 1])
    np.testing.assert_allclose(stats[0], target)
    with pytest.raises(ValueError, match="Control support"):
        ec.similar(genes, q, depth, signal, {"excluded"}, number=4)


def test_reassign_tumor_cells_once_then_filter():
    t = pd.DataFrame(1.0, index=range(14), columns=METRICS)
    t["x_um"] = [0, 1, 2, 10, 19, 21, 23, 33, 45, 75, 76, 79, 190, 500]
    t["y_um"] = 0
    t["depth"] = 500
    t["division"] = [1] * 5 + [0] * 9
    pos = pd.DataFrame({"x_um": [0, 40, 195], "y_um": [0, 0, 0], "depth": 500, "area_um2": 120})
    sub, v = ec.sites(pos, t, 35, False)
    assert sub.x_um.tolist() == [0, 40]
    assert v.sites.tolist() == [5, 5] and v.division.tolist() == [1, 0]
    assert ec.sites(pos, t, 35, True)[0].empty
    assert ec.sites(pos.iloc[1:], t, 35, False)[1].sites.tolist() == [7]


def test_candidate_pair_exclusions():
    group = pd.DataFrame(
        {
            "x_um": [0, 25, 36, 50, 500],
            "y_um": 0,
            "area_um2": [80, 80, 80, 250, 80],
            "depth": 400,
            "edge": 50,
            "profile": [1, 1, 2, 3, 4],
        }
    )
    grid = ec.pair_grid(group, pd.DataFrame({"bg": 300, "sites": [7] * 5}))
    assert grid[0][0].tolist() == [False, False, True, False, False]
    left, right, distance = ec.match(grid, np.array([True, False, False, False, False]))
    assert (int(left[0]), int(right[0]), float(distance[0])) == (0, 2, 36.0)


@pytest.mark.parametrize("name", audit.SAMPLES)
def test_replays_and_matched_analyses_agree(name):
    if not (audit.RESULTS / "coincidence_verification.json").exists():
        pytest.skip("Requires the investigator results")
    frame, counts = audit.comparisons(name)
    assert counts["exact"] == 5 and counts["controls"] == 240
    assert int(frame.N.iloc[0]) == frame.N.iloc[1:].sum()
    assert int(frame.both.iloc[0]) == frame.both.iloc[1:].sum()
    assert np.allclose(frame.expected.iloc[0], frame.expected.iloc[1:].sum())
