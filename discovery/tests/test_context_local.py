"""Independent small examples and sealed-output checks for joint spatial matching."""

import json
import re

import numpy as np
import pytest

from arborst.common import verify
from discovery import context_local as local
from refinement import records


def stratum(tile, depth, epi, near, far):
    return [
        (tile, depth, epi, arm, flag) for arm, flags in ((True, near), (False, far)) for flag in flags
    ]


def measure(rows, cut=150):
    tile, depth, epi, near, outcome = map(np.asarray, zip(*rows, strict=True))
    return local.local(
        tile, depth, epi, near, ~near, outcome.astype(bool), np.ones(len(rows), bool), cut
    )


@pytest.mark.parametrize("cut", [100, 150, 200])
def test_context_boundary_finite_only_zero_events_preserved(cut):
    tile = (1, 0, 0)
    rows = stratum(tile, 1, cut - 1, [0], [0]) + stratum(tile, 1, cut, [1], [0])
    for epi in (20, 0, np.nan, np.inf):
        rows += stratum(tile, 1, epi, [1], [1])
    q = measure(rows, cut)
    assert q["tiles"] == 1 and q["eligible"] == 4
    assert q["weight"] == 0.25
    assert q["adjacent"]["delta"] == 0 and q["remote"]["delta"] == q["delta"] == 1
    empty = measure(rows[4:], cut)
    assert empty["eligible"] == empty["tiles"] == 0
    assert empty["delta"] is None


def test_islands_tiles_and_epithelial_strata_must_all_match():
    t = (1, 0, 0)
    adjacent = stratum(t, 0, 45, [1], [0])
    for other in ((2, 0, 0), (1, 1, 0), (1, 0, 1)):
        q = measure(adjacent + stratum(other, 2, 160, [1], [0]))
        assert q["adjacent"]["supported_tiles"] == q["remote"]["supported_tiles"] == 1
        assert q["tiles"] == q["weight"] == 0
        assert q["remote"]["delta"] is q["delta"] is None
    cross = stratum(t, 2, 160, [1], []) + stratum(t, 3, 230, [], [0])
    assert measure(adjacent + cross)["tiles"] == 0
    assert measure(adjacent)["tiles"] == 0


def test_shared_tile_mixture_after_stratum_overlap_weighting():
    t, v = (1, 0, 0), (1, 0, 1)
    # The first tile's adjacent pair of strata have masses 1 and 1.5.
    # Its remote mass is 1. The other tile has masses 1 and 2.
    rows = (
        stratum(t, 0, 45, [1, 1], [0, 0])
        + stratum(t, 1, 78, [0] * 6, [1, 1])
        + stratum(t, 2, 165, [1, 1], [0, 0])
        + stratum(v, 1, 80, [1, 1], [1, 1])
        + stratum(v, 3, 201, [1, 0, 0, 0], [1, 1, 0, 0])
        + stratum(v, 2, 157, [1] * 8, [])
        + stratum((2, 0, 0), 0, 43, [1] * 9, [1] * 9)
    )
    q = measure(rows)
    weights = [5 / 7, 2 / 3]
    assert q["tiles"] == 2 and q["weight"] == pytest.approx(sum(weights))
    assert q["adjacent"]["strata"] == 3 and q["remote"]["strata"] == 2
    assert q["adjacent"]["matched_near"] == 10 and q["remote"]["matched_near"] == 6
    assert q["adjacent"]["near"] == pytest.approx(np.average([0.4, 1], weights=weights))
    assert q["adjacent"]["far"] == pytest.approx(np.average([0.6, 1], weights=weights))
    assert q["remote"]["near"] == pytest.approx(np.average([1, 0.25], weights=weights))
    assert q["remote"]["far"] == pytest.approx(np.average([0, 0.5], weights=weights))
    assert q["delta"] == pytest.approx(np.average([1.2, -0.25], weights=weights))


def example(name, adjacent, remote, weight):
    q = {
        "donor": name,
        "tiles": int(weight > 0),
        "weight": weight,
        "delta": remote - adjacent if weight else None,
    }
    for side, x in zip(local.SIDES, (adjacent, remote), strict=True):
        q[side] = {"near": x, "far": 0.0, "delta": x, "matched_near": 20, "matched_far": 20, "strata": 1}
    return q


def test_floor_within_sample_equal_donors_paired_uncertainty():
    rows = [
        example("A", 0.1, 0.2, 5),
        example("A", 0.3, 0.6, 6),
        example("B", 0.6, 0.8, 10),
        example("C", 1, 0, 4),
        example("C", 1, 0, 2),
        example("D", None, None, 0),
    ]
    q = local.summarize(rows, "base", 7)
    assert q["support"] == {"included": 3, "below_floor": 2, "no_joint_tile": 1}
    assert q["samples"] == q["tiles"] == 3 and q["n"] == 2
    assert q["adjacent"]["delta"] == pytest.approx(0.4)
    assert q["remote"]["delta"] == pytest.approx(0.6)
    assert q["adjacent"]["interval"] == pytest.approx([0.2, 0.6])
    assert q["delta"] == pytest.approx(0.2) and q["interval"] == pytest.approx([0.2, 0.2])
    assert q["values"][2]["delta"] is q["values"][3]["delta"] is None
    assert local.summarize(rows, "mass1", 7)["n"] == 3
    single = local.summarize(rows[:2], "base", 7)
    assert single["n"] == 1 and single["interval"] is None
    none = local.summarize(rows[-3:], "base", 7)
    assert none["n"] == 0 and none["delta"] is none["adjacent"]["delta"] is None


def test_public_receipt_roster_support_and_interval_replay():
    r = records.receipt(local.OUT)
    verify(r["sources"])
    assert r["post_hoc"] and r["status"] == "verified"
    assert all(k.startswith(("results/discovery/", "discovery/")) for k in r["sources"])
    assert not re.search(
        r"(?:BK|CE)\d+|XETG\d+|data/raw|runs/cache|atlas_sample|sign_p|holm_p|p_value", json.dumps(r)
    )
    assert set(r["checks"]) == {"wall_frc", "wall_ccl", "atlas_frc"}
    for key, modes in r["checks"].items():
        atlas = key.startswith("atlas")
        seed = 989230 if atlas else 583492
        assert set(modes) == set(local.SETTINGS)
        for mode, q in modes.items():
            assert (q["threshold_um"], q["minimum_joint_weight"], q["shift_um"]) == local.SETTINGS[mode]
            assert q["donors_in_scope"] == len(q["values"]) == (9 if atlas else 8)
            assert q["samples_in_scope"] == sum(q["support"].values()) == (22 if atlas else 20)
            assert q["samples"] == q["support"]["included"] == sum(v["samples"] for v in q["values"])
            assert q["tiles_before_floor"] >= q["tiles"] == sum(v["tiles"] for v in q["values"])
            assert q["n"] == q["positive"] + q["negative"] + q["ties"]
            for v in q["values"]:
                assert (v["samples"] == 0) == (v["delta"] is None)
                if v["samples"]:
                    assert v["delta"] == pytest.approx(v["remote"]["delta"] - v["adjacent"]["delta"])
            vals = [v["delta"] for v in q["values"] if v["samples"]]
            assert len(vals) == q["n"]
            if len(vals) >= 2:
                boot = np.random.default_rng(seed).choice(vals, (20000, len(vals))).mean(axis=1)
                assert q["interval"] == pytest.approx(np.quantile(boot, [0.025, 0.975]))
            else:
                assert q["interval"] is None
