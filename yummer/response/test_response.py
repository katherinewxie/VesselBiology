"""Small exact checks of the response comparison, plus consistency of the local release."""

import itertools
import math

import numpy as np
import pytest

from arborst.common import readj, readtsv
from yummer.response import base, challenge, location, robust
from yummer.response.atlas import merge


@pytest.mark.parametrize(
    "population", [(0, 0, 0), (0, 4, 0), (2, 1, 2), (1, 0, 1), (1, 1, 1), (5, 0, 2), (1,), (4,)]
)
def test_exact_marker_event(population):
    lib = sum(population) + 2
    molecules = np.repeat(np.arange(len(population) + 1), [*population, 2])
    for k in range(1, lib + 1):
        expected = 0
        for subset in itertools.combinations(molecules, k):
            hits = [x for x in subset if x < len(population)]
            expected += bool(hits) if len(population) == 1 else (len(hits) >= 3 and len(set(hits)) >= 2)
        p = robust.evidence_prob(np.array([population]), np.array([lib]), k)
        assert p[0] == pytest.approx(expected / math.comb(lib, k), abs=1e-10)


def test_nonreplacement_and_joint_evidence():
    rng = np.random.default_rng(128)
    data = np.array([[4, 0, 0, 4], [2, 2, 3, 1], [0, 3, 0, 0], [1, 2, 3, 0]])
    n = data.sum(1)
    assert challenge.joint_states(data, 2).tolist() == [
        [False, False, False],
        [True, True, True],
        [False, False, False],
        [True, False, False],
    ]
    for k in range(1, 4):
        result = challenge.draw(data, n, k, rng)
        assert (result >= 0).all() and (result <= data).all() and (result.sum(axis=1) == k).all()
    with pytest.raises(ValueError):
        challenge.draw(data, n, 4, rng)


def test_thinning_against_enumeration():
    for n in range(1, 10):
        for m in range(1, n + 1):
            expected = []
            for k in range(n + 1):
                hits = sum(min(indices) < k for indices in itertools.combinations(range(n), m))
                expected.append(hits / math.comb(n, m))
            np.testing.assert_allclose(challenge.coverage(n, np.arange(n + 1), m), expected, atol=1e-10)


def test_landmark_eligibility_is_identity_based():
    # One discordant label, one distinct cell at the same position and one distant cell.
    pts = np.array([[0, 0], [0, 0], [194, 198]])
    q = {
        "xy": pts,
        "area": 10,
        "landmarks": {"T_guard": pts[:1]},
        "inner": np.array([True, True, True]),
        "eligible": {"T_guard": np.array([False, True, True])},
    }
    z = challenge.reach([q, q])
    assert (z.n == 2).all() and (z.expected == 0.5).all() and (z.measured == z.expected).all()


def test_harmonic_balance_and_local_shuffle():
    flag = np.array([True, False, False, True, True, True, False, True])
    values = np.array([6, 1, 3, 9, 5, 4, 2, 99], dtype=float)[:, None]
    group = np.array([1, 1, 1, 2, 2, 2, 2, 3])
    got = location.paired(flag, group, values, group, perm=200, seed=3)
    assert (got["n1"], got["n0"], got["strata"]) == (4, 3, 2)
    assert got["first"][0] == pytest.approx(6) and got["second"][0] == pytest.approx(2)
    assert got["shuffle_lo"][0] < 0 < got["shuffle_hi"][0]
    reverse = location.paired(~flag, group, values, group)
    assert np.array_equal(reverse["difference"], -got["difference"])
    assert location.paired(flag, np.arange(8), values, group) is None


def test_partial_area_is_preserved():
    q = np.arange(15).reshape(3, 5)
    assert merge(q).tolist() == [[12, 20, 13], [21, 25, 14]]
    assert merge(q).sum() == q.sum()


def test_state_membership_is_disjoint():
    state = set().union(*(set(base.MODULES[k]) for k in ["IFN", "division", "synthesis"]))
    assert len(state) == sum(len(base.MODULES[k]) for k in ["IFN", "division", "synthesis"])
    assert not state.intersection(g for m in base.GATES.values() for g in m["genes"].split())
    assert "Igf2bp1" not in state


@pytest.mark.skipif(not (base.BASE / "verification.json").is_file(), reason="Restricted local audits")
def test_local_combined_receipt():
    record = base.previous(base.BASE / "verification.json")
    assert record["parents"] == 23
    audit = readj(base.BASE / "audit.json")
    for key, v in audit["parents"].items():
        assert audit["inputs"][key] == v
    q = readtsv(base.BASE / "effects.tsv")
    assert q.shape[0] == 106
    np.testing.assert_allclose(q.r / q.s, q.fold)
    np.testing.assert_allclose(q.r - q.s, q.delta)
    assert (q.s_blocks > 0).all() and (q.r_blocks > 0).all()
    assert (q.lo <= q.hi).all()
    assert readj(base.BASE / "summary.json")["order"] == base.SAMPLES
