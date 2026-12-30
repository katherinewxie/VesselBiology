"""Toy arithmetic and available private-record assertions. No illustrative inputs feed the study."""

import numpy as np
import pandas as pd
import pytest

from arborst.common import readj

from .sources import SAVE, O

if not (O / "boundary.json").exists():
    pytest.skip("Requires the private territory release", allow_module_level=True)

from .audit import shared
from .fit import CLASSES, LABELS, OTHER, P, classify, sample_markers
from .myeloid import anchors, auc, balance
from .transfer import GATES, READS, get_fit


def test_abstain_single_gene_low_support_and_ties():
    markers = {name: [name + "1", name + "2", name + "3"] for name in CLASSES}
    genes = pd.Index([g for v in markers.values() for g in v])
    x = np.zeros((7, 12), dtype="i4")
    x[0, 0] = 999
    x[1, :3] = [1, 1, 0]
    x[2, :6] = [2, 1, 0, 3, 2, 0]
    x[3, :6] = [2, 2, 0, 1, 1, 0]
    x[4, :6] = [2, 2, 0, 2, 2, 0]
    x[5, :6] = [1, 1, 0, 2, 2, 2]
    assert classify(x, genes, markers).tolist() == [
        OTHER,
        OTHER,
        OTHER,
        "tumor",
        OTHER,
        "myeloid",
        OTHER,
    ]
    assert classify(x, genes, markers, "strict").tolist() == [OTHER] * 5 + ["myeloid", OTHER]
    assert classify(x, genes, markers, "binary")[1] == "tumor"


def test_joint_without_replacement():
    z = np.array([[0, 0, 0], [1, 3, 4], [500, 98, 0], [0, 5, 1000], [8, 99, 101]], dtype="i4")
    n = z.sum(1)
    n[-1] += 300
    sampled = sample_markers(z, n, np.random.default_rng(3))
    assert np.all((0 <= sampled) & (sampled <= z))
    assert np.array_equal(sampled[:2], z[:2])
    assert np.all(sampled[2:4].sum(1) == P["depth"])
    assert sampled[-1].sum() <= P["depth"]
    with pytest.raises(ValueError, match="twice"):
        sample_markers(z, n - 1, np.random.default_rng(3))


def test_disjoint_myeloid_proxies_and_ties():
    d = pd.DataFrame(
        [
            [2, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 0, 0, 2, 3, 0],
            [3, 0, 2, 0, 0, 0],
            [0, 0, 0, 0, 0, 5],
        ],
        columns=["Ly6c2", "Plac8", "Retnlg", "C1qa", "C1qb", "C1qc"],
    )
    assert anchors(d).tolist() == ["L", "other", "Q", "other", "other"]
    assert auc([2, 3], [0, 1]) == 1
    assert auc([2, 3], [4, 5]) == 0
    assert auc([0, 1], [0, 1]) == 0.5
    assert auc([0, 1], [0, -1]) == 0.875


def test_weighted_local_overlap():
    obs = pd.DataFrame({"x_um": [20, 85, 101, 300, 305, 500, 505, 506], "y_um": np.zeros(8)})
    depth = np.array([100, 200, 100, 200, 100, 300, 100, 100])
    marker = np.array([1, 0, 0, 1, 0, 1, 0, 0], dtype=bool)
    z = np.column_stack(([2, 2, 1, 1, 1, 300, 100, 100], [1, 2, 3, 1, 2, 0, 0, 0]))
    q = balance(obs, depth, z, marker)
    assert q["strata"] == 2 and q["used_pos"] == 2 and q["used_neg"] == 3
    assert q["L_neg"] == pytest.approx(100)
    assert q["L_pos"] == pytest.approx((4 * 200 + 3 * 50) / 7)
    assert balance(obs, depth, z, np.zeros(8, bool)) == {"strata": 0}


def test_shared_ifn_strata_and_fractional_rate():
    # Both sides share low IFN and high IFN strata but one extra stratum occurs in R only.
    def toy(counts):
        groups = []
        for n, ifn, l, q in counts:
            groups += [{"transcript_counts": 200, "IFN": ifn, "L": l, "Q": q, "reduced": l - 1}] * n
        return pd.DataFrame(groups)

    s = toy([(10, 0, 3, 4), (20, 3, 4, 6)])
    r = toy([(20, 0, 6, 4), (10, 3, 8, 6), (10, 1, 10, 11)])
    z = shared([s, r], True)
    assert z["strata"] == 2 and z["effective"] == pytest.approx(2)
    assert z["S"]["n"] == z["R"]["n"] == 30
    assert z["S"]["L"] == pytest.approx(175)
    assert z["ratio"] == pytest.approx(2)
    assert z["no_Samhd1"] == pytest.approx(2.4)


@pytest.mark.skipif(
    not (SAVE / "verification.json").exists(), reason="Requires private transfer release"
)
def test_disjoint_panels_and_complete_ledgers():
    q = get_fit()
    unused = {g for v in READS.values() for g in v}
    unused.update(g for v in GATES.values() for g in v["genes"].split())
    assert not (set(q["allowed"]) & unused)
    for m in q["models"].values():
        assert set(m) == set(CLASSES)
    summary = readj(SAVE / "summary.json")
    for example in summary["samples"].values():
        for rule in ["primary", "guard"]:
            assert sum(example[rule][k]["n"] for k in LABELS) == example["total"]
            for k in CLASSES:
                r = example[rule][k]
                assert 0 <= r["clean_gate"] <= r["has_gate"] <= r["n"]
