"""Small, fully specified edge cases for the exploratory tissue review."""

import itertools

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely as sg
from scipy import sparse
from scipy.stats import binomtest, false_discovery_control

from rna_review.likelihood import Matrix
from stage2_review import (
    groups,
    local,
    lock,
    measure,
    nuclei,
    pericyte,
    regions,
    relabel,
    statistics,
    transfer,
    verify,
)


@pytest.mark.parametrize("n", [1, 2, 5, 7, 10, 12, 15, 19])
def test_donor_tests(n):
    for k in range(n + 1):
        assert statistics.sign_p(k, n - k) == pytest.approx(binomtest(k, n).pvalue)
    d = statistics.summarize([1.0] * n + [0] * 3)
    assert d["n"] == n + 3 and d["ties"] == 3 and d["p_sign"] == statistics.sign_p(n, 0)


def test_sign_flip_uses_magnitudes():
    a = np.array([1.9, -0.4, 0.5, 0.1, -0.3, 2.2])
    scores = [
        abs(a @ np.asarray(s)) >= abs(a.sum()) - 1e-10 for s in itertools.product((-1, 1), repeat=len(a))
    ]
    assert statistics.flip(a) == pytest.approx(np.mean(scores))


def test_holm_and_bh_reserve_missing():
    raw = [0.07, 0.01, np.nan, 0.02, 0.02]
    adjusted = statistics.adjust(raw)
    assert adjusted[[0, 1, 3, 4]] == pytest.approx([0.14, 0.05, 0.08, 0.08])
    assert np.isnan(adjusted[2])
    bh = statistics.adjust(raw, "bh")
    expected = false_discovery_control(np.nan_to_num(raw, nan=1))
    assert bh[[0, 1, 3, 4]] == pytest.approx(expected[[0, 1, 3, 4]])
    with pytest.raises(ValueError):
        statistics.adjust([-1])


def test_limit_for_five_pairs_and_no_evidence():
    assert statistics.sign_p(5, 0) == 0.0625
    assert statistics.summarize([])["p_sign"] is None
    assert statistics.summarize([0])["hi"] is None
    empty = transfer.evidence([{"events_high": 0, "events_low": 0, "value": 0} for _ in range(3)])
    assert empty["n"] == empty["ties"] == 3 and not empty["estimable"]
    assert empty["mean"] is None and empty["lo"] is None and empty["hi"] is None
    assert empty["p_sign"] is None and not empty["values"]


def test_prevent_signed_overflow_and_invalid_half_count():
    true, old, wrapped = pericyte.floors([50000], [50000])
    assert wrapped == 1 and old < 0 and true == pytest.approx(0.125)
    f = groups.contrasts(
        np.array([[1.0, 0], [0.0, 0]]), np.array([50000.0, 50000.0]), np.array([0, 0]), np.array([1, 0])
    )
    assert f[0] == pytest.approx([np.log2(5), 0])
    true, old, wrapped = pericyte.floors([65000, 40000], [130000, 10000])
    assert wrapped == 1 and true > 0 and true != old
    with pytest.raises(ValueError):
        pericyte.floors([0], [10])


def test_group_assignment_nearest_only_and_unsupported_gap():
    # T cell at x=5 is 3 units from each endothelial outline, its vote is unique.
    g = np.array([sg.box(0, 0, 2, 2), sg.box(8, 0, 10, 2), sg.box(5, 1, 5.1, 2)], object)
    g[2] = sg.box(4.9, 1, 5.1, 2)
    res = regions.links(g, np.array([True, True, False]), np.array([False, False, True]))
    assert res.n4.tolist() == [1, 1, 1] and res.n8.tolist() == [2, 2, 2]
    assert res.t4[:2].sum() == 1 and res.t8.tolist() == [1, 1, 1]
    assert res.gap_um[2] == pytest.approx(2.9)


def test_pair_maximum_cardinality_precedes_distance():
    # A greedy match on the first row spoils the second one.
    cost = np.array([[0.01, 7, 10], [1, 8, 9], [12, 11, 10.0]])
    i, j = local.pairs(cost, cost <= 7)
    assert list(zip(i, j, strict=True)) == [(0, 1), (1, 0)]
    i, j = local.pairs(cost, cost < 0)
    assert len(i) == len(j) == 0


def test_minimum_total_distance_within_strata():
    df = pd.DataFrame(
        {
            "high": [True] * 6 + [False] * 6,
            "stratum": [0] * 5 + [1] + [0] * 5 + [2],
            "library": [30] * 12,
            "cells": [1] * 12,
            "depth": [50] * 12,
        }
    )
    centers = pd.DataFrame({"x": [0, 2, 4, 6, 8, 10, 8, 6, 4, 2, 0, 10], "y": [0] * 12})
    v = local.match(df, centers, "500_strict")
    assert len(v) == 10 and v.separation.sum() == 0
    assert set(v.index).isdisjoint([5, 11])
    df.loc[0, "library"] = 100
    assert local.match(df, centers, "500_strict") is None


def test_shared_support_zero_and_pooled_exposure():
    u = pd.DataFrame(
        {
            "stratum": [0] * 6 + [1] * 4 + [2, 3],
            "high": [True, False] * 6,
            "total": [400000, 500000, 100000, 100000, 200000, 300000, 55, 48, 21, 12, 12, 11],
            "SELE": [1, 2, 5, 0, 3, 1, 3, 1, 0, 1, 200, 300],
            "LEPR": 0,
            "cells": 1,
        }
    )
    s = groups.evaluate(u, features=["SELE", "LEPR"])
    assert s["high"] == s["low"] == 5 and s["strata"] == 2
    assert s["effects"][0, 0] == pytest.approx(verify.weighted(u, ["SELE"]))
    assert s["effects"][0, 1] == 0
    assert groups.evaluate(u.iloc[1:], features=["SELE"]) is None
    assert verify.weighted(u.iloc[1:], ["SELE"]) is None
    np.testing.assert_allclose(
        groups.evaluate(u.assign(high=~u.high), features=["SELE", "LEPR"])["effects"], -s["effects"]
    )


def test_group_membership_before_distance_exclusion():
    frame = pd.DataFrame(
        {
            "fine": ["VE3_Ven"] * 6,
            "broad": ["BEC"] * 6,
            "n4": 2,
            "t4": [2, 2, 1, 1, 0, 0],
            "g4": [0, 0, 1, 1, 2, 2],
            "depth": [100.0, 100.0, 100.0, 100.0, 200.0, 400.0],
            "tdist": [15.0, 15.01, 25.0, 25.0, 20.0, 20.0],
            "x": 0.0,
            "y": 1.0,
            "total": 20,
            **{g: 1 for g in groups.INDIVIDUAL},
        }
    )
    v = groups.group_rows(frame, groups.Design(away=True))
    assert v.index.tolist() == [0, 2] and v.high.tolist() == [True, False]
    assert v.cells.tolist() == [1, 2] and v.SELE.tolist() == [1, 2]
    assert v.band.tolist() == [1, 2]


def test_q20_recount_and_overlap(tmp_path):
    p = tmp_path / "tx.parquet"
    df = pd.DataFrame(
        {
            "cell_id": ["c", "c", "UNASSIGNED", "c", "a", "a"],
            "feature_name": ["X", "X", "Y", "control", "Y", "Y"],
            "qv": [20.0, 19.9, 22.0, 35.0, 21.0, 40.0],
            "overlaps_nucleus": [1, 1, 0, 0, 1, 0],
            "is_gene": [True, True, True, False, True, True],
        }
    )
    pq.write_table(pa.Table.from_pandas(df), p)
    m = Matrix(
        pd.Index(["a", "c"]), pd.Index(["X", "Y"]), sparse.csr_matrix([[0, 2], [1, 0]], dtype=np.int32)
    )
    v, s = nuclei.recount(p, m)
    assert (s["assigned"], s["inner"], s["unassigned"]) == (3, 2, 1)
    assert v.toarray().tolist() == [[0, 1], [1, 0]]
    df.loc[0, "cell_id"] = "unknown"
    pq.write_table(pa.Table.from_pandas(df), p)
    with pytest.raises(ValueError, match="Invalid molecule label"):
        nuclei.recount(p, m)


def test_source_allocation_uses_rna_share_and_epithelial_exclusions():
    c = pd.DataFrame(
        {
            "broad": ["Pericyte", "DC", "KC", "KC_adnexal", "Sweat"],
            "fine": ["Pericyte1", "DC", "KC", "A", "B"],
            "mural_core": [True, False, False, False, False],
            "blood_core": False,
            "tdist": 20.0,
            "depth": 120.0,
            "total": [10, 90, 100, 100, 100],
            "CCL26": [2, 2, 10, 20, 20],
            "ADRA2B": [1, 0, 2, 3, 4],
        }
    )
    rows = list(measure.allocation(c, c))
    a = next(r for r in rows if r["tag"] == "base" and r["feature"] == "CCL26")
    assert a["observed"] == 2 and a["gene"] == 4 and a["expected"] == pytest.approx(0.4)
    assert a["rna"] == 100 and a["all_cells"] == 2


def test_held_donor_and_outcome_gene_exclusion():
    genes = pd.Index(["test", "other", "SELE"])

    def model(value):
        sel = [{"sid": j, "donor": f"p{j}", "reason": "eligible" if j < 3 else "hold"} for j in range(4)]
        pool = {
            (j, k): (1, np.array([value if j in (0, 3) else j + 1, 8, value]))
            for j in range(4)
            for k in relabel.LABELS
        }
        return relabel.model(sel, pool, genes)

    a, keep = model(1)
    b, _ = model(100)
    assert keep.tolist() == [True, True, False] and set(a) == {"p0", "p1", "p2"}
    np.testing.assert_allclose(a["p0"], b["p0"])
    assert not np.allclose(a["p1"], b["p1"])
    assert set(groups.INDIVIDUAL).issubset(relabel.OMIT)


def test_review_eligibility_is_separate():
    p = lock.verify()
    assert len(p["locked_checks"]) == 5
    assert p["statistics"]["direction"] == [1, 1, 1, 1, -1]
    assert set(p["labels"]["pooled"]).isdisjoint(p["labels"]["blood_gate"])
