"""Small deterministic checks of state and section statistics, independent of tissue caches."""

from math import comb, log2

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from gtpase_skin_tumor import robustness, states, stats, within


def test_abundance_matching_excludes_target_even_among_ties():
    levels = np.ones(501)
    idx = stats.abundance_neighbors(levels, 172)
    assert 172 not in idx and len(set(idx)) == 300
    np.testing.assert_array_equal(idx, np.delete(np.arange(301), 172))
    assert stats.abundance_neighbors([0.0, 1.0, 3.0, 1.0, 2.0], 3, 3).tolist() == [1, 0, 4]
    with pytest.raises(ValueError):
        stats.abundance_neighbors(levels, 1, 501)


def test_fixed_depth_and_tier_boundaries():
    t = pd.DataFrame({"total": [10, 10, 10], "Rhoj": [0, 2, 10]})
    assert stats.rare(t, "Rhoj", 4) == pytest.approx((2 - comb(8, 4) / comb(10, 4)) / 3)
    with pytest.raises(ValueError):
        stats.rare(t, "Rhoj", 11)
    assert stats.quality_tier(500, 10000) == "A"
    assert stats.quality_tier(500, 9999) == "B"
    assert stats.quality_tier(25, 500) == "B"
    assert stats.quality_tier(24, 20000) == "C"


def test_fixed_depth_matches_exact_counts_at_both_boundaries_and_for_rare_targets():
    n = np.arange(50, 507)
    group = pd.DataFrame({"total": n, "Cdc42": 0})
    assert stats.rare(group, "Cdc42") == 0.0
    group["Cdc42"] = n - 49
    assert stats.rare(group, "Cdc42") == 1.0
    group["Cdc42"] = n % 8
    exact = []
    for depth, count in zip(n, group.Cdc42, strict=True):
        denom = comb(depth, 50)
        exact.append((denom - comb(depth - count, 50)) / denom)
    assert stats.rare(group, "Cdc42") == pytest.approx(np.mean(exact), rel=1e-14)
    # A small positive probability cannot safely be evaluated as 1 minus a rounded ratio.
    sparse = pd.DataFrame({"total": [10**12], "Cdc42": [1]})
    assert stats.rare(sparse, "Cdc42") == pytest.approx(50e-12, rel=1e-14, abs=0)
    for invalid in (np.nan, -1, 0.1, 10**12 + 1):
        with pytest.raises(ValueError):
            stats.rare(sparse.assign(Cdc42=invalid), "Cdc42")


def test_parent_includes_state_and_cell_subset():
    result = states.inclusive_parent(3, 100, 20, 500)
    assert result["vs_type"] == pytest.approx(log2((3.5 / 100) / (20.5 / 500)))
    lo, hi = np.exp2([result[k] for k in ("vs_type_lo", "vs_type_hi")]) / 5
    np.testing.assert_allclose(beta.cdf([lo, hi], 3.5, 17.5), [0.025, 0.975], atol=1e-10)
    mean = beta(3.5, 17.5).expect(np.log2)
    variance = beta(3.5, 17.5).expect(lambda x: (np.log2(x) - mean) ** 2)
    assert result["vs_type_se"] == pytest.approx(variance**0.5, rel=1e-6)
    assert set(states.inclusive_parent(9, 10, 9, 10).values()) == {0.0}
    for n in (0, 9):
        z = states.inclusive_parent(n, 100, 9, 200)
        assert z["vs_type_lo"] < z["vs_type_hi"] and z["vs_type_se"] > 0
    assert np.isnan(states.inclusive_parent(0, 100, 0, 200)["vs_type_se"])
    with pytest.raises(ValueError):
        states.inclusive_parent(20, 100, 3, 500)


def fixture_cells():
    # Two supported shared programs and one label with coverage in only one section.
    rows = []
    for r, mult in zip(states.YUMMER, [2, 1]):
        for label, count, depth in [
            ("Cycling", 40, 150),
            ("Interferon", 50, 300),
            ("Unassigned", 60, 110),
            ("Scarce", 30 * mult, 100),
            ("Shallow", 45, 65),
        ]:
            for i in range(count):
                rows.append(
                    {
                        "region": r,
                        "type": "Tumor",
                        "state": label,
                        "total": depth,
                        "Rhoj": mult * (i % 3),
                        "Cdc42": int(i % 2 == 0),
                        "nuc_total": 0,
                        "nuc_Rhoj": 0,
                        "nuc_Cdc42": 0,
                    }
                )
        rows.append(dict(rows[-1], type="Endothelial", state="Other", Rhoj=60))
    return pd.DataFrame(rows)


def test_supported_state_filter_keeps_denominator_and_flags_qc():
    T = fixture_cells()
    r, s = states.YUMMER
    out = states.state_summary(T, "YUMMER", {r: "A", s: "C"})
    assert (out.qc_only == (out.region == s)).all()
    assert out.nuc_cpm.isna().all()
    assert set(out[out.region == r].state) - set(out[out.region == s].state) == {"Scarce"}
    assert "Shallow" not in set(out.state)
    assert len(out) == 14
    for row in out.itertuples():
        parent = T[(T.type == row.type) & (T.region == row.region)]
        assert row.parent_exposure == parent.total.sum()
        assert row.parent_n == parent[row.gene].sum()
        assert row.parent_cells == len(parent)
        assert row.exposure == parent[parent.state == row.state].total.sum()


def test_state_decomposition_is_complete_symmetric_and_count_weighted():
    T = fixture_cells()
    D = states.state_decomposition(T)
    assert not D.duplicated(["state", "gene"]).any()
    assert set(D.state) == {"Cycling", "Interferon", states.RESIDUAL}
    reversed_data = T.replace({"region": dict(zip(states.YUMMER, states.YUMMER[::-1]))})
    D2 = states.state_decomposition(reversed_data)
    np.testing.assert_allclose(D.total, D.composition + D.within, atol=1e-9)
    for col in ["composition", "within", "total"]:
        np.testing.assert_allclose(D[col], -D2[col], atol=1e-9)
    for g, group in D.groupby("gene"):
        expected = {}
        for arm, region in zip(["s", "r"], states.YUMMER):
            selected = T[(T.type == "Tumor") & (T.region == region)]
            expected[arm] = selected[g].sum() * 1e6 / selected.total.sum()
            assert group["rna_share_" + arm].sum() == pytest.approx(1.0)
            assert group["cells_" + arm].sum() == len(selected)
            assert group["exposure_" + arm].sum() == selected.total.sum()
            assert group["n_" + arm].sum() == selected[g].sum()
            assert group["rare_cells_" + arm].sum() == (105 if arm == "s" else 75)
            assert group["unassigned_cells_" + arm].sum() == 60
            assert group["parent_cells_" + arm].eq(len(selected)).all()
            assert group["parent_exposure_" + arm].eq(selected.total.sum()).all()
            assert group["parent_n_" + arm].eq(selected[g].sum()).all()
            np.testing.assert_allclose(group["parent_cpm_" + arm], expected[arm])
        assert group.total.sum() == pytest.approx(expected["r"] - expected["s"])
    with pytest.raises(ValueError):
        states.state_decomposition(T[T.region == states.YUMMER[0]])


def test_spatial_draws_with_zero_exposure_are_not_infinite():
    t = pd.DataFrame({"x": [0, 250], "y": [2500000, 0], "Rhoj": [1, 0], "total": [100, 100]})
    a, b = t.iloc[:1], t.iloc[1:]
    result = within.ratio_interval(a, b, "Rhoj")
    assert result["blocks"] == 2
    assert 0 < result["bootstrap_usable"] < stats.R
    assert np.isfinite(result["hi"]) and result["lo"] < 3 < result["hi"]
    assert result["ratio"] == pytest.approx(3.0)


def test_exact_rank_permutation_including_ties():
    assert within.rank_permutation([1, 2, 3], [3, 2, 1]) == pytest.approx((-1, 2 / 6, 6))
    assert within.rank_permutation([1, 2, 3], [3, 3, 1]) == pytest.approx((-np.sqrt(0.75), 4 / 6, 6))
    assert within.rank_permutation(range(7), range(7)) == pytest.approx((1, 2 / 5040, 5040))
    with pytest.raises(ValueError):
        within.rank_permutation([1, 2], [3, np.nan])


def test_nuclear_qc_and_mtx_totals(monkeypatch, tmp_path):
    import gzip

    s = fixture_cells().iloc[:10]
    obs = robustness.observation("all", "test", "Cdc42", s)
    assert obs["exposure"] == s.total.sum() and obs["nuc_exposure"] == 0
    assert np.isnan(obs["nuc_cpm"])
    dst = tmp_path / "cell_feature_matrix"
    dst.mkdir()
    monkeypatch.setattr(robustness, "folder", lambda _: tmp_path)
    with gzip.open(dst / "features.tsv.gz", "wt") as f:
        f.write("1\tRhoj\tGene Expression\n2\tCdc42\tGene Expression\n3\tcontrol\tGenomic Control\n")
    with gzip.open(dst / "matrix.mtx.gz", "wt") as f:
        f.write("%%MatrixMarket matrix coordinate integer general\n3 2 4\n1 1 4\n2 1 3\n3 1 5\n2 2 1\n")
    assert robustness.recount("sample") == {"region": "sample", "total": 8, "Rhoj": 4, "Cdc42": 4}
