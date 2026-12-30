"""Analytical contracts for library comparisons, selection and field resampling."""

from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control, spearmanr

from . import (
    base,
    geography,
    multiplex,
    nearness,
    paired_test,
    regional,
    skin,
    spatial,
    synthesis,
    transfer_test,
)


def test_rare_depth_probability_and_unsupported():
    z = skin.rarefied([3, 4, 5, 7, 7], [2, 0, 5, 1, 2], depth=4)
    assert np.isnan(z[0])
    np.testing.assert_allclose(z[1:], [0, 1, 4 / 7, 1 - comb(5, 4) / comb(7, 4)])
    with pytest.raises(ValueError, match="counts"):
        skin.rarefied(12, 13)


def test_multiplicity_and_zero_denominator():
    values = [0.1, 0, 1, 0.0025, 0.1, 0.5]
    np.testing.assert_allclose(base.bh(values), false_discovery_control(values))
    assert np.isnan(base.div(0, 0))
    with pytest.raises(ValueError):
        base.bh([0.35, np.nan, 0.18])


def test_early_library_permutations_include_ties():
    a = np.array([1, 2, 3, 7, 5])
    b = np.array([6, 1, 4, 4, 2, 3])
    z = skin.randomization(np.column_stack((np.r_[a, b], np.ones(11))))

    def split(v, k):
        return [
            v[np.isin(np.arange(len(v)), ix)].mean() - v[~np.isin(np.arange(len(v)), ix)].mean()
            for ix in combinations(range(len(v)), k)
        ]

    obs = ((a[2:].mean() - a[:2].mean()) + (b[3:].mean() - b[:3].mean())) / 2
    null = [(l + r) / 2 for l, r in product(split(a, 3), split(b, 3))]
    assert len(null) == 200 and z["combined"][0] == pytest.approx(obs)
    assert z["p"][1] == 1 and z["p"][0] == pytest.approx(np.mean(np.abs(null) >= abs(obs) - 1e-8))


def test_paired_test_is_mouse_based():
    check = paired_test.signs([1, 2, 1, 3, 4])
    assert check["permutations"] == 32 and check["p"] == 0.0625
    assert paired_test.signs([1, 2, 1, 3, 4, 1])["p"] == 0.03125
    assert paired_test.signs([0, 0, 0])["p"] == 1
    with pytest.raises(ValueError):
        paired_test.signs([1, np.nan])


def test_joint_count_matches_direct_product():
    a = synthesis.unpaired(
        np.array([[1, 2, 1], [2, 0, 1], [3, 0, 1], [5, -1, 1], [8, 1, 1]]), [0, 0, 1, 1, 1]
    )
    b = synthesis.paired(np.array([[1, 0, 2], [0, 2, -1], [-1, 1, -1]]))
    count, n = synthesis.joint_tail(a, b)
    ref = np.array([x + y for x, y in product(a[1], b[1])])
    assert len(ref) == n == 80 and count[-1] == 80
    np.testing.assert_array_equal(count, (np.abs(ref) >= np.abs(a[0] + b[0]) - 1e-9).sum(axis=0))
    with pytest.raises(ValueError):
        synthesis.logratios(pd.DataFrame({"Cdc42": [1], "Rhoj": [0], "Rhoq": [1]}))


def test_wall_matching_balances_only_overlapping_strata():
    k = np.array([1, 2, 2, 2, 3, 3, 4, 5])
    a = np.array([1, 1, 1, 0, 0, 1, 0, 0], bool)
    b = ~a
    b[-1] = False
    idx, w, n = nearness.match(a, b, {"depth": k}, "depth")
    assert n == 2 and set(idx) == {1, 2, 3, 4, 5}
    np.testing.assert_allclose(
        np.bincount(k[idx], weights=w * (a[idx].astype(int) - b[idx].astype(int))), 0, atol=1e-9
    )
    with pytest.raises(ValueError, match="Poor match"):
        nearness.match(a, b, {"id": np.arange(len(k))}, "id")


def test_disjoint_block_ranks_are_integer_repeat_spearman():
    x = np.array([2.0, 8.0, 2.0, 7.0, 1.0])
    y = np.array([6.0, 1.0, 2.0, 1.0, 5.0])
    weight = np.array([[1, 1, 1, 1, 1], [1, 0, 3, 0, 6], [3, 1, 0, 1, 0], [1, 0, 0, 0, 0]])
    ref = [spearmanr(np.repeat(x, w), np.repeat(y, w)).statistic for w in weight[:-1]]
    val = regional.resample_corr(x, y, weight)
    np.testing.assert_allclose(val[:-1], ref)
    assert np.isnan(val[-1])


def test_spatial_tile_edges_and_large_integer_sums():
    c = pd.DataFrame({"x_um": [0, 99.99, 100, 199], "y_um": [0, 0, 0, 101]})
    codes = spatial.blocks(c, 100)
    levels, x = spatial.group_reduce(codes, np.array([[50000], [30000], [5], [6]], dtype=np.uint16))
    np.testing.assert_array_equal(levels, [0, 1, 1001])
    np.testing.assert_array_equal(x.ravel(), [80000, 5, 6])


def test_score_never_turns_missing_transcripts_into_zeros():
    projection = pd.DataFrame({"arm": ["high"] * 3 + ["low"] * 2, "gene": ["x", "y", "z", "p", "q"]})
    x = pd.DataFrame({"x": [1, 2], "p": [1, 1], "Cdc42": [3, 4], "Acp5": [3, 4], "Egln3": [4, 5]})
    s, _ = transfer_test.score(x, projection)
    assert s[["local", "wound", "Rhoq"]].isna().all().all()
    x["z"] = [2, 4]
    s, _ = transfer_test.score(x, projection)
    np.testing.assert_allclose(s.local, [0.5, 2])


def test_tag_assignment_and_marker_rule_are_target_blind():
    tags = np.array(
        [[18, 1, 0, 0, 1], [0, 5, 0, 0, 0], [4, 9, 0, 8, 1], [0, 0, 0, 0, 55], [20, 4, 2, 0, 0]]
    )
    main = multiplex.calls(tags)
    np.testing.assert_array_equal(main["dominant"], [0, -1, -1, 4, 0])
    np.testing.assert_array_equal(main["strict"], [0, -1, -1, 4, -1])
    col = sorted(set(multiplex.GENES + multiplex.EC + " ".join(multiplex.MARKERS.values()).split()))
    x = pd.DataFrame(0, index=range(4), columns=col)
    x.loc[:1, ["Etv1", "Pax3"]] = 2
    x.loc[1, "Lyz2"] = 1
    x.loc[2, ["Lyz2", "Tyrobp", "C1qa"]] = 3
    x.loc[3, ["Cdh5", "Kdr"]] = 3
    label, pure = multiplex.gate(x)
    np.testing.assert_array_equal(label, ["tumor", "tumor", "myeloid", "endothelial"])
    np.testing.assert_array_equal(pure, [True, False, False, False])
    x[base.TARGETS] = 999
    np.testing.assert_array_equal(multiplex.gate(x)[0], label)


def test_spatial_followup_rejects_an_incomplete_ratio():
    entries = {k: 1 for k in " ".join(geography.PANELS.values()).split()}
    p = geography.profile(pd.Series(entries | {"Rhoq": 0, "Cdc42": 1, "Rhoj": 2}))
    assert np.isnan(p["Rhoq/Rhoj"]) and p["Rhoj/Cdc42"] == 2
    with pytest.raises(ValueError, match="ambiguous"):
        geography.profile(pd.Series(entries | {"Rhoj": 3, "Cdc42": 4}))


def test_overlap_harmonic_background_and_dropped_denominators():
    from .myeloid_context import standardize

    bg = np.array([10, 10, 10, 30, 30, 60])
    obs = np.array([[1, 0], [2, 0], [2, 0], [0, 3], [1, 0], [0, 9]])
    pos = np.array([True, False, False, True, False, True])
    rates, raw, n = standardize(bg, obs, pos, ~pos, 5)
    assert n == 2
    w = np.array([1 / (1 / 10 + 1 / 20), 1 / (2 / 30)])
    np.testing.assert_allclose(
        rates,
        1e6 * np.average(np.array([[[0.1, 0], [0.2, 0]], [[0, 0.1], [1 / 30, 0]]]), weights=w, axis=0),
    )
    np.testing.assert_array_equal(raw, [[2, 40, 1, 3, 1, 1], [3, 50, 5, 0, 3, 0]])
    rates, raw, n = standardize(bg, obs, pos, ~pos & False, 5)
    assert n == 0 and np.isnan(rates).all() and raw.sum() == 0
    with pytest.raises(ValueError, match="support"):
        standardize(bg, obs, pos, pos, 5)


def test_myeloid_sign_only_for_six_supported_prespecified_libraries():
    from .myeloid_context import summarize

    data = pd.DataFrame(
        {
            "source": "GSE208205",
            "rule": "main",
            "contrast": "Ccr2",
            "gene": "Rhoq",
            "eligible": True,
            "delta": np.arange(1, 7),
            "fold": 1.2,
        }
    )
    assert summarize(data).p.item() == 2 / 64
    assert summarize(data.iloc[:-1]).p.isna().all()
    assert summarize(data.assign(gene="Rhoj")).p.isna().all()
    data.loc[0, "delta"] = 0
    assert summarize(data).p.isna().all()


def test_rate_composition_and_target_changes_are_separate():
    from .myeloid_mix import parts

    total = np.array([[[40, 60]], [[80, 20]]])
    # A pure change in the mixture for gene one, a common per-class change for gene two.
    observed = np.array([[[[8, 4], [6, 6]]], [[[16, 16], [2, 4]]]])
    _, _, within, composition, change = parts(total, observed)
    np.testing.assert_allclose(change, [[400, 1000]])
    np.testing.assert_allclose(within.sum(axis=1), [[0, 1000]])
    np.testing.assert_allclose(composition.sum(axis=1), [[400, 0]], atol=1e-9)
    reversed_ = parts(total[::-1], observed[::-1])
    for k, expected in zip(reversed_[2:], [within, composition, change], strict=True):
        np.testing.assert_allclose(k, -expected)


def test_four_gene_readout_requires_all_four_genes():
    from . import notch, notch_cells

    v = pd.Series({"Hes1": 7, "Hey1": 3, "Hey2": 0, "Nrarp": 2})
    assert notch.measurements(v).response == 12
    for k in notch_cells.PANEL:
        result = notch.measurements(v.drop(k))
        assert pd.isna(result.response)
    r = notch.contrast(np.array([2, 7]), np.array([0, 3]))
    np.testing.assert_allclose(r[1], 2 / np.sqrt(24))
    np.testing.assert_allclose(r[2:], [1 / np.sqrt(24), 4 / np.sqrt(24)])
    assert np.isnan(notch.contrast(np.array([2, 7]), np.array([np.nan, 3]))).all()


def test_xenograft_endothelial_labels_ignore_endpoints_and_require_support():
    from . import notch_cells as nc

    x = pd.DataFrame(0, index=range(8), columns=nc.KEEP)
    x[["Kdr", "Pecam1"]] = 2
    x.loc[[1, 2, 3, 4, 5, 6, 7], "Egfl7"] = 1
    x.loc[2, "Lyz2"] = 2
    x.loc[3, ["Col1a1", "Col1a2"]] = 3
    x.loc[4, "Kdr"] = 0
    x.loc[4, "Egfl7"] = 0
    x.loc[4, "Esam"] = 2
    size = np.array([700, 700, 700, 700, 700, 700, 250, 190])
    lib = np.full(len(x), 1000)
    mt = np.zeros(len(x), int)
    mt[5] = 151
    qc, a = nc.gates(x, lib, size, mt)
    np.testing.assert_array_equal(np.where(qc)[0], [0, 1, 2, 3, 4, 6])
    np.testing.assert_array_equal(np.where(a["main"])[0], [0, 1, 6])
    np.testing.assert_array_equal(np.where(a["permissive"])[0], [0, 1, 2, 3, 6])
    np.testing.assert_array_equal(np.where(a["strict"])[0], [1])
    x[nc.ALL] = 4
    b = nc.gates(x, lib, size, mt)[1]
    for k in nc.RULES:
        np.testing.assert_array_equal(a[k], b[k])
