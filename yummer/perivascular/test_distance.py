"""Small exact examples for geometry, distance contrasts and spatial controls."""

from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from reporting.perivascular import unpack
from yummer.perivascular import (
    atlas,
    base,
    contacts,
    context,
    contrast,
    geometry,
    matching,
    public_panel,
    selection,
    size,
    thin,
    verify,
)


def test_band_edges_and_pixel_address():
    p = np.array([0, 24.999, 25, 25.001, 50, 50.001, 100, 101])
    assert base.bands(p).tolist() == [0, 0, 0, 1, 1, 2, 2, 3]
    assert base.fields([99.99, 100, 512.8], [0, 90, 101], 100).tolist() == [0, 1, 1005]
    assert base.fields([99, 100], [100, 99], 200, 100).tolist() == [1000, 1]
    with pytest.raises(ValueError, match="Field range"):
        base.fields([-0.01], [3])


def test_padding_boundaries_and_blood_priority():
    tissue = np.ones((6, 9), bool)
    tissue[-1, -1] = False
    region = tissue.copy()
    region[:, 4:8] = False
    region[4:, 8:] = False
    ids = np.zeros_like(tissue, int)
    ids[1, 2] = 1
    ids[0, 0] = 2
    ids[1, 6] = 2
    ids[4, 0] = 1
    distances = np.full(ids.shape, 200.0)
    distances[0, 8] = 39.0
    sizes = np.array([0, 1, 3])
    z = geometry.preview(tissue, region, ids, sizes, distances)
    assert np.array_equal(z, [[7, 1, 4], [6, 1, 1]])
    assert geometry.by_band(np.array([0, 0, 0, 2]), np.array([3, 3, 0, 1]), 3).tolist() == [
        [1, 0, 0, 2],
        [0, 0, 0, 0],
        [0, 1, 0, 0],
    ]


def test_multiple_profiles_take_largest_then_last_and_require_inside():
    ids = np.zeros((4, 12), int)
    ids[0] = [1, 2, 3, 1, 3, 1, 4, 4, 1, 2, 2, 1]
    frame = pd.DataFrame(
        {
            "n_cells": [2, 4, 4, 12],
            "inside": [True, True, True, False],
            "mural": [1, 0, 0, 1],
            "Aplnr": [0, 1, 0, 1],
            "CXCL": [0, 0, 1, 1],
            "Angpt2": [1, 0, 1, 0],
        }
    )
    observed, hist = atlas.encoded_labels(ids, frame, np.ones_like(ids, bool), np.full((1, 3), 7))
    import base64

    assert list(base64.b64decode(observed)) == [1 + 8 + 16, 0, 1 + 4]
    assert hist == [2, 0, 1, 1, 1]


def test_rle_consistency_at_32_pixel_limit():
    z = np.repeat(np.arange(8, dtype="u1"), [1, 2, 31, 32, 33, 63, 64, 65])
    import base64

    plane = {
        "width": len(z),
        "height": 1,
        "hist": np.bincount(z).tolist(),
        "rle": atlas.runs(z),
        "states": base64.b64encode(bytes([23]) * 65).decode(),
        "counts": [65, 65, 65, 0, 65],
    }
    unpacked, tags = unpack(plane)
    assert np.array_equal(unpacked, z) and np.all(tags == 23)
    with pytest.raises(ValueError, match="Pixel stream"):
        unpack(dict(plane, counts=[65] * 5))
    with pytest.raises(ValueError, match="3-bit"):
        atlas.runs(np.array([8], dtype="u1"))


def test_no_self_or_double_count_in_neighbor_ring():
    points = np.array([[0, 0], [0, 0], [0, 20], [0, 21], [0, 60], [0, 60.01]])
    a = context.annulus(points, 20, 60)
    assert a[0].indices.tolist() == [3, 4]
    assert a[1].indices.tolist() == [3, 4]
    assert np.all(a.diagonal() == 0) and np.all(a.data == 1) and (a != a.T).nnz == 0


def test_thinning_target_uses_density_and_size():
    counts = np.array([[10, 20, 15, 0], [4, 40, 10, 23]])
    target = thin.common(counts, [2, 4])
    assert target.tolist() == [[2, 20, 5, 0], [4, 40, 10, 0]]
    assert np.all(target <= counts)


def test_two_equal_band_rates_different_marginal_mix():
    den = np.array([[[10, 20, 30, 40]], [[40, 30, 20, 10]]])
    nums = den * np.array([1, 0.5, 0.2, 0])
    mean, within, mix = contrast.standardize(nums, den, np.array([100]))
    assert np.allclose(mean[:, 0], [26, 59])
    assert np.allclose(within, 42.5) and mix[0] == pytest.approx(33)
    reverse = contrast.standardize(nums[::-1], den[::-1], np.array([100]))
    assert reverse[2][0] == pytest.approx(-33)


def test_omission_uses_ratio_of_sums_and_preserves_bands():
    ledger = pd.DataFrame(
        [(i, b, 10 * i + 1, i + 2) for i in (0, 1, 2, 6) for b in base.BANDS],
        columns=["field", "band", "y", "n"],
    )
    arr = contrast.aggregate(ledger, ["y", "n"], 2, 0)
    assert arr.shape == (3, 2, 4) and np.array_equal(arr[0, :, 0], [12, 5])
    u, v, point, omit, draws = contrast.resample(
        np.array([0]), np.array([1]), arr, np.ones(1), np.random.default_rng(12)
    )
    assert np.allclose(point, 94 / 17)
    assert np.allclose(omit[:, 0, 0], [82 / 12, 73 / 13, 33 / 9])
    assert np.allclose(u / v, point) and draws.shape[0] == 3000
    assert np.min(draws) >= 12 / 5 and np.max(draws) <= 61 / 8


def test_match_weight_denominator_and_refit():
    ix = np.array([0, 0, 0, 1, 1, 2])
    first = np.array([1, 1, 0, 1, 0, 1], bool)
    by = np.array([0, 0, 0, 2, 2, 4])
    vals = np.array([1, 0, 1, 0, 1, 200])[:, None]
    exposure = np.array([1, 3, 5, 1, 2, 10])[:, None]
    obs, a, b = matching.by_stratum([ix], first, vals, exposure, by)
    assert obs["used"].tolist() == [True] * 5 + [False]
    assert np.allclose(obs["weight"], [2 / 3, 1 / 2])
    result, draws = matching.summarize(obs, a, b, seed=441, reps=200)
    assert result["delta"][0] == pytest.approx(((1 / 4 - 1 / 5) * 4 - 0.5 * 3) / 7)
    assert result["drop_min"][0] == pytest.approx(-0.5)
    assert result["drop_max"][0] == pytest.approx(0.05)
    assert np.allclose([draws.min(), draws.max()], [-0.5, 0.05])
    assert matching.overlap([np.arange(6)], first) is None
    with pytest.raises(ValueError, match="boundary"):
        matching.overlap([ix], first, np.arange(6))


def test_support_selection_vs_balance():
    main = np.zeros(7, dtype=int)
    first = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    extra = np.array([0, 0, 1, 0, 1, 1, 2])
    y = np.array([0, 0, 1, 0, 1, 1, 0])[:, None]
    a = selection.separate(main, first, y, extra)
    assert a["baseline"]["delta"][0] == pytest.approx(1 / 3 - 1 / 2)
    assert a["retained"]["delta"][0] == a["mass"]["delta"][0] == pytest.approx(-1 / 3)
    assert a["balanced"]["delta"][0] == pytest.approx(0)
    assert [a[key]["n0"] for key in a] == [4, 3, 3, 3]
    # Losing the only shared cell with marker 1 changes eligible support again.
    omit = selection.separate(main, first, y, extra, np.arange(7) != 2)
    assert omit["balanced"]["n0"] == 1 and omit["balanced"]["n1"] == 2


def test_multi_site_neighbor_reference_by_exhaustive_permutation():
    # A second site shares two partners with the first. The fourth has none.
    group = np.array([0, 0, 0, 1, 1, 1, 1])
    flags = np.array([5, 10, 16, 5, 2, 10, 0], dtype="u1")
    i, j = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 1, 3, 1, 3, 6])
    pop = np.arange(len(group))
    truth = contacts.expected(np.arange(4), i, j, group, pop, flags)
    samples = []
    for t, u in product(permutations(range(3)), permutations(range(3, 7))):
        labels = flags[list(t + u)]
        encoded = np.zeros(4, dtype="u1")
        for source, target in zip(i, j, strict=True):
            encoded[source] |= labels[target]
        assert np.array_equal(contacts.neighbor_masks(4, i, j, labels), encoded)
        samples.append(contacts.onsets(encoded))
    assert np.allclose(np.mean(samples, axis=0), truth, atol=1e-12)
    # Every simulated assignment is a permutation of the original complete vector.
    draws = contacts.randomized(pop, pop, group, flags, np.random.default_rng(31), 5000)
    for k in (0, 1):
        assert np.all(np.sort(draws[group == k], axis=0) == np.sort(flags[group == k])[:, None])
    simulated = np.asarray(contacts.onsets(contacts.neighbor_masks(4, i, j, draws)))
    assert np.allclose(simulated.mean(-1), truth, atol=0.03)
    assert np.all(~simulated[0, 1] | simulated[0, 0])


def test_native_edges_filter_both_ends_and_count_each_side():
    i, j, degree = contacts.touched(
        np.array([0, 0, 1, 1]),
        np.array([1, 2, 2, 3]),
        np.array([4, 5, 11, 10]),
        np.array([1, 1, 1, 0], bool),
        5,
    )
    assert list(zip(i, j, strict=True)) == [(0, 2), (1, 2), (2, 0), (2, 1)]
    assert degree.tolist() == [1, 1, 2, 0]


def test_harmonized_endothelial_rule_and_stricter_exclusions():
    genes = pd.Index(sorted({gene for genes in public_panel.PANELS.values() for gene in genes.split()}))
    profiles = [
        "Pecam1 Pecam1 Pecam1",
        "Pecam1 Kdr Kdr",
        "Pecam1 Kdr Tek",
        "Kdr Tek Flt1",
        "Pecam1 Kdr Tek Prox1",
        "Cdh5 Tek Kdr Flt4 Pdpn",
        "Cd3d Cd3e Lck Cd8a",
        "Pecam1 Kdr Tek Ptprc Adgre1 Cd68",
        "Cdh5 Tek Kdr Flt4",
        "Col1a1 Col1a2 Col14a1",
    ]
    counts = np.zeros((len(profiles), len(genes)), int)
    for i, profile in enumerate(profiles):
        np.add.at(counts[i], genes.get_indexer(profile.split()), 1)
    calls, total = public_panel.get_counts(sparse.csr_matrix(counts), genes)
    assert np.array_equal(total, counts.sum(1))
    a = public_panel.group_calls(calls, False)
    b = public_panel.group_calls(calls, True)
    assert np.where(a["ec"])[0].tolist() == [1, 2, 4, 5, 7, 8]
    assert np.where(b["ec"])[0].tolist() == [2, 8]
    assert np.where(b["CD8_T"])[0].tolist() == [6]
    assert not np.any(b["non_immune"][[6, 7, 9]])


def test_public_reference_within_slide_is_only_one_large_region():
    info = size.differences([3, 4, 2, 1, 1, 0, 2, 4, 8, 11])
    assert info["large"] == 2.5 and info["small"] == 1.5
    assert info["greater"] == 9 and info["same"] == 3
    assert info["within"] == 2 and info["on_slide"] == 2
    assert info["rs"] == 3 and info["ls"] == 1


def test_pin_merging_cannot_hide_replaced_sources():
    a = {"key": "A" * 64}
    verify.merge(a, {"key": "A" * 64}, {"filename": "B" * 64})
    with pytest.raises(ValueError, match="Inconsistent hashes"):
        verify.merge(a, {"key": "C" * 64})


def test_signed_replay_and_contrast_integrity():
    if not (base.RESULTS / "verification.json").exists():
        pytest.skip("Needs the private result files")
    report = verify.integrity()
    assert report["genes"] == 5006 and report["contrasts"] == 128
    assert report["local"] > report["contrasts"]
