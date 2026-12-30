"""Numerical checks on small arrays and audit checks on a locally generated release."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import binary_erosion

from arborst.common import readj, sha
from yummer.core import ROOT
from yummer.perivascular.endothelium.common import DEST, EXCLUDED, PROGRAMS, STATE, P
from yummer.perivascular.endothelium.extract import membership
from yummer.perivascular.endothelium.native import inside
from yummer.perivascular.endothelium.origin import detection
from yummer.perivascular.endothelium.reference import retina_signature
from yummer.perivascular.endothelium.rings import BINS, estimate
from yummer.perivascular.endothelium.robust import spatial_side, weights
from yummer.perivascular.endothelium.tables import design, divide, transform


def test_state_does_not_condition_on_identity():
    assert not (EXCLUDED & STATE)
    assert not set(P["missing"].split()) & STATE
    assert not set(PROGRAMS["IFN"]) & set(PROGRAMS["CXCL"])
    g = pd.Index(["a", "b", "c"])
    w = design(g, {"ab": ["a", "b"], "bc": ["b", "c"]})
    np.testing.assert_array_equal(transform(np.array([[1, 3, 5], [0, 0, 2]]), w), [[4, 8], [0, 2]])
    with pytest.raises(ValueError):
        design(g, {"invalid": ["a", "d"]})
    assert np.isnan(divide(1, 0))


def test_molecular_disk_checks_every_pixel_and_owner():
    image = np.zeros((18, 21), np.uint32)
    image[1:16, 1:16] = 1
    image[3:18, 10:21] = 2
    image[8, 7] = 0
    j, i = np.indices(image.shape)
    y, x = j.ravel(), i.ravel()
    radius = 3
    a, b = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = a * a + b * b <= radius * radius
    for desired in (1, 2):
        own, good = inside(image, x, y, np.full(len(x), desired), radius)
        np.testing.assert_array_equal(own, image.ravel() == desired)
        np.testing.assert_array_equal(good, binary_erosion(image == desired, disk).ravel())
    own, good = inside(image, np.array([-1, 3, 24]), np.array([0, -1, 3]), np.ones(3), radius)
    assert not own.any() and not good.any()


def test_profile_sources_must_be_unique_blood_calls():
    ids = pd.Index(["a", "b", "c", "d"])
    p = pd.DataFrame({"profile_id": [9, 11], "n_cells": [2, 1], "source_cell_ids": [["a", "c"], ["b"]]})
    blood = np.array([True, True, True, False])
    np.testing.assert_array_equal(membership(p, ids, blood), [2, 1, 2, 0])
    for invalid in ["a", "d", "unseen"]:
        p.at[1, "source_cell_ids"] = [invalid]
        with pytest.raises(ValueError, match="Source membership"):
            membership(p, ids, blood)


def test_exact_depth_matches_enumeration():
    x = np.array([[0, 1, 4, 5], [1, 4, 5, 2], [2, 2, 1, 7]])
    sizes = np.array([5, 6, 7])
    actual = detection(x, sizes, 3)
    for i, n in enumerate(sizes):
        outcomes = list(itertools.combinations(range(n), 3))
        for j, v in enumerate(x[i]):
            expected = np.mean([min(t) < v for t in outcomes])
            assert actual[i, j] == pytest.approx(expected)
    with pytest.raises(ValueError):
        detection(x, sizes, 7)


def test_common_mass_and_omission_ranges():
    a = np.array([[0], [0], [1], [1], [1], [2]])
    b = np.array([[0], [0], [0], [1], [1], [3]])
    (u, v), n, total = weights(a, b, minimum=2)
    assert n == 2 and total == 4
    assert u[:2].sum() == pytest.approx(0.5)
    assert v[:3].sum() == pytest.approx(0.5)
    assert u[-1] == v[-1] == 0
    with pytest.raises(ValueError):
        weights(a, b, minimum=3)
    xy = np.array([[1, 2], [101, 9], [199, 50], [321, 180], [500, 50], [640, 33]])
    depth = np.array([52, 19, 32, 70, 63, 18])
    vals = np.array([[4, 2], [7, 0], [2, 5], [6, 2], [8, 1], [9, 2]])
    info, sampled = spatial_side(xy, depth, vals, 200, np.random.default_rng(2401), 100)
    observed = []
    for dx, dy in itertools.product((0, 100), repeat=2):
        bins = (xy + [dx, dy]) // 200
        for pair in np.unique(bins, axis=0):
            keep = (bins != pair).any(axis=1)
            observed.append(1e4 * vals[keep].sum(0) / depth[keep].sum())
    assert info["deletions"] == len(observed)
    np.testing.assert_allclose(info["lo"], np.min(observed, axis=0))
    np.testing.assert_allclose(info["hi"], np.max(observed, axis=0))
    assert sampled.shape == (100, 2)


def test_common_support_is_distinct_from_reweighting():
    totals = np.zeros((2, np.prod(BINS), 6))
    # A small third stratum contributes only to the unconditional comparison.
    for i, (n, m, rr) in enumerate([(4, 8, 1), (8, 4, 3), (4, 1, 5)]):
        for j, size in enumerate((n, m)):
            totals[j, i] = size * np.array([1, 100, 7, 12, 400, rr])
    depth = estimate(totals, "depth")
    seen = estimate(totals, "overlap")
    match = estimate(totals, "match")
    assert seen["common"] == 12 and match["common"] == 8
    assert match["rr"][0] == pytest.approx(1)
    assert seen["rr"][0] != pytest.approx(1)
    assert seen["rr"][0] != pytest.approx(depth["rr"][0])


def test_retinal_reference_requires_coverage_and_specificity():
    labels = pd.Series(["tip"] * 6 + ["stalk"] * 4 + ["other"] * 3, index=list("abcdefghijklm"))
    data = np.array(
        [
            [3] * 6 + [1] * 4 + [0] * 3,
            [0] * 6 + [2] * 4 + [0] * 3,
            [2] * 6 + [0] * 4 + [2] * 3,
            [4] * 3 + [np.nan] * 3 + [1] * 4 + [0] * 3,
        ]
    )
    ans = retina_signature(pd.DataFrame(data, columns=labels.index, index=list("ABCD")), labels)
    assert ans["class"].tolist() == ["tip", "stalk", "other", "other"]
    assert ans.covered.tolist() == [True, True, True, False]


@pytest.mark.skipif(not (DEST / "verification.json").is_file(), reason="Private EC results absent")
def test_private_receipts_and_arithmetic():
    proof = readj(DEST / "verification.json")
    assert proof["status"] == "verified" and proof["study"] == P["study"]
    for key, digest in {**proof["inputs"], **proof["files"]}.items():
        assert sha(ROOT / key) == digest, key
    for key in proof["files"]:
        assert (ROOT / key).is_relative_to(DEST)
    s = readj(DEST / "summary.json")
    assert proof["checks"]["all_genes"] == 5006
    assert s["screen"]["ranked"] <= s["screen"]["supported_nonmarker"] < 5006
    for name in ["CXCL", "sprout"]:
        v = s["markers"][name]["base"]
        for side in ["s", "r"]:
            assert sum(s["markers"][k]["base"][side + "_n"] for k in PROGRAMS[name]) == v[side + "_n"]
            assert v[side + "_per10k"] == pytest.approx(1e4 * v[side + "_n"] / v[side + "_library"])
    for sample in ("S", "R"):
        r = s["samples"][sample]
        assert r["raw"]["nuclear_interior"] <= r["raw"]["interior"] <= r["raw"]["Q30"] <= r["raw"]["Q20"]
        assert r["gates"]["clean"] <= r["gates"]["held2"] <= r["gates"]["base"]
