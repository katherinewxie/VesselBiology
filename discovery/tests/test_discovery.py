"""Small counterexamples for wall ownership, support, denominators and uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from discovery import (
    adhesion,
    contrasts,
    core,
    focal,
    gallery,
    molecules,
    ordering,
    posthoc,
    space,
    stats,
)


def flags(*items):
    return np.array(items, dtype=bool)


def test_overlap_requires_shared_strata_and_uses_both_counts():
    key = stats.codes(["A", "A", "A", "B", "B", "B", "B", "C"], [1] * 8)
    left = flags(1, 1, 0, 1, 0, 0, 0, 1)
    value = stats.match(left, ~left, [1, 0, 0, 1, 1, 0, 0, 0], key)
    assert value["eligible"] == 8 and value["used1"] == 3 and value["used0"] == 4
    assert value["strata"] == 2
    assert value["weight"] == pytest.approx(2 / 3 + 3 / 4)
    assert value["left"] == pytest.approx((1 / 3 + 3 / 4) / (2 / 3 + 3 / 4))
    assert value["right"] == pytest.approx((1 / 4) / (2 / 3 + 3 / 4))
    assert posthoc.support(left, ~left, key).tolist() == [True] * 7 + [False]


def test_disjoint_support_and_zero_counts():
    a = flags(1, 1, 0, 0)
    assert stats.match(a, ~a, [0] * 4, [0, 0, 1, 1])["delta"] is None
    assert stats.match(a, ~a, [0] * 4, [0] * 4)["delta"] == 0
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        stats.match(a, a, [0] * 4, [0] * 4)


def test_explicit_boundaries_and_unlabeled_fibroblast():
    t = pd.DataFrame(
        {
            "distance_um": [0.0, 5.0, 20.0, 40.0, 40.5, 80.0, 80.01],
            "x_um": 2.0,
            "y_um": 3.0,
            "depth": 1,
            "support_component": 1,
            "t_cell": flags(0, 1, 1, 1, 0, 0, 0),
            "pool": True,
            "immune": True,
            "matched": True,
            "macrophage": False,
            "frc": False,
            "mast": False,
            "fibroblast": False,
            "rna_fibroblast": True,
            "ccl": False,
            "dendritic": False,
            "q20": 50,
            "CD3G": 0,
            "CD3E": 0,
            "rna_t": False,
            "pericyte": False,
        }
    )
    t.loc[4, ["pool", "immune", "matched"]] = False
    t.loc[4, "ccl"] = True
    base = contrasts.radial(t)
    assert base["radial_t_if"]["used1"] == 2
    assert base["radial_t_if"]["used0"] == 1
    assert base["radial_t_if"]["delta"] == 1
    assert base["radial_ccl19_rna"]["delta"] == -0.5
    assert contrasts.radial(t, "gap")["radial_t_if"]["used1"] == 1


def test_same_profile_neighbors_inclusive_and_no_self():
    t = pd.DataFrame(
        {
            "x_um": [0.0, 30.0, 31.0, 0.0],
            "y_um": [0.0] * 4,
            "profile_id": ["a", "a", "a", "b"],
            "t_cell": flags(1, 0, 0, 1),
        }
    )
    assert contrasts.t_neighbor(t).tolist() == [False, True, False, False]


def test_averaging_sections_before_donors_and_weak_support():
    raw = [("A", 0.1, 10), ("A", 0.9, 1000), ("B", 0.9, 5), ("C", 0.7, 4)]
    values = [
        {
            "section": i,
            "donor": d,
            "scan": "S",
            "left": x,
            "right": 0.0,
            "delta": x,
            "weight": w,
            "used1": w,
            "used0": w,
            "eligible": 2 * w,
            "strata": 1,
        }
        for i, (d, x, w) in enumerate(raw)
    ]
    q = stats.summarize(values)
    assert q["n"] == 2 and q["sections"] == 3 and q["mean"] == pytest.approx(0.7)
    assert q["loo"] == pytest.approx([0.5, 0.9])
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        stats.summarize(values + [values[1]])


def test_sign_limits_ties_and_reserved_family_slot():
    r = stats.donor_stats([1.0] * 8 + [0.0, 1.0e-16])
    assert r["sign"] == 2 / 256 and r["ties"] == 2
    p = stats.adjust({"a": 0.01, "b": 0.01, "c": 0.04, "d": None})
    assert p["a"] == p["b"] == {"bh": 0.02, "holm": 0.04}
    assert p["c"]["holm"] == pytest.approx(0.08)
    assert p["d"] == {"bh": None, "holm": None}


def test_source_order_and_typed_profiles():
    cells = pd.DataFrame({"cell_id": ["b", "a", "c", "d", "e"], "call": "blood"})
    orig = pd.DataFrame({"source_cell_ids": [["a", "b"], ["c", "d"], ["e"]]})
    ids = ["p", "q", "r"]
    pairs = space.source_pairs(cells, orig, ids)
    assert pairs.cell_id.tolist() == [1, 0, 2, 3, 4]
    labels = pd.DataFrame(
        {
            "cell_id": range(5),
            "q20": [20, 40, 30, 50, 10],
            "annotation": ["VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap", "VE3_Ven", "VE4_Cap"],
            "blood": True,
            "SELE": [0, 1, 0, 0, 0],
            "SELP": 0,
            "ICAM1": [0, 0, 1, 0, 0],
        }
    )
    tab = core.profile_covariates(pd.DataFrame({"profile_id": ids}), pairs, labels)
    assert tab.type.tolist() == [3, 0, 4]
    assert tab.adhesion.tolist() == [1, 1, 0]
    assert tab.src_depth.tolist() == [30, 40, 10]
    cells.loc[2, "call"] = "other"
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        space.source_pairs(cells, orig, ids)


def test_profile_matching_is_unique_and_does_not_reuse_the_nearest_control():
    p = pd.DataFrame(
        {
            "x_um": [0.0, 200.0, 105.0, -275.0, -1.0],
            "y_um": 0.0,
            "n_src": 1,
            "area_um2": 500.0,
            "length_um": 55.0,
            "src_depth": [100.0, 100.0, 100.0, 120.0, 100.0],
            "far_area": 600.0,
            "type": 3,
            "support_component": [1, 1, 1, 1, 2],
            "adhesion": [1, 1, 0, 0, 0],
        }
    )
    a, b, _ = posthoc.profile_pairs(p)
    assert set(zip(a.index, b.index, strict=True)) == {(0, 3), (1, 2)}
    u, v, _ = adhesion.indices(p, p.adhesion.gt(0), "original")
    assert set(zip(u, v, strict=True)) == {(0, 3), (1, 2)}
    u, v, _ = adhesion.indices(p, p.adhesion.gt(0), "balanced")
    assert len(u) == 1 and v.tolist() == [2]
    p.loc[2, "far_area"] = 499.0
    assert not len(adhesion.indices(p, p.adhesion.gt(0), "both_shells")[0])


def test_molecular_fraction_uses_molecules_not_occupied_pixels():
    key = np.array([1, 1, 1, 2])
    a = flags(1, 1, 0, 1)
    z = np.array([[9, 1, 20, 40], [0, 1, 1, 35], [3, 0, 2, 0]])
    r = molecules.matched(key, a, ~a, z)
    assert r["CCL19"]["left"] == pytest.approx(0.1)
    assert r["CCL19"]["delta"] == pytest.approx(0.05)
    assert r["CCL19"]["weight"] == pytest.approx(20 / 3)
    assert r["CD3"]["delta"] == pytest.approx(0.2)


def test_concentration_reranks_and_includes_empty_profiles():
    t = pd.DataFrame(
        {
            "t_cell": flags(*([1, 0] * 5)),
            "immune": True,
            "support_component": 1,
            "depth": 0,
            "x_um": np.arange(10),
            "y_um": 0,
            "distance_um": 5.0,
            "profile_id": np.arange(10),
        }
    )
    data = pd.DataFrame({"profile_id": np.arange(15)})
    # Every label allocation has five ones and ten zeros, so top three hold 60 percent.
    obs = focal.measure(t, data, "t_immune", "base", 31, 7)
    assert obs["top"] == 3 and obs["profiles"] == 15
    assert obs["left"] == pytest.approx(0.6)
    assert obs["right"] == pytest.approx(0.6)
    assert obs["delta"] == pytest.approx(0.0)


def test_gallery_excludes_an_overlapping_enriched_candidate():
    options = [
        {"i": 0, "k": i, "x": x, "y": 0, "area": 0.8, "n": n, "pairs": pairs, "t": 4}
        for i, (x, n, pairs) in enumerate([(0, 50, 3), (30, 40, 100), (224, 70, 4)])
    ]
    first, second = gallery.choose(options)
    assert first["k"] == 0 and second["k"] == 2


def test_depth_probability_ties_and_stratum_weight():
    d = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 1.0, 100.0])
    name = np.array(["a", "a", "a", "a", "b", "b", "c"])
    first = flags(1, 1, 0, 0, 1, 0, 1)
    q = ordering.ordered(d, name, first, ~first, audit=True)
    assert q["profiles"] == 2 and q["used1"] == 3
    assert q["probability"] == pytest.approx((3.5 / 4) / 1.5)
    assert q["difference"] == pytest.approx((-1 + 1.5) / 1.5)
    qq = ordering.ordered(d, name, first, ~first, audit=True, equal=True)
    assert qq["probability"] == pytest.approx(0.875 / 2)
    r = ordering.ordered(d, name, first, ~first, added=np.arange(len(d)))
    assert r["probability"] is None
    assert ordering.ordered(d, name, ~first, first)["probability"] == pytest.approx(1 - q["probability"])


def test_exact_split_of_ccl19_contrast():
    t = pd.DataFrame(
        {
            "profile_id": 1,
            "depth": 1,
            "nonccl": 1,
            "support_component": 1,
            "distance_um": [10.0, 10.0, 15.0, 50.0, 60.0, 65.0],
            "frc": flags(1, 1, 0, 1, 0, 0),
            "fibroblast": True,
            "rna_fibroblast": True,
            "ccl": flags(1, 1, 0, 0, 1, 0),
            "x_um": 1.0,
            "y_um": 1.0,
        }
    )
    parts = ordering.components(t)
    for values in parts.values():
        assert values["total"]["delta"] == pytest.approx(1 / 3)
        assert values["f3"]["delta"] == pytest.approx(2 / 3)
        assert values["other"]["delta"] == pytest.approx(-1 / 3)


def test_q20_positions_outside_integer_range_are_rejected_before_cast(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "example.parquet"
    xs = [11.9, 9.999, 10.0, 12.0, 1.0e34, np.nan, -1.0e34, 10.25]
    batch = pa.table(
        {
            "is_gene": [True] * len(xs),
            "qv": [20] * (len(xs) - 1) + [19],
            "feature_name": ["CCL19"] * len(xs),
            "x_location": xs,
            "y_location": [12.0] * len(xs),
        }
    )
    pq.write_table(batch, path)
    with np.errstate(invalid="raise", over="raise"):
        values, loaded, inside = molecules.counts(path, (1, 2), (10.0, 12.0), np.ones((1, 2), bool))
    assert (loaded, inside) == (7, 2)
    np.testing.assert_array_equal(values, [[1, 1], [1, 1], [0, 0]])
