"""Standalone tests for the module screen. No live result files are written."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

if __package__:
    from . import common, pathway_sets, pathways
else:
    import common
    import pathway_sets
    import pathways


def test_bh_restores_input_order_handles_ties_and_never_exceeds_one():
    data = pd.DataFrame(
        {"p": [0.96, 0.023, 0.001, 0.02, 0.99], "p_empirical": [0.3, 0.6, 0.3, 0.6, 0.6]},
        index=[6, 4, 1, 4, 8],
    )
    adjusted = pathways.bh(data)
    np.testing.assert_allclose(adjusted.padj, [0.99, 0.023 * 5 / 3, 0.005, 0.023 * 5 / 3, 0.99])
    np.testing.assert_allclose(adjusted.padj_empirical, 0.6)
    assert adjusted.index.equals(data.index)
    assert "padj" not in data
    assert pathways.bh(pd.DataFrame({"p": [1.0]})).padj.iloc[0] == 1


def test_draws_match_per_decile_without_repeats_or_either_focal_gene():
    decile = np.repeat(np.arange(10), 11)
    exclude = np.array([2, 25])
    mods = {
        "large": np.array([0, 1, 3, 4, 5, 6, 7, 8, 10, 13, 22, 23, 24, 51]),
        "small": np.array([5, 22, 23, 32, 101]),
    }
    first = pathways.matched_draws(mods, decile, exclude)
    # A worker can have processed any other group between these calls.
    pathways.matched_draws({"other": np.array([0, 1])}, decile, exclude)
    again = pathways.matched_draws(mods, decile, exclude)
    for k, idx in mods.items():
        draws = first[k]
        assert draws.shape == (400, len(idx))
        assert not np.isin(draws, exclude).any()
        assert np.all(np.diff(np.sort(draws, axis=1), axis=1) > 0)
        assert np.all(np.sort(decile[draws], axis=1) == np.sort(decile[idx]))
        np.testing.assert_array_equal(draws, again[k])
    with pytest.raises(ValueError, match="Invalid module"):
        pathways.matched_draws({"bad": np.array([1, 2])}, decile, exclude)


def test_valid_legacy_proposals_keep_the_archived_random_stream():
    decile = np.repeat(np.arange(10), 8)
    mods = {"one": np.array([0, 3, 10]), "two": np.array([11, 12])}
    exclude = np.array([2, 15])
    current = pathways.matched_draws(mods, decile, exclude)
    legacy_rng = np.random.default_rng(common.SEED)
    for name, idx in mods.items():
        original = np.column_stack(
            [
                legacy_rng.choice(np.flatnonzero(decile == d), size=(400, n))
                for d, n in zip(*np.unique(decile[idx], return_counts=True), strict=True)
            ]
        )
        valid = ~np.isin(original, exclude).any(axis=1)
        valid &= (np.diff(np.sort(original, axis=1), axis=1) > 0).all(axis=1)
        assert valid.any() and (~valid).any()
        np.testing.assert_array_equal(current[name][valid], original[valid])


def test_empirical_tail_is_centered_two_sided_inclusive_and_plus_one():
    draws = np.array([1.0, 2.0, 4.0, 5.0])
    for observed in (1.0, 5.0):
        stats = pathways.calibrate(observed, draws)
        assert stats["extreme"] == 2
        assert stats["p_empirical"] == 3 / 5
    assert pathways.calibrate(3.0, draws)["p_empirical"] == 1
    assert pathways.calibrate(50.0, np.arange(400) / 400)["p_empirical"] == 1 / 401
    assert pathways.calibrate(1.0, np.ones(400))["p"] == 1
    with pytest.raises(ValueError, match="No spread"):
        pathways.calibrate(3.0, np.ones(400))


def test_associations_use_only_contributing_cells_and_omit_tested_transcripts():
    # The first 500 cells fall below 100 after removing their nine focal RNAs.
    # No negative cells have that depth, leaving 300 positives in the common bin.
    matrix = np.repeat([[9, 0, 10, 82], [10, 0, 10, 105], [0, 0, 11, 90]], [500, 300, 500], axis=0)
    X = sparse.csr_matrix(matrix)
    cells = pd.DataFrame(
        {
            "region": "one",
            "type": "Tumor",
            "total": matrix.sum(1),
            "Cdc42": matrix[:, 0],
            "Rhoj": matrix[:, 1],
        }
    )
    genes = np.array(["Cdc42", "Rhoj", "A", "B"])
    idx = np.array([2])
    rows = pathways.associations(
        X,
        cells,
        genes,
        {"A": idx},
        {"A": np.tile([[2], [3]], (200, 1))},
        ["Tumor"],
        np.zeros(len(cells), bool),
        "toy",
    )
    [r] = rows
    assert (r["cells_pos"], r["cells_neg"], r["bins"]) == (300, 500, 1)
    assert (r["n_ref"], r["n_test"]) == (5500, 3000)
    assert r["log2fc"] == pytest.approx(np.log2((3000.5 / (300 * 115)) / (5500.5 / (500 * 101))))
    old = np.log2((8000.5 / (500 * 101 + 300 * 125)) / (5500.5 / (500 * 101)))
    assert r["legacy_log2fc"] == pytest.approx(old)


def test_weighted_contrasts_keep_original_transcript_share_definition():
    a = np.array([80.0, 5.0, 15.0])
    b = np.array([150.0, 20.0, 30.0])
    c = np.array([100.0, 50.0, 250.0])
    pairs = [(a, b), (b, c)]
    w = pathways.weights(pairs)
    np.testing.assert_allclose(w, [1 / 3, 2 / 3])
    expected = np.log2((50.5 / 200) / (20.5 / 100)) / 3 + 2 * np.log2((300.5 / 400) / (50.5 / 200)) / 3
    assert pathways.weighted_ratio(pairs, np.array([1, 2]), w) == pytest.approx(expected)


def test_section_pipeline_keeps_raw_log_ratios(tmp_path, monkeypatch):
    # Two small synthetic tables exercise the actual grouping and depth joins.
    rng = np.random.default_rng(14)
    genes = np.array(["Cdc42", "Rhoj", *(f"g{i}" for i in range(198))])
    idx = np.arange(10, 28)
    monkeypatch.setattr(pathways, "CACHE", tmp_path)
    monkeypatch.setattr(pathways, "checked_modules", lambda _: {"set": idx})
    monkeypatch.setattr(pathways, "SAMPLES", {"a": ("A", "toy"), "b": ("B", "toy")})
    np.save(tmp_path / "genes.npy", genes)
    tables, totals = [], []
    for key in ("a", "b"):
        x = rng.poisson(1.3, size=(1000, len(genes)))
        sparse.save_npz(tmp_path / f"{key}.npz", sparse.csr_matrix(x))
        totals.append(x.sum(axis=0))
        tables.append(
            pd.DataFrame(
                {
                    "region": key,
                    "row": np.arange(len(x)),
                    "total": x.sum(axis=1),
                    "type": "Tumor",
                    "Cdc42": x[:, 0],
                    "Rhoj": x[:, 1],
                }
            )
        )
    pd.concat(tables).to_parquet(tmp_path / "typed_toy.parquet", index=False)
    levels, contrasts, associates = pathways.run("toy", [("a", "b", "B / A", "test")])
    ref, test = totals
    expected = np.log2(((test[idx].sum() + 0.5) / test.sum()) / ((ref[idx].sum() + 0.5) / ref.sum()))
    assert len(levels) == 2
    assert contrasts.variant.tolist() == ["all cells", "depth matched"]
    assert contrasts.iloc[0].log2fc == pytest.approx(expected)
    np.testing.assert_allclose(contrasts.all_cells_log2fc, expected)
    assert len(associates) == 4
    assert set(associates.gene) == {"Cdc42", "Rhoj"}
    assert associates.p_empirical.between(1 / 401, 1).all()


def test_pinned_coverage_and_sources_if_available():
    record = json.loads(pathway_sets.MANIFEST.read_text())
    assert len(record["modules"]) == 43
    assert record["panel_genes"] == 5006
    assert set(record["excluded"]) == set(common.GENES)
    try:
        common.sets_dir()
    except FileNotFoundError:
        pytest.skip("External MSigDB files unavailable")
    panel = common.CACHE / "genes.npy"
    if panel.exists():
        names = np.load(panel)
    else:
        files = list(common.DATA.glob("output-*__yummer_tumor__*/cell_feature_matrix/features.tsv.gz"))
        if len(files) != 1:
            pytest.skip("No local Xenium gene panel")
        with gzip.open(files[0], "rt") as stream:
            fields = (line.rstrip().split("\t") for line in stream)
            names = np.array([f[1] for f in fields if f[2] == "Gene Expression"])
    assert len(pathway_sets.checked_modules(names)) == 43
    with pytest.raises(ValueError, match="provenance"):
        pathway_sets.checked_modules(names[::-1])
