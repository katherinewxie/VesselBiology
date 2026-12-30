"""Independent checks of the choices that separate the two YUMMER analyses."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import false_discovery_control

from gtpase_skin_tumor import check_pages, cross_checks, reconcile
from reporting import reconciliation as xr


def cells():
    return pd.DataFrame(
        {
            "region": [True, True, True, False, True, True, False],
            "main": [True, True, True, True, True, True, False],
            "depth": [50, 230, 49, 83, 130, 156, 0],
            "group": ["tumor", "tumor", "tumor", "tumor", "stromal", "stromal", "endothelial"],
            "profile": ["Tumor", "Tumor", "Ambiguous", "Tumor", "Tumor", "Fibroblast", "Ambiguous"],
            "wall_um": [50.0, 51.0, 22.0, 73.0, 44.0, 31.0, 1.0],
        }
    )


def test_axes_are_bijective_before_pairing():
    actual = reconcile.exact_order(["x", "y", "z"], ["y", "z", "x"])
    assert actual.tolist() == [2, 0, 1]
    for wrong in (["x", "x", "z"], ["x", None, "z"], ["x", "z"], ["x", "y", "d"]):
        with pytest.raises(ValueError):
            reconcile.exact_order(["x", "y", "z"], wrong)


def test_masks_separate_region_and_minimum_depth():
    t = cells()
    masks = reconcile.masks(t)
    selected = {k: np.flatnonzero(v).tolist() for k, v in masks.items()}
    assert selected["gate"] == [0, 1, 2] and selected["gate50"] == [0, 1]
    assert selected["profile"] == [0, 1, 3, 4] and selected["profile_region"] == [0, 1, 4]
    assert selected["profile_only"] == [3, 4] and selected["gate_only"] == [2]
    assert selected["intersection"] == [0, 1] and selected["far_intersection"] == [1]
    assert selected["stromal_both"] == [5] and selected["stromal_gate"] == [4, 5]
    assert selected["outside_supported"] == [3] and selected["outside"] == [3, 6]
    table = reconcile.agreement("S", t).query("marker=='tumor'").set_index(["scope", "min_tx"])
    assert table.loc[("whole", 0), "jaccard"] == pytest.approx(2 / 5)
    assert table.loc[("region", 50), "jaccard"] == pytest.approx(2 / 3)
    for field, i, v in (("main", 0, False), ("profile", 2, "Tumor")):
        bad = cells()
        bad.loc[i, field] = v
        with pytest.raises(ValueError):
            reconcile.masks(bad)


def test_rates_include_zeroes_and_preserve_missing_denominators():
    t = cells()
    # Preserve full RNA depth by assigning all background counts to one non-target.
    counts = np.zeros((len(t), 7), dtype="int64")
    counts[:, 0] = [0, 5, 6, 1, 7, 2, 0]
    counts[:, -1] = t.depth - counts[:, 0]
    extra = np.array([2, 0, 0, 0, 0, 0, 18])
    ref = pd.DataFrame({"all": counts.sum(0) + extra, "assigned": counts.sum(0)})
    inputs = {"counts": {"tx_total": int(counts.sum() + extra.sum())}}
    panel = [*reconcile.TARGETS, "other"]
    rates, cross, _, _ = reconcile.summary("S", t, sparse.csr_matrix(counts), panel, ref, inputs)
    a = rates.set_index(["scope", "gene"])
    r = a.loc["intersection", "Rhoj"]
    assert r.cells == 2 and r.detected == 1 and r.cpm == pytest.approx(5e6 / 280)
    assert r.per10k == pytest.approx(r.cpm / 100)
    assert a.loc[("intersection", "Cdc42"), "cpm"] == 0
    assert np.isnan(a.loc[("endothelial_profile", "Cdc42"), "cpm"])
    assert a.loc[("unassigned", "Rhoj"), "denominator"] == 20
    assert cross.cells.sum() == len(t) and cross.Rhoj.sum() == counts[:, 0].sum()
    with pytest.raises(ValueError):
        reconcile.summary("S", t, sparse.csr_matrix(counts), panel, ref, {"counts": {"tx_total": 0}})


def test_spatial_ratios_omit_only_one_square_per_arm():
    k = len(reconcile.TARGETS)

    def data(point, omit, sample):
        def matrix(v):
            return np.repeat(np.array(v, dtype=float)[:, None], k, axis=1)

        return len(omit), np.full(k, point), matrix(omit), matrix(sample)

    a = data(3, [1, 4], [2, 3, 0, 5])
    b = data(4, [2, 6, 9], [4, 3, 1, 10])
    r = reconcile.intervals({"S": {"demo": a}, "R": {"demo": b}}).iloc[0]
    assert r.fold == pytest.approx(4 / 3) and r.draws == 4 and r.finite == 3
    assert r.omit_finite == 5 and r.omit_low == pytest.approx(2 / 3) and r.omit_high == 4
    assert r.low == pytest.approx(np.quantile([2, 1, 2], 0.025))


def test_denominator_panels_hold_counts_and_abundance_deciles():
    n = 100
    present = np.arange(n) % 2 == 0
    genes = np.isin(np.arange(n), [16, 32])
    panels = cross_checks.reference_panels(np.arange(n), present, genes, 100)
    assert panels[:, genes].all()
    np.testing.assert_array_equal(panels.reshape(100, 10, 10).sum(2), np.full((100, 10), 5))
    np.testing.assert_array_equal(
        panels, cross_checks.reference_panels(np.arange(n), present, genes, 100)
    )
    with pytest.raises(ValueError):
        cross_checks.reference_panels(np.arange(n), ~present, genes, 5)


def test_step_up_rank_order_and_bounds():
    probs = [1, 0.9, 0.012, 0.01, 0.05, 0.11, 0.999, 0.01, 0]
    np.testing.assert_allclose(check_pages.bh(probs), false_discovery_control(probs))
    with pytest.raises(ValueError):
        check_pages.bh([0.5, 1.01])


def test_fixed_depth_recalculation_uses_cell_counts_and_rejects_spurious_hits():
    rows = [
        {"region": "x", "gene": g, "type": label, "cells": size, "n": count, "det50": rate}
        for g in ("Cdc42", "Rhoj")
        for label, size, count, rate in (("a", 2, 0, 0.0), ("b", 8, 2, 0.25))
    ]
    section = {"region": "x", "cells50": 10, "Rhoj_det50": "0.2", "Cdc42_det50": "0.2"}
    data = {"sections": [section], "lineages": rows}
    check_pages.verify_detection(data)
    for bad in (-1e-15, 1e-15, 1.01, np.nan):
        rows[0]["det50"] = bad
        with pytest.raises(ValueError, match="Lineage detection"):
            check_pages.verify_detection(data)
    rows[0]["det50"] = 0
    section["Rhoj_det50"] = 0.125
    with pytest.raises(ValueError, match="Section detection"):
        check_pages.verify_detection(data)


def test_bad_payload_or_link_is_refused():
    example = b'<script type="application/json" id="xr-data">{}</script>'
    assert check_pages.script(example, "xr-data") == b"{}"
    with pytest.raises(ValueError):
        check_pages.script(example + example, "xr-data")
    with pytest.raises(ValueError):
        check_pages.audit_links(
            b'<a href="../runs/cache/private.tsv">private</a>', "reports/index.html", {}, set()
        )
    raw = b"f\n1\n"
    item = {"data": base64.b64encode(raw).decode(), "name": "scopes", "sha": check_pages.digest(raw)}
    if (check_pages.RESULTS / "scopes.tsv").exists():
        with pytest.raises(ValueError):
            check_pages.verify_tables({"files": [item]})


@pytest.mark.skipif(
    not (check_pages.RESULTS / "portability.json").is_file(), reason="No private aggregate results"
)
def test_same_payload_in_both_contexts():
    one, sources, digest = xr.render(check_pages.ROOT, standalone=True)
    two, other, other_digest = xr.render(check_pages.ROOT)
    assert one != two and sources == other and digest == other_digest
    for text in (one, two):
        assert "1.722% → 0.808%" in text and "0.419% → 0.405%" in text
        assert "2.08 → 131.42 CPM" in text and "99 → 3,168 molecules" in text
    assert {
        "gtpase_skin_tumor/" + p for p in ("page.html", "plots.js", "style.css", "browser_probe.js")
    } <= sources.keys()
    assert set(xr.SOURCES) <= sources.keys()
    block = check_pages.script(one.encode(), "xr-data")
    assert block == check_pages.script(two.encode(), "xr-data")
    d = json.loads(block)
    assert not any(s in block for s in (b"/share/crsp/", b"/data/home", b"cell_id", b"barcode"))
    tables = check_pages.verify_tables(d)
    rates = check_pages.verify_rates(tables, d)
    assert rates["Rhoj"]["fold"] == pytest.approx(0.455504, abs=1e-6)
    assert rates["Cdc42"]["fold"] == pytest.approx(0.97879, abs=1e-4)
    assert not any(Path(s).suffix in (".parquet", ".npz", ".h5ad") for s in sources)
    point = next(r for r in d["skin"] if r["gene"] == "Rhoq")
    point["fib_shared_cpm"] = 0
    with pytest.raises(ValueError, match="shared denominator"):
        check_pages.verify_rates(tables, d)
    point["fib_shared_cpm"] = None
    point["epi_cpm"] += 5
    with pytest.raises(ValueError, match="Skin rate"):
        check_pages.verify_rates(tables, d)
    point["epi_cpm"] -= 5
    window = next(q for q in d["intervals"] if q["finite"] != q["draws"])
    old = window["finite"]
    window["finite"] = window["draws"]
    with pytest.raises(ValueError, match="Spatial draws"):
        check_pages.verify_rates(tables, d)
    window["finite"] = old
    # A blank denominator must never be shown as measured zero.
    missing = next(q for q in d["scopes"] if q["denominator"] == 0)
    missing["cpm"] = 0
    with pytest.raises(ValueError):
        check_pages.verify_rates(tables, d)


@pytest.mark.skipif(
    not (check_pages.RESULTS / "scopes.tsv").is_file(), reason="No private aggregate results"
)
def test_each_whole_section_contribution_uses_the_full_denominator():
    frame = (
        xr.display(check_pages.ROOT, "scopes")
        .set_index(["side", "scope", "gene"], verify_integrity=True)
        .sort_index()
    )
    change = xr.contributions(frame)
    assert change == {
        "PORTION_IN": "−211.9",
        "PORTION_OUT": "+100.6",
        "PORTION_NONE": "+39.3",
        "PORTION_ALL": "−72.0",
        "OFFSET": "66%",
    }
    frame.loc[("S", "outside", "Rhoj"), "molecules"] += 1
    with pytest.raises(ValueError, match="partitioned"):
        xr.contributions(frame)


@pytest.mark.skipif(
    not (check_pages.RESULTS / "verify.json").is_file(), reason="No private aggregate results"
)
def test_downloads_preserve_field_boundaries_including_missing_final_values():
    proof = json.loads((check_pages.RESULTS / "verify.json").read_text())
    nullable = {
        "scopes": "per10k",
        "sections": "bin_rho_genes",
        "skin_labels": "epi_without_pair_cpm",
        "robustness": "nuc_exposure",
    }
    seen = set()
    for name in xr.FILES:
        p = check_pages.RESULTS / (name + ".tsv")
        raw = p.read_bytes()
        assert check_pages.digest(raw) == proof["files"][p.relative_to(check_pages.ROOT).as_posix()]
        assert raw.endswith(b"\n") and b"\r" not in raw
        lines = raw.splitlines()
        keys = lines[0].split(b"\t")
        assert len(keys) == len(set(keys))
        for line in lines[1:]:
            fields = line.split(b"\t")
            assert len(fields) == len(keys) and all(v == v.strip() for v in fields)
            if not fields[-1]:
                seen.add(name)
                assert keys[-1].decode() == nullable[name]
    assert seen == set(nullable)


def test_offline_copy_checks_all_standalone_inputs_and_regenerates_browser_log(tmp_path, monkeypatch):
    sources = {"gtpase_skin_tumor/plots.js": "javascript"}
    receipt = {
        "status": "verified",
        "report_sha256": "report",
        "payload_sha256": "shared",
        "sources": sources.copy(),
    }
    monkeypatch.setattr(xr, "render", lambda _: ("text", sources, "shared"))
    monkeypatch.setattr(xr, "sha", lambda p: "report" if p.name == "cdc42_rhoj.html" else "analysis")
    monkeypatch.setattr(
        xr, "read", lambda p: {"prior_sha256": "analysis"} if p.name == "verify.json" else receipt
    )
    signatures, labels = {}, {}
    xr.include(tmp_path, signatures, labels)
    assert labels == {"XR_BODY": "text"}
    assert signatures == {**sources, xr.STANDALONE: "report"}
    assert xr.RECEIPT not in signatures
    for invalid in ({}, {"gtpase_skin_tumor/plots.js": "obsolete"}, {**sources, "../extra": "0"}):
        receipt["sources"] = invalid
        with pytest.raises(ValueError, match="rebuild"):
            xr.include(tmp_path, {}, {})
