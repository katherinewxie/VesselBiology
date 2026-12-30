"""Synthetic and sealed-output checks for discovery-only cell labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arborst.common import verify
from arborst.metadata import BLOOD, ENDOTHELIAL, LYMPH
from discovery import label_audit as audit
from discovery import labels
from refinement import records


def test_atlas_flags_are_aligned_and_handle_unmatched():
    values = [
        "T",
        "TRM_IL13+",
        "Tc_Prolif",
        "Treg",
        "Th/TRM prolif",
        "T_γδ",
        "Tnaive",
        "TransitionalDC",
        "pDC",
        "cDC2: EREG+CCR7+",
        "LC",
        "MigDC (cDC2)",
        "Mac2",
        "Neutrophil",
        "Monocyte",
        "Mast cell",
        "ILC3",
        "Bcell",
        "Plasma cell",
        "NK",
        "F2: Universal",
        "F3: FRC-like",
        "Pericyte2_VSMC",
        "VE3_Ven",
        "VE4_Cap",
        "KC",
        None,
    ]
    s = pd.Series(values, index=np.arange(50, 50 + len(values)), dtype="category")
    f = labels.atlas_flags(s)
    assert f.index.equals(s.index) and tuple(f) == labels.ATLAS_FLAGS
    assert f.dtypes.eq(bool).all()
    assert list(s[f.t_cell]) == values[:7]
    assert list(s[f.dendritic]) == values[7:12]
    assert list(s[f.myeloid]) == values[7:15]
    assert list(s[f.mast]) == ["Mast cell"]
    assert list(s[f.immune]) == values[:20]
    assert list(s[f.fibroblast]) == values[20:22]
    assert list(s[f.pericyte]) == values[22:23]
    assert list(s[f.blood]) == values[23:25]
    assert not f.iloc[-1].any()


def test_lineage_panels_exclude_vascular_and_ccl19_inputs():
    assert not set(labels.GENES).intersection(BLOOD + ENDOTHELIAL + LYMPH)
    assert len(labels.GENES) == len(set(labels.GENES))
    counts = (
        pd.DataFrame(
            [
                {"CD3E": 2},
                {"CD3G": 1, "CD5": 1},
                {"CD3G": 1},
                {"CD7": 4},
                {"PDGFRA": 5},
                {"DPT": 1, "PI16": 1},
                {"CDH11": 1, "COL5A1": 2},
                {"PI16": 1, "COL5A2": 1},
                {"PDGFRA": 2, "CDH11": 1, "CD3E": 1},
                {},
            ]
        )
        .reindex(columns=labels.GENES)
        .fillna(0)
    )
    before = labels.rna_flags(counts)
    assert list(before.index[before.rna_t]) == [0, 1]
    assert list(before.index[before.rna_fibroblast]) == [5, 7]
    counts["CCL19"] = np.arange(1, len(counts) + 1)
    counts["SELE"] = counts["CXCL12"] = 5
    counts["annotation"] = "T"
    pd.testing.assert_frame_equal(before, labels.rna_flags(counts))


def test_q20_handles_unassigned_controls_and_background(tmp_path):
    raw = pd.DataFrame({"cell_id": ["b", "a", "c"], "transcript_counts": [1, 2, 0]})
    tx = pd.DataFrame(
        {
            "cell_id": ["a", "a", "b", "b", "c", "UNASSIGNED", "c"],
            "feature_name": ["CCL19", "OTHER", "CCL19", "CD3G", "CD3E", "CCL19", "DPT"],
            "is_gene": [True, True, True, True, False, True, None],
            "qv": [20.0, 21.0, 19.9, 31.0, 30.0, 29.0, 30.0],
        }
    )
    p = tmp_path / "features.parquet"
    tx.to_parquet(p, index=False, row_group_size=2)
    m, unassigned = labels.transcript_counts(p, raw)
    assert unassigned == 1
    assert list(m.CCL19) == [0, 1, 0]
    assert list(m.CD3G) == [1, 0, 0]
    assert not m.CD3E.any() and not m.DPT.any()
    assert list(m.q20) == [1, 2, 0]
    with pytest.raises(ValueError, match="Q20 cell counts"):
        labels.transcript_counts(p, raw.assign(transcript_counts=0))
    tx.loc[5, "cell_id"] = "orphan"
    tx.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="Unrecognized Q20"):
        labels.transcript_counts(p, raw)


def example():
    raw = pd.DataFrame(
        {
            "cell_id": ["a", "b", "c"],
            "x_centroid": [1.0, 2.0, 4.0],
            "y_centroid": [3.0, 4.0, 1.0],
            "cell_area": [30.0, 39.0, 48.0],
        }
    )
    atlas = pd.DataFrame(
        {
            "sample": ["x", "x", "y"],
            "cell_id": ["a", "b", "a"],
            "annotation": ["T", "Mac2", "Mast cell"],
            "x_um": [1.0001, 2.0, 18.0],
            "y_um": [3.0, 4.0, 7.0],
        }
    )
    prior = atlas.iloc[:2].assign(raw_row=[0, 1])
    return raw, atlas, prior, {"x": 2, "y": 0}


def test_composite_match_does_not_use_barcode_alone():
    raw, atlas, prior, _ = example()
    atlas.loc[2, ["x_um", "y_um"]] = [4.0, 1.0]
    # A wrong barcode at a valid position cannot create a new match.
    with pytest.raises(ValueError, match="sample counts"):
        labels.match_atlas(raw, atlas, prior, {"x": 2, "y": 1})
    atlas.loc[2, "cell_id"] = "c"
    complete = atlas.assign(raw_row=[0, 1, 2])
    m = labels.match_atlas(raw, atlas.iloc[::-1], complete, {"x": 2, "y": 1})
    assert list(m.annotation) == ["T", "Mac2", "Mast cell"]
    assert 0 < m.error_um.max() < 0.001
    with pytest.raises(ValueError, match="atlas link disagrees"):
        labels.match_atlas(raw, atlas, complete.assign(annotation="T"), {"x": 2, "y": 1})
    with pytest.raises(ValueError, match="sample counts"):
        labels.match_atlas(raw, pd.concat([atlas, atlas.iloc[:1]]), complete, {"x": 2, "y": 1})
    with pytest.raises(ValueError, match="Duplicate"):
        labels.match_atlas(raw.assign(cell_id="c"), atlas, complete, {"x": 2, "y": 1})


def test_stage_input_order_partial_coverage_and_wrong_components():
    raw, atlas, prior, _ = example()
    m = labels.match_atlas(raw, atlas.iloc[:2], prior, {"x": 2})
    counts = pd.DataFrame(0, columns=[*labels.GENES, "q20"], index=raw.index)
    counts["CCL19"] = counts["q20"] = [1, 0, 8]
    cells = raw.iloc[[2, 0]].rename(
        columns={"x_centroid": "x_um", "y_centroid": "y_um", "cell_area": "area_um2"}
    )
    section = {"sample_n": 2, "n_matches": 1, "atlas_sample": "x"}
    frame, idx = labels.component(cells, raw, m, counts, section)
    assert list(idx) == [2, 0] and list(frame.cell_id) == [0, 1]
    assert list(frame.CCL19) == [8, 1] and list(frame.matched) == [False, True]
    assert pd.isna(frame.annotation[0]) and frame.t_cell[1]
    with pytest.raises(ValueError, match="tissue component"):
        labels.component(cells, raw, m, counts, {**section, "atlas_sample": "y"})
    with pytest.raises(ValueError, match="Input rows"):
        labels.component(cells.assign(x_um=81.0), raw, m, counts, section)


def test_marker_overlap_ignores_unmatched_and_reports_undefined():
    frame = pd.DataFrame(
        {"matched": [True, False, True], "t": [True, False, False], "gate": [False, True, True]}
    )
    overlap = audit.correspondence(frame, "gate", "t")
    assert overlap["gate_all"] == 2 and overlap["gate_matched"] == 1
    assert overlap["both"] == 0 and overlap["gate_fraction_of_atlas"] == 0
    empty = audit.correspondence(frame.assign(matched=False), "gate", "t")
    assert empty["gate_fraction_of_atlas"] is None and empty["atlas_fraction_of_gate"] is None


def test_attribution_separates_unmatched_cells_and_detects_overlap():
    ann = pd.Series(["KC1", "F1: Superficial", "VE1_Art", "Mast cell", None])
    f = labels.atlas_flags(ann).assign(
        annotation=ann,
        matched=ann.notna(),
        CCL19=[0, 5, 1, 0, 4],
        q20=[10, 20, 10, 4, 9],
        rna_fibroblast=[False, True, False, True, True],
    )
    parts = audit.attribution(f)
    assert parts["fibroblast"]["positive_rna_fibroblast"] == 1
    assert parts["unmatched"]["ccl19_q20"] == 4
    assert parts["blood_endothelial"]["at_least_two"] == 0
    assert parts["other_immune"]["rna_fibroblast"] == 1
    with pytest.raises(ValueError, match="Overlapping"):
        audit.attribution(f.assign(fibroblast=True))


def test_signed_summary_has_no_cell_identifiers():
    s = records.receipt(labels.SUMMARY)
    verify(s["sources"])
    assert s["status"] == "verified" and s["schema"] == "arborst.discovery.labels.v1"
    assert [s[k] for k in ("sections", "regions", "donors")] == [20, 14, 8]
    assert s["cells"] == s["atlas_matched"] + s["atlas_unmatched"] == 344696
    assert s["atlas_matched"] == 278510
    assert s["match_by_section"]["defined"] == 20
    assert s["max_region_error_um"] <= 0.001
    assert s["raw_assigned_q20"] >= s["q20"] > s["ccl19"]["assigned_q20"] > 0
    parts = s["ccl19"]["by_atlas_group"]
    assert sum(p["q20"] for p in parts.values()) == s["q20"]
    assert sum(p["ccl19_q20"] for p in parts.values()) == s["ccl19"]["assigned_q20"]
    assert sum(p["positive"] for p in parts.values()) == s["ccl19"]["positive_cells"]
    assert parts["unmatched"]["cells"] == s["atlas_unmatched"]
    assert parts["fibroblast"]["positive"] == s["ccl19"]["in_atlas_fibroblasts"]
    raw = Path(labels.SUMMARY).read_text()
    assert not any(key in raw for key in ("cell_id", "x_um", "y_um", "runs/cache/", "data/raw/"))
    assert s["rules"] == json.loads(json.dumps(labels.RULES))
    for entry in s["correspondence"].values():
        assert entry["both"] <= min(entry["atlas_matched"], entry["gate_matched"])
        assert entry["gate_all"] == entry["gate_matched"] + entry["gate_unmatched"]
