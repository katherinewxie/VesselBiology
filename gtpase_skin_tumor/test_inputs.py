"""Small in-memory checks of the Xenium input audit. No study files are required."""

import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

if __package__:
    from . import common, extract, inputs
else:
    import common
    import extract
    import inputs


def test_sparse_workbook():
    book = io.BytesIO()
    with ZipFile(book, "w") as z:
        z.writestr("xl/workbook.xml", '<workbook><sheet name="Sheet"/></workbook>')
        z.writestr(
            "xl/sharedStrings.xml",
            "<sst><si><t>region_name</t></si><si><t>rename</t></si>"
            "<si><t>w_v_skin</t></si><si><t>Skin + control #2</t></si></sst>",
        )
        z.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet><row r="1"><c r="C1" t="s"><v>0</v></c><c r="H1" t="s"><v>1</v></c></row>'
            '<row r="9"><c r="C9" t="s"><v>2</v></c><c r="H9" t="s"><v>3</v></c></row></worksheet>',
        )
    _, rows = inputs.read_book(book)
    item = rows["w_v_skin"]
    assert item["row"] == 9
    assert inputs.sample_label("w_v_skin", item["rename"]) == common.SAMPLES["w_v_skin"]


def test_labels_do_not_assign_an_agent_to_yummer():
    name = "yummer_tumor"
    meta = {
        "run_name": inputs.RUN,
        "cassette_name": "0120633_L",
        "region_name": name,
        "panel_name": inputs.PANEL,
        "panel_design_id": inputs.DESIGN,
        "fraction_transcripts_assigned": 0.9,
    }
    exp = {
        **meta,
        "slide_id": "0120633",
        "preservation_method": "ffpe",
        "panel_organism": "Mouse",
        "num_cells": 10,
        "num_transcripts_high_quality": 20,
    }
    item = {
        **meta,
        "row": 8,
        "rename": "Yummer1.7 Drug Sensitive tumor",
        "num_cells_detected": "10",
        "total_high_quality_decoded_transcripts": "20",
    }
    assigned = common.SAMPLES[name]
    checked = inputs.section_metadata(name, "tumor", item, exp, assigned)
    assert checked["agent"] == "unspecified" and checked["condition"] == "sensitive"
    with pytest.raises(ValueError, match="configured sample"):
        inputs.section_metadata(name, "tumor", item, exp, (*assigned[:2], "ARN22089"))
    with pytest.raises(ValueError, match="phenotype"):
        inputs.sample_label(name, "Yummer1.7 Resistant tumor")
    with pytest.raises(ValueError, match="section totals"):
        inputs.section_metadata(name, "tumor", item, {**exp, "num_cells": 11}, assigned)
    assert inputs.sample_label("ll37_v", "Rosacea skin  + control #1") == common.SAMPLES["ll37_v"]


def test_panel_checks_identity_coverage_and_order():
    names = ["Cdc42", "Rhoj", *[f"test{i}" for i in range(5004)]]
    rows = [(inputs.IDS.get(g, f"test_id_{i}"), g, "Gene Expression") for i, g in enumerate(names)]
    targets = [
        {
            "type": {"descriptor": "gene", "data": {"id": k, "name": g}},
            "codewords": [i, 5006] if g == "Rhoj" else [i],
            "info": {"gene_coverage": 2 if g == "Rhoj" else 1},
            "source": {"identity": {"design_id": inputs.DESIGN}},
        }
        for i, (k, g, _) in enumerate(rows)
    ]
    payload = {
        "panel": {"species": "Mouse", "num_gene_targets": len(rows), "description": inputs.PANEL},
        "targets": targets,
    }
    info = inputs.panel_info(payload, rows)
    assert not info["targets"]["Rhoq"]["measured"]
    assert len(info["targets"]["Rhoj"]["codewords"]) == 2
    with pytest.raises(ValueError, match="misordered"):
        inputs.panel_info(payload, rows[::-1])
    targets[1]["info"]["gene_coverage"] = 1
    with pytest.raises(ValueError, match="probe coverage"):
        inputs.panel_info(payload, rows)
    targets[1]["info"]["gene_coverage"] = 2
    targets[2]["type"]["data"]["name"] = "Tc10"
    rows[2] = (rows[2][0], "Tc10", "Gene Expression")
    with pytest.raises(ValueError, match="Rhoq"):
        inputs.panel_info(payload, rows)


def test_cell_keys_and_missing_clusters():
    rows = pd.DataFrame({"n": [1, 2]}, index=["b", "a"])
    cells = pd.Index(["a", "b"])
    aligned, cluster = inputs.align_cells(rows, pd.Series([7], index=["b"]), cells)
    assert aligned.n.tolist() == [2, 1] and cluster.tolist() == [0, 7]
    with pytest.raises(ValueError, match="graph"):
        inputs.align_cells(rows, pd.Series([1], index=["c"]), cells)
    with pytest.raises(ValueError, match="keys"):
        inputs.align_cells(rows, cluster, pd.Index(["a", "a"]))


def test_count_denominators_and_assignment_errors():
    example = {
        "cell_id": ["a", "b", "UNASSIGNED", "UNASSIGNED", "b", "a"],
        "feature_name": ["Cdc42", "Rhoj", "Rhoj", "Cdc42", "Third", "Control"],
        "qv": [20, 25, 30, 19, 20, 30],
        "is_gene": [True, True, True, True, True, False],
        "overlaps_nucleus": [1, 0, 1, 0, 1, 0],
        "codeword_index": [1, 2, 3, 1, 4, 5],
        "x_location": [1, 2, 101, 3, 4, 8],
        "y_location": [5] * 6,
    }

    class Stream:
        def iter_batches(self, *args, **kwargs):
            yield pa.record_batch(example)

    table = pd.DataFrame({"total": [1, 2], "Cdc42": [1, 0], "Rhoj": [0, 1]})
    args = (
        Stream(),
        table,
        pd.Index(["Cdc42", "Rhoj", "Third"]),
        pd.Index(["a", "b"]),
        np.array([1, 1, 1]),
        {"targets": {"Cdc42": {"codewords": [1]}, "Rhoj": {"codewords": [2, 3]}}},
        {"num_transcripts": 5, "num_transcripts_high_quality": 4, "fraction_transcripts_assigned": 0.75},
    )
    grid, counts, low = extract.recount(*args)
    assert counts == {"total": 4, "Rhoj": 2, "Cdc42": 1}
    assert low == {"Cdc42": 1, "Rhoj": 0}
    assert grid.total.sum() == 4 and table.total.sum() == 3 and table.nuc_total.sum() == 2
    assert table.nuc_Rhoj.sum() == 0 and table.nuc_Cdc42.sum() == 1
    example["cell_id"][0] = "unknown"
    with pytest.raises(ValueError, match="Unknown transcript"):
        extract.recount(*args)
    example["cell_id"][0] = "a"
    example["codeword_index"][0] = 99
    with pytest.raises(ValueError, match="codeword"):
        extract.recount(*args)
    example["codeword_index"][0] = 1
    table["Rhoj"] = [1, 0]
    with pytest.raises(ValueError, match="assignments"):
        extract.recount(*args)
