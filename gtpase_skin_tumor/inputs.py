"""Identify both workbooks and check the 15-section Xenium panel and sample keys.

The manifest stores region names, aggregate counts and digests. Cell identifiers,
absolute paths and numeric coordinates stay in memory or the private analysis cache.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import common
else:
    import common

RUN = "20260916_0926X-02_GaneA"
PANEL = "Xenium Mouse 5K Pan Tissue & Pathways Panel"
DESIGN = "mAtlas_v1"
BOOKS = {
    "tumor": ("metadata_Tumor_samples_xenium_spatial_transcript_9252026.xlsx", "0120633_L"),
    "skin": ("metadata_Skinalbino_samples_xenium_spatial_transcript_9252026.xlsx", "0120636_R"),
}
IDS = {"Cdc42": "ENSMUSG00000006699", "Rhoj": "ENSMUSG00000046768", "Rhoq": "ENSMUSG00000024143"}
FEATURES = "cell_feature_matrix/features.tsv.gz"
BARCODES = "cell_feature_matrix/barcodes.tsv.gz"
MTX = "cell_feature_matrix/matrix.mtx.gz"
GRAPH = "analysis/clustering/gene_expression_graphclust/clusters.csv"
SOURCES = (
    "experiment.xenium",
    "gene_panel.json",
    "cell_feature_matrix.h5",
    "cells.parquet",
    "transcripts.parquet",
    GRAPH,
    FEATURES,
    BARCODES,
    MTX,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_book(path):
    """Read the sparse first worksheet by column letters rather than cell positions."""
    with ZipFile(path) as book:
        (sheet,) = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        strings = ["".join(s.itertext()) for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
    header = {}
    records = {}
    for row in rows:
        values = {}
        for cell in row.findall("{*}c"):
            v = cell.findtext("{*}v")
            if v is not None:
                col = re.sub(r"\d+$", "", cell.get("r"))
                values[col] = strings[int(v)] if cell.get("t") == "s" else v
        if not values:
            continue
        if row.get("r") == "1":
            header = values
            require(len(set(header.values())) == len(header), "Duplicate workbook header")
            continue
        item = {header[k]: v for k, v in values.items()}
        region = item["region_name"]
        require(region and region not in records, "Missing or duplicate region in workbook")
        records[region] = {**item, "row": int(row.get("r"))}
    return sheet.get("name"), records


def sample_label(region, rename):
    """Derive the displayed condition from the source wording, keeping YUMMER drug unknown."""
    text = " ".join(rename.split())
    if region in {"yummer_tumor", "yummer_resistance"}:
        sensitive = region == "yummer_tumor"
        expected = "Yummer1.7 Drug Sensitive tumor" if sensitive else "Yummer1.7 Resistant tumor"
        require(text == expected, "Unrecognized or swapped YUMMER phenotype")
        cond = "sensitive" if sensitive else "resistant"
        return f"Yummer1.7 {cond}", "YUMMER", cond
    tumor = re.fullmatch(r"(B16|Yumm1\.7) tumor (\(control\)|\+ ARN22089)", text)
    if tumor:
        model, arm = tumor.groups()
        cond = "control" if arm == "(control)" else "ARN22089"
        label = f"{model} control" if cond == "control" else f"{model} + ARN22089"
        # The workbook gives the two B16 controls identical names.
        label += {"b16_10724_tumor": " A", "b16_21225_5e_3": " B"}.get(region, "")
        return label, "B16" if model == "B16" else "YUMM", cond
    skin = re.fullmatch(r"(Skin|Rosacea skin) \+ (control|ARN22089) (#[12])", text)
    require(skin, "Unrecognized skin condition")
    model, arm, num = skin.groups()
    ll37 = model == "Rosacea skin"
    label = ("Rosacea" if ll37 else "Skin") + (" + " if arm == "ARN22089" else " ")
    return f"{label}{arm} {num}", "Skin", ("LL37 " if ll37 else "") + arm


def section_metadata(region, kind, item, exp, assigned):
    """Cross-check the workbook, analysis label and instrument metadata."""
    cassette = BOOKS[kind][1]
    expected = {
        "run_name": RUN,
        "cassette_name": cassette,
        "region_name": region,
        "panel_name": PANEL,
        "panel_design_id": DESIGN,
    }
    require(all(item[k] == exp[k] == v for k, v in expected.items()), "Workbook/run mismatch")
    require(
        exp["slide_id"] == cassette.split("_")[0]
        and exp["preservation_method"] == "ffpe"
        and exp["panel_organism"] == "Mouse"
        and int(item["num_cells_detected"]) == exp["num_cells"]
        and int(item["total_high_quality_decoded_transcripts"]) == exp["num_transcripts_high_quality"]
        and abs(float(item["fraction_transcripts_assigned"]) - exp["fraction_transcripts_assigned"])
        < 1e-8,
        "Unexpected slide, assay or section totals",
    )
    label, group, condition = sample_label(region, item["rename"])
    require(
        (label, group, condition) == tuple(assigned) and (group == "Skin") == (kind == "skin"),
        "Workbook disagrees with configured sample label, group or condition",
    )
    return {
        "slide_id": exp["slide_id"],
        "cassette": cassette,
        "workbook": kind,
        "row": item["row"],
        "rename": item["rename"],
        "label": label,
        "group": group,
        "condition": condition,
        "agent": "unspecified"
        if group == "YUMMER"
        else ("ARN22089" if "ARN22089" in condition else "control"),
        "cells": exp["num_cells"],
    }


def panel_info(payload, features):
    """Match every ordered gene name and Ensembl ID. Codeword count and coverage are separate fields."""
    panel = payload["panel"]
    require(
        panel["description"] == PANEL
        and panel["species"] == "Mouse"
        and panel["num_gene_targets"] == 5006,
        "Unexpected panel",
    )
    targets = [v for v in payload["targets"] if v["type"]["descriptor"] == "gene"]
    ids = [v["type"]["data"]["id"] for v in targets]
    names = [v["type"]["data"]["name"] for v in targets]
    pairs = [(i, s) for i, s, k in features if k == "Gene Expression"]
    words = [w for t in payload["targets"] for w in t["codewords"]]
    require(
        len(targets) == len(set(ids)) == len(set(names)) == 5006
        and pairs == list(zip(ids, names, strict=True))
        and len(words) == len(set(words)),
        "Non-unique or misordered panel features",
    )
    require(
        tuple(common.GENES) == ("Cdc42", "Rhoj")
        and IDS["Rhoq"] not in ids
        and not {"RHOQ", "TC10", "ARHQ"}.intersection(s.upper() for s in names),
        "Revisit the panel targets and Rhoq coverage",
    )
    result = {}
    for gene in common.GENES:
        t = targets[names.index(gene)]
        coverage = t["info"]["gene_coverage"]
        require(
            t["type"]["data"]["id"] == IDS[gene]
            and len(t["codewords"]) == coverage == common.CODEWORDS[gene]
            and t["source"]["identity"]["design_id"] == DESIGN,
            "Target identity or probe coverage changed",
        )
        result[gene] = {
            "measured": True,
            "ensembl_id": IDS[gene],
            "codewords": t["codewords"],
            "gene_coverage": coverage,
        }
    result["Rhoq"] = {"measured": False, "ensembl_id": IDS["Rhoq"], "codewords": [], "gene_coverage": 0}
    return {"name": PANEL, "design": DESIGN, "genes": len(names), "targets": result}


def feature_rows(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    return list(csv.reader(io.StringIO(data.decode()), delimiter="\t")), hashlib.sha256(data).hexdigest()


def catalog(data, samples):
    """Preflight both slides and establish the one feature order allowed for cache writes."""
    records, books = {}, {}
    for kind, (name, _) in BOOKS.items():
        path = data / name
        sheet, rows = read_book(path)
        books[kind] = {"filename": name, "sheet": sheet, "sha256": sha(path)}
        for region, item in rows.items():
            require(
                region not in records and region in samples, "Duplicate or unexpected workbook region"
            )
            records[region] = (kind, item)
    require(set(records) == set(samples) and len(records) == 15, "Expected all 15 source sections")
    panel, sections, sources = None, {}, []
    for region, configured in samples.items():
        (folder,) = data.glob(f"output-*__{region}__*")
        require(all((folder / k).is_file() for k in SOURCES), f"Missing source for {region}")
        exp = json.loads((folder / "experiment.xenium").read_bytes())
        sections[region] = section_metadata(region, *records[region], exp, configured)
        panel_path = folder / "gene_panel.json"
        digest = sha(panel_path)
        rows, order = feature_rows(folder / FEATURES)
        if panel is None:
            panel = panel_info(json.loads(panel_path.read_bytes())["payload"], rows)
            panel.update(sha256=digest, ordered_features_sha256=order)
            # Keep the same array dtype as the H5 name column, including its controls.
            names = np.asarray([v[1] for v in rows], dtype=str)
            genes = names[[v[2] == "Gene Expression" for v in rows]]
        require(
            digest == panel["sha256"] and order == panel["ordered_features_sha256"],
            "Panel or ordered features differ across slides",
        )
        sources.append((region, folder, exp, panel))
    return sources, genes, {"run_name": RUN, "workbooks": books, "panel": panel, "sections": sections}


def validate_matrix(folder, matrix, names, ids, kinds, barcodes, exp, panel):
    """Validate H5 axes against the separate MTX feature and barcode dictionaries."""
    rows, order = feature_rows(folder / FEATURES)
    require(
        order == panel["ordered_features_sha256"]
        and rows == [list(v) for v in zip(ids, names, kinds, strict=True)],
        "H5 feature order or identifiers differ from MTX",
    )
    with gzip.open(folder / BARCODES, "rt") as f:
        require(f.read().splitlines() == barcodes.tolist(), "H5 and MTX cell axes disagree")
    with gzip.open(folder / MTX, "rt") as f:
        dims = tuple(map(int, next(line for line in f if not line.startswith("%")).split()))
    require(
        barcodes.is_unique
        and "UNASSIGNED" not in barcodes
        and len(barcodes) == exp["num_cells"]
        and matrix.shape == (len(barcodes), len(rows))
        and dims == (len(rows), len(barcodes), matrix.nnz)
        and matrix.nnz == exp["non_zero_matrix_entries"]
        and matrix.has_canonical_format
        and np.issubdtype(matrix.dtype, np.integer)
        and matrix.data.min() > 0,
        "Invalid count matrix, cell IDs or MTX dimensions",
    )


def align_cells(cells, clusters, barcodes):
    """Some low-depth cells have no vendor cluster and retain the original zero sentinel."""
    require(
        cells.index.is_unique
        and barcodes.is_unique
        and len(cells) == len(barcodes)
        and (cells.index.get_indexer(barcodes) >= 0).all(),
        "Cell and matrix keys disagree",
    )
    require(
        clusters.index.is_unique
        and (barcodes.get_indexer(clusters.index) >= 0).all()
        and clusters.notna().all()
        and (clusters > 0).all()
        and (clusters % 1 == 0).all(),
        "Unknown cell or invalid cluster in graph table",
    )
    return cells.loc[barcodes], clusters.reindex(barcodes).fillna(0).astype(int)
