"""Read the matched workbook rows and native Xenium tables in the secure workspace."""

import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import csc_matrix

from arborst import components
from arborst import xenium as x
from arborst.common import digest, readj, require, sha, writej

from .core import (
    CACHE,
    DAPI,
    GENES,
    HERE,
    PLAN,
    ROOT,
    RULE,
    SAMPLES,
    hashes,
    private,
    raw,
    task,
)


def workbook_row(path, name):
    """Read string and numeric cells by column, including sparse rows, from the one-sheet book."""
    with ZipFile(path) as book:
        (sheet,) = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        strings = ["".join(s.itertext()) for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
        matches = []
        for row in rows:
            vals = {}
            for cell in row.findall("{*}c"):
                v = cell.findtext("{*}v")
                if v is not None:
                    vals[re.sub("[0-9]+$", "", cell.get("r"))] = (
                        strings[int(v)] if cell.get("t") == "s" else float(v)
                    )
            if row.get("r") == "1":
                header = vals
            else:
                entry = {header[c]: v for c, v in vals.items()}
                if entry.get("region_name") == name:
                    matches.append(dict(entry, sheet=sheet.get("name"), row=int(row.get("r"))))
    (selected,) = matches
    require(selected["rename"] == PLAN["labels"][SAMPLES.index(name)], "Label mismatch")
    return selected


def matrix(folder, cells):
    with h5py.File(folder / "cell_feature_matrix.h5", "r") as f:
        h = f["matrix"]
        barcodes = pd.Index(h["barcodes"].asstr()[:])
        order = barcodes.get_indexer(cells.cell_id)
        require(len(barcodes) == len(cells) and min(order) >= 0, "Cell matrix keys")
        feature = h["features"]
        gene = feature["feature_type"].asstr()[:] == "Gene Expression"
        symbols = pd.Index(feature["name"].asstr()[:][gene])
        keys = feature["id"].asstr()[:][gene]
        require(len(symbols) == 5006 and symbols.is_unique, "Ambiguous gene matrix")
        panel = readj(folder / "gene_panel.json")["payload"]
        measured = {
            z["type"]["data"]["name"] for z in panel["targets"] if z["type"]["descriptor"] == "gene"
        }
        require(measured == set(symbols), "Panel and matrix genes differ")
        require(not (set(RULE["unmeasured"]) & measured), "Revisit missing gene list")
        ix = symbols.get_indexer(GENES)
        require((ix >= 0).all(), f"Missing genes {set(GENES) - measured}")
        m = csc_matrix((h["data"][:], h["indices"][:], h["indptr"][:]), shape=h["shape"][:])
        m = m[gene, :]
        totals = np.asarray(m.sum(axis=0)).ravel()[order]
        require(np.array_equal(totals, cells.transcript_counts), "Q20 genic totals differ")
        counts = pd.DataFrame(m[ix, :].T.toarray()[order].astype(np.int32), columns=GENES)
        return counts, dict(zip(GENES, keys[ix], strict=True)), digest(sorted(measured))


def islands(tissue):
    labels, n = ndi.label(tissue[::4, ::4], structure=np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel())[1:]
    largest = 1 + np.argmax(sizes)
    keep = np.repeat(np.repeat(labels == largest, 4, axis=0), 4, axis=1)
    require((keep <= tissue).all(), "Incorrect support scaling")
    return keep, n, int(sizes.max() * 16)


def prepare(sample):
    folder, book = raw(sample)
    out = private(CACHE / sample)
    entry = workbook_row(book, sample)
    ex = readj(folder / "experiment.xenium")
    require(
        ex["panel_organism"] == "Mouse"
        and ex["panel_design_id"] == "mAtlas_v1"
        and ex["preservation_method"] == "ffpe"
        and ex["num_protein_targets"] == 0,
        "Assay metadata changed",
    )
    for key in ("region_name", "run_name", "cassette_name", "panel_name", "panel_design_id"):
        require(entry[key] == ex[key], f"Inconsistent {key}")
    for col, exp in [
        ("num_cells_detected", "num_cells"),
        ("total_high_quality_decoded_transcripts", "num_transcripts_high_quality"),
        ("median_transcripts_per_cell", "transcripts_per_cell"),
        ("total_cell_area", "total_cell_area"),
        ("region_area", "region_area"),
        ("fraction_transcripts_assigned", "fraction_transcripts_assigned"),
    ]:
        require(np.isclose(entry[col], ex[exp], rtol=1e-7, atol=1e-8), f"Workbook differs at {col}")
    meta = x.ome(folder / DAPI)
    full_grid = x.Grid(tuple(meta["shape"]), meta["pitch_um"])
    require(abs(full_grid.pitch - ex["pixel_size"]) < 1e-7, "Coordinate scale mismatch")
    cells = pd.read_parquet(folder / "cells.parquet").rename(
        columns={
            "x_centroid": "x_um",
            "y_centroid": "y_um",
            "cell_area": "area_um2",
            "nucleus_area": "nucleus_area_um2",
        }
    )
    require(cells.cell_id.is_unique and len(cells) == ex["num_cells"], "Cell keys or counts")
    count = cells.transcript_counts
    require(
        np.isclose((count == 0).mean(), entry["fraction_empty_cells"], atol=1e-8), "Empty-cell fraction"
    )
    require(count[count > 0].median() == ex["transcripts_per_cell"], "Nonempty-cell median")
    require(np.isclose(cells.area_um2.sum(), ex["total_cell_area"]), "Cell area sum")
    cells["in_fov"] = full_grid.contains(cells[["x_um", "y_um"]])
    require(cells.in_fov.all(), "Out of range centroid")
    counts, identifiers, panel = matrix(folder, cells)
    print(sample, "Q20 matrix verified", len(cells), flush=True)
    pol = x.polygons(folder / "cell_boundaries.parquet", cells.cell_id)
    nuc = x.polygons(folder / "nucleus_boundaries.parquet", cells.cell_id)
    require(pol.cell_id.is_unique, "Duplicated polygons")
    cells = cells.merge(pol.drop(columns=["x_um", "y_um"]), on="cell_id", how="left", validate="1:1")
    require(cells.geometry.notna().all() and (cells.area_poly_um2 > 0).all(), "Missing polygons")
    require(
        (cells.cell_id == pd.read_parquet(folder / "cells.parquet", columns=["cell_id"]).cell_id).all(),
        "Join changed barcode order",
    )
    image, grid0 = x.dapi(folder / DAPI, 2)
    orientation = x.nucleus_qc(image, grid0, nuc)
    require(orientation["pass_xy"], "Nuclear image and polygons disagree")
    # A vendor region is the entire input. Do not use the Steele-specific epithelial subtraction.
    grid, all_tissue, _, forbidden, _ = components.tissue_grids(
        cells.assign(epi_evidence=False), np.ones(len(cells), int), 1, full_grid
    )
    require(not forbidden.any(), "Unexpected competing component")
    keep, n, area = islands(all_tissue)
    cells["main"] = components.rows_on_mask(cells, grid, keep)
    require(components.rows_on_mask(cells, grid, all_tissue).all(), "Off-mask centroids")
    require(cells.main.mean() > 0.9, "Need review of multiple large islands")
    cells = pd.concat([cells, counts], axis=1)
    cells.to_parquet(out / "cells.parquet", compression="zstd", index=False)
    nuc.to_parquet(out / "nuclei.parquet", compression="zstd", index=False)
    np.savez_compressed(out / "support.npz", main=keep, all=all_tissue)
    np.save(out / "dapi.npy", x.resample(image, grid0, grid), allow_pickle=False)
    files = [
        "experiment.xenium",
        "gene_panel.json",
        "cell_feature_matrix.h5",
        "cells.parquet",
        "cell_boundaries.parquet",
        "nucleus_boundaries.parquet",
        DAPI,
    ]
    qc = {
        "name": sample,
        "metadata": entry,
        "experiment": ex,
        "workbook": book.name,
        "workbook_sha256": sha(book),
        "sources": hashes(folder, files),
        "folder": folder.name,
        "orientation": orientation,
        "panel": panel,
        "marker_ids": identifiers,
        "marker_totals": counts.sum().to_dict(),
        "image_shape": meta["shape"],
        "channels": meta["channels"],
        "grid": grid.to_dict(),
        "all_um2": int(all_tissue.sum()),
        "main_um2": area,
        "islands": n,
        "main_cells": int(cells.main.sum()),
        "all_cells": len(cells),
        "n_nuclei": len(nuc),
        "absent_nuclei": int((cells.nucleus_count == 0).sum()),
        "repaired": int(cells.repaired.sum()),
        "nuclear_repairs": int(nuc.repaired.sum()),
        "assigned_genic": int(cells.transcript_counts.sum()),
        "empty_cells": int((count == 0).sum()),
        "all_median": int(count.median()),
        "software": hashes(
            ROOT,
            [
                "yummer/prepare.py",
                "yummer/plan.json",
                "src/arborst/xenium.py",
                "src/arborst/components.py",
            ],
        ),
        "files": hashes(out, ["cells.parquet", "nuclei.parquet", "support.npz", "dapi.npy"]),
        "plan": sha(HERE / "plan.json"),
    }
    writej(out / "intake.json", qc)
    print(sample, "main support", area, "cells", qc["main_cells"], "axes", orientation, flush=True)


if __name__ == "__main__":
    prepare(SAMPLES[task()])
