"""Audit and extract cell, nuclear and unsegmented counts from the original Xenium run."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

if __package__:
    from . import common, inputs
else:
    import common
    import inputs

KEYS = ("total", *common.GENES)
REQUIRED_COLUMNS = [
    "cell_id",
    "overlaps_nucleus",
    "feature_name",
    "x_location",
    "y_location",
    "qv",
    "is_gene",
    "codeword_index",
]


def matrix_and_cells(folder, exp, panel):
    with h5py.File(folder / "cell_feature_matrix.h5") as f:
        m = f["matrix"]
        # The vendor stores features by cells in CSC. Its transpose is cell-major CSR.
        x = sp.csr_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:][::-1])
        names, ids, kinds = (m["features/" + k][:].astype(str) for k in ("name", "id", "feature_type"))
        bc = pd.Index(m["barcodes"][:].astype(str))
    inputs.validate_matrix(folder, x, names, ids, kinds, bc, exp, panel)
    counts = {
        "total": ("Gene Expression", "transcript_counts"),
        "genomic": ("Genomic Control", "genomic_control_counts"),
        "negprobe": ("Negative Control Probe", "control_probe_counts"),
    }
    cols = [
        "cell_id",
        "x_centroid",
        "y_centroid",
        "cell_area",
        "total_counts",
        *[v[1] for v in counts.values()],
    ]
    cells = pq.read_table(folder / "cells.parquet", columns=cols, use_threads=False).to_pandas()
    cluster = pd.read_csv(folder / inputs.GRAPH, index_col="Barcode")["Cluster"]
    c, cl = inputs.align_cells(cells.set_index("cell_id"), cluster, bc)
    inputs.require(
        np.array_equal(x.sum(axis=1).A1, c.total_counts), "H5 cell totals disagree with Parquet"
    )
    t = pd.DataFrame({"x": c.x_centroid.values, "y": c.y_centroid.values, "area": c.cell_area.values})
    inputs.require(np.isfinite(t.values).all() and t.area.gt(0).all(), "Invalid cell geometry")
    for k, (kind, column) in counts.items():
        t[k] = x[:, kinds == kind].sum(axis=1).A1
        inputs.require(np.array_equal(t[k], c[column]), f"H5 and cell Parquet disagree on {k}")
    t["cluster"] = cl.values
    gene = kinds == "Gene Expression"
    genes = pd.Index(names[gene])
    sums = np.asarray(x.sum(axis=0)).ravel()
    for g in common.GENES:
        t[g] = x[:, gene & (names == g)].sum(axis=1).A1
    background = {
        "bg_genomic_mean": sums[kinds == "Genomic Control"].mean(),
        "bg_genomic_max": sums[kinds == "Genomic Control"].max(),
        "bg_negprobe": sums[kinds == "Negative Control Probe"].mean(),
        "bg_negcode": sums[kinds == "Negative Control Codeword"].mean(),
    }
    return t, x[:, gene].astype(np.float32), genes, bc, sums[gene], background


def codes(arr, index, cells=False):
    """Encode a batch by dictionary. Only the explicit UNASSIGNED tag can miss a cell."""
    a = pc.dictionary_encode(arr)
    inputs.require(not a.null_count, "Null cell or gene key")
    keys = np.asarray(a.dictionary.to_pylist(), dtype=str)
    loc = index.get_indexer(keys)
    valid = (loc >= 0) | (cells & (keys == "UNASSIGNED"))
    inputs.require(valid.all(), "Unknown transcript cell or gene")
    return loc[a.indices.to_numpy()]


def recount(stream, table, genes, bc, gene_totals, panel, exp):
    """Check all per-cell totals, all gene totals and both target counts for every cell."""
    n = len(table)
    nuc = {k: np.zeros(n, dtype=float) for k in KEYS}
    assigned = {k: np.zeros(n, dtype=np.int64) for k in KEYS}
    per_gene = np.zeros(len(genes), dtype=np.int64)
    bins = {k: pd.Series(dtype=float) for k in KEYS}
    allc = dict.fromkeys(KEYS, 0)
    lowq = dict.fromkeys(common.GENES, 0)
    total = 0
    for chunk in stream.iter_batches(1_000_000, columns=REQUIRED_COLUMNS, use_threads=False):
        batch = chunk.filter(pc.fill_null(chunk["is_gene"], False))
        total += len(batch)
        feature = codes(batch["feature_name"], genes)
        quality = batch["qv"].to_numpy()
        inputs.require(np.isfinite(quality).all(), "Non-finite transcript quality")
        good = quality >= 20
        for g in common.GENES:
            selected = feature == genes.get_loc(g)
            lowq[g] += int((selected & ~good).sum())
            words = batch["codeword_index"].to_numpy()[selected]
            inputs.require(
                np.isin(words, panel["targets"][g]["codewords"]).all(),
                f"Unexpected codeword for {g}",
            )
        if not good.any():
            continue
        b = batch.filter(good)
        feature = feature[good]
        cell = codes(b["cell_id"], bc, cells=True)
        valid = cell >= 0
        per_gene += np.bincount(feature[valid], minlength=len(genes))
        coords = [np.floor(b[k].to_numpy() / common.BIN) for k in ("x_location", "y_location")]
        inputs.require(
            all(np.isfinite(x).all() and (x >= 0).all() and (x < 100000).all() for x in coords),
            "Invalid spatial bin",
        )
        key = coords[0].astype(np.int64) * 100000 + coords[1].astype(np.int64)
        nuclear = b["overlaps_nucleus"].to_numpy() == 1
        for k in KEYS:
            mask = np.ones(len(b), bool) if k == "total" else feature == genes.get_loc(k)
            allc[k] += int(mask.sum())
            assigned[k] += np.bincount(cell[mask & valid], minlength=n)
            nuc[k] += np.bincount(cell[mask & valid & nuclear], minlength=n)
            u, v = np.unique(key[mask], return_counts=True)
            bins[k] = bins[k].add(pd.Series(v, u), fill_value=0)
    inputs.require(
        total == exp["num_transcripts"]
        and allc["total"] == exp["num_transcripts_high_quality"]
        and abs(table.total.sum() / allc["total"] - exp["fraction_transcripts_assigned"]) < 1e-8
        and np.array_equal(per_gene, gene_totals),
        "Q20 totals disagree with experiment metadata or H5 gene counts",
    )
    grid = pd.DataFrame(bins).fillna(0)
    for k in KEYS:
        inputs.require(
            np.array_equal(assigned[k], table[k]) and grid[k].sum() == allc[k],
            f"Transcript assignments or map totals disagree for {k}",
        )
        table["nuc_" + k] = nuc[k]
    grid["bx"], grid["by"] = grid.index // 100000, grid.index % 100000
    return grid, allc, lowq


def run(args):
    region, folder, exp, panel, cache = args
    t, matrix, genes, bc, totals, background = matrix_and_cells(folder, exp, panel)
    # Hash the same in-memory Parquet bytes that are decoded below. This avoids a second
    # network read of the largest source. Release the buffer before compressing outputs.
    data = (folder / "transcripts.parquet").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    with pq.ParquetFile(pa.BufferReader(data)) as stream:
        grid, allc, lowq = recount(stream, t, genes, bc, totals, panel, exp)
    del data, stream
    hashes = {
        name: digest if name == "transcripts.parquet" else inputs.sha(folder / name)
        for name in inputs.SOURCES
    }
    inputs.require(hashes["gene_panel.json"] == panel["sha256"], "Changed panel during extraction")
    t.to_parquet(cache / f"{region}.cells.parquet")
    grid.to_parquet(cache / f"{region}.bins.parquet")
    sp.save_npz(cache / f"{region}.npz", matrix)
    counts = {
        **{f"tx_{k}": v for k, v in allc.items()},
        **{f"lowq_{k}": v for k, v in lowq.items()},
        **{f"cell_{g}": int(t[g].sum()) for g in common.GENES},
        "cell_total": int(t.total.sum()),
    }
    row = {"region": region, "cells": len(t), **counts, **background}
    counts.update({f"nuc_{k}": int(t[f"nuc_{k}"].sum()) for k in KEYS})
    counts.update(cells50=int((t.total >= common.MIN_TX).sum()), unclustered=int((t.cluster == 0).sum()))
    return row, {"source_sha256": hashes, "counts": counts}


def main():
    sources, genes, audit = inputs.catalog(common.DATA, common.SAMPLES)
    cache, out = common.CACHE, common.OUT
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", "6"))))
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(run, [(*source, cache) for source in sources]))
    rows, totals = [], Counter()
    for row, detail in results:
        audit["sections"][row["region"]].update(detail)
        totals.update(detail["counts"])
        totals["cells"] += row["cells"]
        rows.append(row)
    # The only writer of the shared name vector runs after all 15 axis checks succeed.
    np.save(cache / "genes.npy", genes, allow_pickle=False)
    table = pd.DataFrame(rows)
    path = out / "extraction.tsv"
    table.to_csv(path, sep="\t", index=False)
    audit.update(
        schema_version=1,
        status="verified",
        totals=dict(totals),
        extraction_sha256=inputs.sha(path),
        code_sha256={
            p.name: inputs.sha(p) for p in map(Path, [common.__file__, inputs.__file__, __file__])
        },
        units={
            "tx": "All Q20 gene transcripts including unassigned",
            "cell": "Cell-assigned Q20",
            "nuc": "Assigned Q20 overlapping a nucleus",
            "lowq": "Gene transcripts below Q20",
        },
    )
    (out / "inputs.json").write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(table.T.to_string(), flush=True)


if __name__ == "__main__":
    main()
