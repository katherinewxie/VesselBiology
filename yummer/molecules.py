"""Independent assignment check and location of genes left out of blood calling."""

import cv2
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, writej
from arborst.xenium import Grid

from .core import CACHE, CHECKS, GENES, OUT, ROOT, SAMPLES, check, hashes, private, raw, task


def index(arr, ix, allow_unassigned=False):
    enc = pc.dictionary_encode(arr)
    keys = np.array(enc.dictionary.to_pylist())
    codes = ix.get_indexer(keys)
    if allow_unassigned:
        require(((codes >= 0) | (keys == "UNASSIGNED")).all(), "Unrecognized cell keys")
    require(not enc.null_count, "Unexpected null")
    return codes[enc.indices.to_numpy()]


def replay(sample):
    base = CACHE / sample
    out = private(base / "molecule")
    meta = readj(base / "intake.json")
    cells = pd.read_parquet(base / "cells.parquet", columns=["cell_id", "transcript_counts", *GENES])
    source = raw(sample)[0] / "transcripts.parquet"
    counts = np.zeros((len(cells), len(GENES)), np.int32)
    totals = np.zeros(len(cells), np.int64)
    cell_idx, genes = pd.Index(cells.cell_id), pd.Index(GENES)
    grid = Grid(**meta["grid"])
    prediction = OUT / sample / "base"
    check(prediction, readj(prediction / "receipt.json")["files"])
    with np.load(base / "support.npz") as z:
        mask = z["main"]
    with np.load(prediction / "maps.npz") as z:
        wall, poly = z["ids"] > 0, z["raw"]
    d = cv2.distanceTransform((~wall).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Non-overlapping 1 µm areas, 0 excluded. Compare with nearby tissue in the same region.
    classes = np.select([~mask, wall & poly, wall, (d >= 10) & (d < 30)], [0, 1, 2, 3], 4).astype(
        np.uint8
    )
    lookup = np.zeros(len(genes) + 1, int)
    lookup[genes.get_indexer(CHECKS["held"])] = 1
    lookup[genes.get_indexer(CHECKS["auxiliary"])] = 2
    freq = np.zeros((5, 3, 2), np.int64)
    file = pq.ParquetFile(source)
    columns = ["cell_id", "feature_name", "x_location", "y_location", "qv", "is_gene"]
    good_n = n = 0
    for batch in file.iter_batches(300000, columns=columns, use_threads=False):
        ok = (batch["qv"].to_numpy() >= 20) & pc.fill_null(batch["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        chosen = batch.filter(ok)
        n += len(batch)
        good_n += len(chosen)
        i = index(chosen["cell_id"], cell_idx, True)
        g = index(chosen["feature_name"], genes)
        assigned = i >= 0
        totals += np.bincount(i[assigned], minlength=len(totals))
        take = assigned & (g >= 0)
        np.add.at(counts, (i[take], g[take]), 1)
        xy = np.column_stack([chosen[c].to_numpy() for c in ["x_location", "y_location"]])
        valid = grid.contains(xy)
        x, y = np.floor((xy[valid] - grid.origin) / grid.pitch).astype(int).T
        zone = np.zeros(len(i), np.int64)
        zone[valid] = classes[y, x]
        freq += np.bincount(zone * 6 + lookup[g] * 2 + assigned, minlength=30).reshape(freq.shape)
    require(int(freq.sum()) == good_n == meta["experiment"]["num_transcripts_high_quality"], "Q20 total")
    require(np.array_equal(totals, cells.transcript_counts), "Q20 per-cell transcript count changed")
    require(np.array_equal(counts, cells[GENES].to_numpy()), "Marker assignments differ from H5")
    record = {
        "sample": sample,
        "parquet_sha256": sha(source),
        "input": sha(base / "intake.json"),
        "code": hashes(ROOT, ["yummer/molecules.py", "yummer/core.py", "yummer/plan.json"]),
        "prediction": sha(prediction / "receipt.json"),
        "rows": n,
        "Q20": good_n,
        "assigned": int(totals.sum()),
        "marker_cell_checks": int(counts.size),
        "areas_um2": np.bincount(classes.ravel(), minlength=5),
        "zones": ["outside", "direct", "added", "10-30", "remainder"],
        "features": ["other", "held", "auxiliary"],
        "status": ["unassigned", "assigned"],
        "counts": freq,
    }
    writej(out / "verification.json", record)
    print(sample, "Q20 verified", good_n, freq.tolist())


if __name__ == "__main__":
    replay(SAMPLES[task()])
