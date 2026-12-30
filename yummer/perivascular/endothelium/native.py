"""Check all selected counts against Q20 molecules and test assignment near segment edges."""

import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, writej

from ...core import CACHE, OUT, ROOT, SAMPLES, raw, task
from ...molecules import index
from ...native import blocks
from .common import WORKDIR, P, mkdir, signed, source


def masks(name, c, path):
    n = len(c)
    info = readj(CACHE / name / "intake.json")
    pitch = P["pixel_pitch_um"]
    require(info["experiment"]["pixel_size"] == pitch, "Native pitch")
    with ZipFile(path) as archive:
        shape = json.loads(archive.read("masks/1/.zarray"))["shape"]
        require(shape == info["image_shape"], "Native shape")
        _, _, trans = next(blocks(archive, "masks/homogeneous_transform"))
        require(np.allclose(trans, np.diag([1 / pitch, 1 / pitch, 1, 1])), "Mask transform")
        ids = np.zeros((n, 2), dtype=np.uint32)
        for y, x, t in blocks(archive, "cell_id"):
            ids[y : y + len(t), x : x + t.shape[1]] = t
        barcode = ["".join(chr(97 + int(k, 16)) for k in f"{v:08x}") + f"-{suffix}" for v, suffix in ids]
        mapping = pd.Index(barcode).get_indexer(c.cell_id) + 1
        require(np.array_equal(np.sort(mapping), np.arange(1, n + 1)), "Mask key mismatch")
        area = np.zeros(n + 1, np.int64)
        mask = np.zeros(shape, dtype=np.uint32)
        for y, x, t in blocks(archive, "masks/1"):
            mask[y : y + len(t), x : x + t.shape[1]] = t
            area += np.bincount(t.ravel(), minlength=n + 1)
    err = np.abs(area[mapping] * (pitch**2) - c.area_um2.to_numpy())
    require(err.max() < 0.001, "Mask calibration")
    return mask, mapping, float(err.max())


def inside(mask, x, y, wanted, radius):
    """Native pixels in a closed disk must all be owned by the assigned segment."""
    ny, nx = mask.shape
    on = (x >= 0) & (y >= 0) & (x < nx) & (y < ny)
    ok = on.copy()
    ok[on] = mask[y[on], x[on]] == wanted[on]
    check = ok & (x >= radius) & (y >= radius) & (x < nx - radius) & (y < ny - radius)
    take = np.flatnonzero(check)
    a, b, v = x[take], y[take], wanted[take]
    keep = np.ones(len(take), dtype=bool)
    for j in range(-radius, radius + 1):
        for i in range(-radius, radius + 1):
            if 0 < i * i + j * j <= radius**2:
                keep &= mask[b + j, a + i] == v
    check[take] = keep
    return ok, check


def run(name):
    mkdir()
    x, c, g, _, base, files = source(name)
    files.extend([Path(__file__), ROOT / "yummer/native.py", ROOT / "yummer/molecules.py"])
    use = base & c.region.to_numpy()
    ids = pd.Index(c.cell_id)
    eligible = np.full(len(c) + 1, -1, dtype=np.int32)
    eligible[use.nonzero()[0]] = np.arange(use.sum())
    expected = x[use].toarray()
    del x
    folder = raw(name)[0]
    evidence = readj(OUT / name / "evidence.json")
    masks_sha = sha(folder / "cells.zarr.zip")
    require(masks_sha == evidence["native"]["segmentation_sha256"], "Native archive digest")
    mask, labels, error = masks(name, c, folder / "cells.zarr.zip")
    buf = (folder / "transcripts.parquet").read_bytes()
    src = hashlib.sha256(buf).hexdigest()
    require(src == evidence["molecules"]["parquet_sha256"], "Changed feature release")
    f = pq.ParquetFile(pa.BufferReader(buf))
    print(
        name, len(c), int(use.sum()), f.metadata.num_rows, "Native and RNA hashes verified", flush=True
    )
    cols = ["qv", "is_gene", "x_location", "y_location", "cell_id", "feature_name", "overlaps_nucleus"]
    counts = {
        k: np.zeros_like(expected, dtype=np.int32)
        for k in ["Q20", "Q30", "nuclear", "interior", "nuclear_interior"]
    }
    total = own = 0
    for part in f.iter_batches(500000, columns=cols, use_threads=False):
        high = (part["qv"].to_numpy() >= 20) & pc.fill_null(part["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        q = part.filter(high)
        total += len(q)
        row = index(q["cell_id"], ids, allow_unassigned=True)
        ix = eligible[row]
        kk = ix >= 0
        a = ix[kk]
        selected = q.filter(kk)
        if not len(selected):
            continue
        b = index(selected["feature_name"], g)
        require(min(b) >= 0, "Unknown molecule")
        x, y = [
            np.floor(selected[f"{k}_location"].to_numpy().astype(float) / P["pixel_pitch_um"]).astype(
                np.int32
            )
            for k in ["x", "y"]
        ]
        ok, inside_mask = inside(mask, x, y, labels[row[kk]], P["erosion_pixels"])
        own += int(ok.sum())
        nuclear = selected["overlaps_nucleus"].to_numpy() > 0
        high = selected["qv"].to_numpy() >= 30
        np.add.at(counts["Q20"], (a, b), 1)
        for key, cond in [
            ("Q30", high),
            ("nuclear", nuclear),
            ("interior", high & inside_mask),
            ("nuclear_interior", high & inside_mask & nuclear),
        ]:
            np.add.at(counts[key], (a[cond], b[cond]), 1)
    require(total == evidence["molecules"]["Q20"], "Incomplete source")
    require(np.array_equal(counts["Q20"], expected), "Q20 per-cell matrix mismatch")
    require(own >= 0.9 * expected.sum(), "Review raster alignment")
    require(all((v <= expected).all() and v.sum() > 0 for v in counts.values()), "Invalid subset")
    dest = WORKDIR / f"{name}_native.npz"
    np.savez_compressed(dest, cells=np.flatnonzero(use), genes=g.to_numpy(dtype=str), **counts)
    details = {
        "name": name,
        "total": total,
        "owned_center": own,
        "area_error_um2": error,
        "counts": {k: int(v.sum()) for k, v in counts.items()},
        "job": os.environ["SLURM_JOB_ID"],
    }
    print(details)
    writej(
        WORKDIR / f"{name}_native.json",
        {
            **details,
            "raw": {"transcripts.parquet": src, "cells.zarr.zip": masks_sha},
            "files": signed([dest]),
            "inputs": signed(files),
        },
    )


if __name__ == "__main__":
    run(SAMPLES[task()])
