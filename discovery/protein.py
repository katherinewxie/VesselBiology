"""Registered immune-protein fields and centroid neighborhoods on the method A roster.

The measurement stage takes no RNA labels, disease status or predicted vessel
distances. Pixel values are only measured inside locally supported tissue.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from arborst import qptiff as q
from arborst import warp
from arborst.common import DER, hash_files, output_dir, readj, require, sha, verify
from arborst.xenium import Grid
from refinement import records

from . import protein_checked
from . import protein_ranges as ranges

RADIUS = 4
RADII = (2, RADIUS, 6)
SHIFT_UM = 40
OFFSETS = {0: (0, 0), 1: (1, 0), 2: (-1, 0), 3: (0, 1), 4: (0, -1)}
MIN_SUPPORTED = 0.8
CHANNELS = ("cd3e", "cd45", "dapi")


def sources():
    return {
        **ranges.sources(),
        **protein_checked.sources(),
        **hash_files([Path(__file__), Path(records.__file__)]),
    }


def measure_disks(xy, origin, valid, images, radii=RADII, batch_size=1536):
    """Average pixel centers in exact physical disks with explicit missing values.

    Each grid cell covers one square micrometre. Include the containing pixel
    only if supported. Count off-image disk pixels in the missing fraction.
    No rounding of coordinates or imputation of absent fluorescence as zero.
    """
    xy = np.asarray(xy, dtype=float) - np.asarray(origin, dtype=float)
    require(xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), "Invalid XY")
    require(valid.ndim == 2 and valid.dtype == bool, "Expected boolean tissue mask")
    require(
        images and all(a.shape == valid.shape and a.dtype == np.uint16 for a in images.values()),
        "Unexpected image grid or data type",
    )
    require(radii and all(r > 0 for r in radii) and batch_size >= 1, "Invalid disk radius or batch")
    h, w = valid.shape
    out = {r: {k: np.full(len(xy), np.nan) for k in images} for r in radii}
    quality = {r: np.zeros(len(xy)) for r in radii}
    k = int(np.ceil(max(radii)))
    dy, dx = np.mgrid[-k : k + 1, -k : k + 1].reshape(2, -1)
    for first in range(0, len(xy), batch_size):
        part = slice(first, first + batch_size)
        u, v = xy[part].T
        i, j = np.floor(xy[part]).astype(np.int64).T
        centers = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        centers &= valid[j.clip(0, h - 1), i.clip(0, w - 1)]
        x = i[:, None] + dx
        y = j[:, None] + dy
        d2 = (x + 0.5 - u[:, None]) ** 2 + (y + 0.5 - v[:, None]) ** 2
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        support = inside & valid[y, x]
        values = {name: z[y, x] for name, z in images.items()}
        for r in radii:
            disk = d2 <= r**2
            keep = disk & support
            n = keep.sum(axis=1)
            fraction = n / disk.sum(axis=1).clip(min=1)
            quality[r][part] = np.where(centers, fraction, 0.0)
            use = centers & (fraction >= MIN_SUPPORTED) & (n > 0)
            for name, z in values.items():
                total = np.sum(z, axis=1, where=keep, dtype=np.float64)
                np.divide(total, n, where=use, out=out[r][name][part])
    return out, quality


def measurements(xy, origin, valid, images):
    data = {"cell_id": np.arange(len(xy), dtype=np.int64)}
    for k, offset in OFFSETS.items():
        coordinates = xy + SHIFT_UM * np.array(offset)
        radii = RADII if k == 0 else (RADIUS,)
        vals, qc = measure_disks(coordinates, origin, valid, images, radii=radii)
        for r in radii:
            suffix = f"_s{k}" if k else ("" if r == RADIUS else f"_r{r}")
            for marker in images:
                data[marker + suffix] = vals[r][marker]
            data["support" + suffix] = qc[r]
    result = pd.DataFrame(data)
    for key in [name for name in result if name.startswith("support")]:
        suffix = key[len("support") :]
        for channel in images:
            require(
                result[channel + suffix].notna().equals(result[key].ge(MIN_SUPPORTED)),
                "Disk support differs across channels",
            )
    return result


def channel_stats(z, valid):
    raw = z[valid]
    require(len(raw) > 0, "No registered tissue")
    return {
        "pixels": int(raw.size),
        "zero": int(np.sum(raw == 0)),
        "saturated": int(np.sum(raw == np.iinfo(np.uint16).max)),
        "maximum": int(raw.max()),
        "quantiles": [float(x) for x in np.percentile(raw, [1, 50, 95, 99, 99.9])],
    }


def write_plane(path, image):
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        p = Path(work) / path.name
        np.save(p, image, allow_pickle=False)
        p.replace(path)
    return sha(path)


def replay(f, row, folder):
    section, scan = row["section"], row["scan"]
    src, reg = DER / "inputs" / section, DER / "registration" / section
    info = readj(f.source(reg / "transform.json"))
    report = readj(f.source(reg / "registration.json"))["record"]
    require(
        report["section"] == section
        and report["scan"] == scan
        and info["source_akoya_level"] == ranges.LEVEL,
        "Wrong registered tissue",
    )
    transform = warp.Warp.load(f.source(reg / "transform.npz"))
    box = info["akoya_box_level0_px"]
    fixed = Grid(**info["grid_fixed"])
    require(
        readj(f.source(src / "grid.json"))["grid"] == fixed.to_dict() and fixed.pitch == 1,
        "Centroids and pixels are on different grids",
    )
    with np.load(f.source(src / "support.npz"), allow_pickle=False) as z:
        tissue = z["tissue"] & ~z["forbidden"]
    with np.load(f.source(reg / "support.npz"), allow_pickle=False) as z:
        valid = z["valid"] & tissue
    require(tissue.dtype == bool and valid.shape == tuple(fixed.shape), "Bad tissue grid")
    cells = pd.read_parquet(f.source(src / "cells.parquet"), columns=["cell_id", "x_um", "y_um"])
    require(cells.cell_id.is_unique and cells.cell_id.notna().all(), "Inconsistent cell roster")
    xy = cells[["x_um", "y_um"]].to_numpy(float)
    files, inventory = {}, {}

    def register(plane):
        raw, ori, pitch = plane
        moving = Grid(raw.shape, pitch, *ori)
        require(moving.to_dict() == info["grid_moving"], "Unmatched image geometry")
        aligned, coverage = transform.sample(raw, moving, fixed, coverage=True)
        require(not (valid & ~coverage).any(), "Invalid crop support")
        aligned[~tissue] = 0
        return aligned

    # Reconstruct a previously registered channel from raw strips, before the
    # immune signal enters analysis. This tests coordinates and transforms.
    original = [r for r in q.pieces(scan, ranges.LEVEL, "CD31") if ranges.overlaps(r, box)]
    for r in original:
        f.source(q.partpath(r))
    replayed = register(q.crop(scan, "CD31", box, ranges.LEVEL, original))
    baseline = np.load(f.source(reg / "cd31.npy"), mmap_mode="r", allow_pickle=False)
    require(np.array_equal(replayed, baseline), "Failed to recover the archived CD31 image")
    del replayed, baseline
    images = {"dapi": np.load(f.source(reg / "dapi.npy"), mmap_mode="r", allow_pickle=False)}
    for marker in ranges.MARKERS:
        runs, pins, substitutions, _ = protein_checked.validate(scan, marker, box)
        inventory.update(pins)
        with protein_checked.use_checked(substitutions):
            plane = q.crop(scan, marker, box, ranges.LEVEL, runs)
        key = marker.lower()
        images[key] = register(plane)
        del plane
        path = folder / (key + ".npy")
        files[str(path)] = write_plane(path, images[key])
    stats = {key: channel_stats(im, valid) for key, im in images.items()}
    qc = {
        "grid": fixed.to_dict(),
        "cd31_replayed": True,
        "tre_p90_um": report["tre_p90_um"],
        "images": stats,
    }
    return images, valid, xy, fixed.origin, inventory, files, qc


def run(index=None):
    start = time.monotonic()
    f, rows = ranges.roster()
    i = records.job_index(index, len(rows))
    row = rows[i]
    destination = output_dir(ranges.CACHE / row["section"])
    code = sources()
    images, valid, xy, origin, inventory, files, qc = replay(f, row, destination)
    print("Matched CD31", i, "seconds", time.monotonic() - start, flush=True)
    frame = measurements(xy, origin, valid, images)
    path = destination / "cells.parquet"
    records.parquet(frame, path)
    files[str(path)] = sha(path)
    verify({**f.inputs, **inventory, **code})
    records.seal(
        destination / "record.json",
        {
            "index": i,
            "section": row["section"],
            "scan": row["scan"],
            "code": code,
            "registered_inputs": f.inputs,
            "inventory": inventory,
            "outputs": files,
            "qc": qc,
            "centroids": len(frame),
            "measured": int(frame.cd3e.notna().sum()),
            **records.usage(start),
        },
    )
    print("Measured", i, len(frame), int(frame.cd3e.notna().sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    run(parser.parse_args().index)
