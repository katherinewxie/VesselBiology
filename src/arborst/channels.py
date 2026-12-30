"""Section-local predictor channels. No annotation, registration or target paths.

Only the CPU cache builder needs spatial libraries. The CUDA runtime reads
numeric tensors with NumPy and selects channels by explicit name.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from .common import digest, hash_files, output_dir, readj, require, sha, verify, writej

GENES = ("PECAM1", "CDH5", "CLDN5")
BINARY = ("blood", "lymphatic", "cell_boundary")
BASE = ("dapi", "blood", "lymphatic", "cell_boundary", "nuclear_density", *GENES)
ALTERNATES = (
    "drop_blood",
    "drop_lymphatic",
    *("thin_" + g for g in GENES),
    *("wide_" + g for g in GENES),
)
FILES = (
    "grid.json",
    "dapi.npy",
    "support.npz",
    "cells.parquet",
    "nuclei.parquet",
    "transcripts.parquet",
)


def indices(names):
    """Resolve a model's order by name, rejecting duplicate or out-of-contract inputs."""
    require(0 < len(set(names)) == len(names) and set(names) <= set(BASE), "Unexpected channels")
    return [BASE.index(k) for k in names]


def split_windows(windows, shape, tile, pilot):
    """Pilot only. Keep disjoint 60/20/20 Y strata with 32 µm guards on both cuts."""
    if not pilot:
        return {"all": windows}
    lo, hi = int(shape[0] * 0.60), int(shape[0] * 0.80)
    y = windows[:, 0]
    return {
        "train": windows[y + tile <= lo - 32],
        "validation": windows[(y >= lo + 32) & (y + tile <= hi - 32)],
        "test": windows[y >= hi + 32],
    }


def role_key(mode, role):
    require(role in ("train", "validation", "test"), "Invalid role")
    return role if mode == "pilot" else "all"


def moments(image, support):
    n = int(support.sum())
    require(n > 0, "No trainable tissue pixels")
    rows = []
    for band in image:
        values = band[support].astype(np.float64)
        require(np.isfinite(values).all(), "Nonfinite channel")
        rows.append([n, float(values.sum()), float(np.square(values).sum())])
    return rows


def normalization(records, names):
    """Pool training moments by uniquely covered tissue area, keeping binary masks unchanged."""
    require(len(records) > 0, "Missing training moments")
    idx = indices(names)
    pooled = np.sum([r["train_moments"] for r in records], axis=0, dtype=np.float64)
    require(pooled.shape == (len(BASE), 3) and (pooled[:, 0] > 0).all(), "Missing channel")
    n, total, ss = pooled[idx].T
    mean = total / n
    sd = np.sqrt(np.maximum(ss / n - mean**2, 0))
    for j, name in enumerate(names):
        if name in BINARY:
            mean[j], sd[j] = 0, 1
        elif sd[j] < 1e-8:
            # A truly zero-count measured channel remains identifiable as measured.
            sd[j] = 1
    return {"channels": list(names), "mean": mean.tolist(), "sd": sd.tolist(), "n_px": int(n[0])}


def points(xy, grid, tissue, *, strict):
    """Bin physical XY into the cell containing that point. Return excluded rows for QC."""
    xy = np.asarray(xy, dtype=float)
    require(xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), "Invalid physical XY")
    within = grid.contains(xy)
    x, y = np.floor((xy[within] - grid.origin) / grid.pitch).astype(int).T
    keep = tissue[y, x]
    excluded = int(len(xy) - keep.sum())
    require(not strict or not excluded, "Q20 transcript outside its measured tissue")
    return (y[keep], x[keep]), excluded


def gaussian_support(tissue, sigma_px):
    import cv2

    require(sigma_px > 0, "Nonpositive smoothing width")
    return cv2.GaussianBlur(
        tissue.astype(np.float32), (0, 0), sigmaX=sigma_px, borderType=cv2.BORDER_CONSTANT
    )


def log_density(yx, tissue, pitch, sigma_um, denominator=None):
    """Log1p of counts/µm² after Gaussian smoothing with tissue-edge correction."""
    import cv2

    sigma = sigma_um / pitch
    if denominator is None:
        denominator = gaussian_support(tissue, sigma)
    raw = np.zeros(tissue.shape, dtype=np.float32)
    np.add.at(raw, yx, 1 / pitch**2)
    smooth = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_CONSTANT)
    np.divide(smooth, denominator, where=tissue, out=smooth)
    smooth[~tissue] = 0
    np.log1p(smooth, out=smooth)
    return smooth


def boundaries(cells, grid, tissue):
    """Rasterize all unlabeled cell rings at one-pixel width on the shared XY grid."""
    import cv2
    import shapely

    from .profiles import polygonal

    dst = np.zeros(grid.shape, dtype=np.uint8)
    rings = []
    for g in shapely.from_wkb(cells.geometry.to_numpy()):
        for polygon in shapely.get_parts(polygonal(g)):
            if polygon.is_empty:
                continue
            for ring in (polygon.exterior, *polygon.interiors):
                xy = grid.pixel(np.asarray(ring.coords))
                rings.append(np.rint(xy * 16).astype(np.int32))
    if rings:
        cv2.polylines(dst, rings, True, 1, lineType=cv2.LINE_8, shift=4)
    dst[~tissue] = 0
    return dst


def arrays(src, section, protocol, mode):
    """Compute normal and stress-test maps solely from the isolated Xenium store."""
    import pandas as pd

    from .profiles import covered, drop_calls, lineage_masks, windows
    from .xenium import Grid

    desc = readj(src / "grid.json")
    grid = Grid(**desc["grid"])
    t = protocol["training"]
    config = protocol["grid"]
    sens = t["sensitivities"]
    require(desc["call_source"] == t["calls"], "Unexpected endothelial source")
    require(set(desc["measured"]) == set(GENES), "Incomplete panel. Direct C comparison withheld.")
    require(grid.pitch == config["pitch_um"] == 1, "Require the common 1 µm grid")
    require(tuple(t["channels"]["C"]) == BASE, "Unexpected C channel order")
    with np.load(src / "support.npz", allow_pickle=False) as a:
        tissue, forbidden = a["tissue"], a["forbidden"]
    require(
        tissue.dtype == forbidden.dtype == bool and not (forbidden & tissue).any(), "Invalid support"
    )
    tile, stride = config["tile_px"], config["stride_px"]
    wins = split_windows(
        windows(grid.shape, forbidden, tissue, tile, stride), grid.shape, tile, mode == "pilot"
    )
    ratio = sens["scale_um"] / grid.pitch
    scaled_tile, scaled_stride = round(tile * ratio), round(stride * ratio)
    scale_wins = split_windows(
        windows(grid.shape, forbidden, tissue, scaled_tile, scaled_stride),
        grid.shape,
        scaled_tile,
        mode == "pilot",
    )
    train_area = tissue & covered(grid.shape, wins[role_key(mode, "train")], tile)
    dapi = np.load(src / "dapi.npy", mmap_mode="r", allow_pickle=False)
    require(dapi.shape == tissue.shape and dapi.dtype == np.uint16, "DAPI format")
    require(not dapi[forbidden].any(), "Unmasked competing DAPI")
    cells = pd.read_parquet(src / "cells.parquet", columns=["cell_id", "geometry", "call"])
    require(set(cells.call) <= {"blood", "lymphatic", "other", "uncertain"}, "Invalid cell call")
    nuclei = pd.read_parquet(src / "nuclei.parquet", columns=["x_um", "y_um"])
    tx = pd.read_parquet(src / "transcripts.parquet", columns=["gene", "x_um", "y_um", "qv"])
    require(
        set(tx.gene) <= set(GENES) and np.isfinite(tx.qv).all() and (tx.qv >= 20).all(),
        "Invalid gene or Q score",
    )
    source = np.empty((len(BASE), *grid.shape), dtype=np.float16)
    stress = np.empty((len(ALTERNATES), *grid.shape), dtype=np.float16)
    source[0] = np.log1p(dapi.astype(np.float32))
    masks, conflicts = lineage_masks(cells, grid, tissue, return_conflicts=True)
    source[1:3] = masks
    stress[:2] = lineage_masks(
        drop_calls(cells, section, sens["call_dropout"], sens["seed"]), grid, tissue
    )
    source[3] = boundaries(cells, grid, tissue)
    sigma = t["density_sigma_um"]
    alt = sens["alternate_sigma_um"]
    normalizer = gaussian_support(tissue, sigma / grid.pitch)
    broad = gaussian_support(tissue, alt / grid.pitch)
    index, excluded = points(nuclei.to_numpy(), grid, tissue, strict=False)
    source[4] = log_density(index, tissue, grid.pitch, sigma, normalizer)
    counts = {}
    for j, gene in enumerate(GENES):
        xy = tx.loc[tx.gene == gene, ["x_um", "y_um"]].to_numpy()
        ij, _ = points(xy, grid, tissue, strict=True)
        rng = np.random.default_rng(int(digest([sens["seed"], section, gene])[:16], 16))
        keep = rng.random(len(xy)) >= sens["rna_thinning"]
        counts[gene] = {"measured": True, "n_q20": len(xy), "retained_thinning": int(keep.sum())}
        source[5 + j] = log_density(ij, tissue, grid.pitch, sigma, normalizer)
        stress[2 + j] = log_density(tuple(a[keep] for a in ij), tissue, grid.pitch, sigma, normalizer)
        stress[5 + j] = log_density(ij, tissue, grid.pitch, alt, broad)
    meta = {
        "section": section,
        "mode": mode,
        "grid": grid.to_dict(),
        "call_source": desc["call_source"],
        "channels": list(BASE),
        "alternates": list(ALTERNATES),
        "genes": counts,
        "sigma_um": sigma,
        "alternate_sigma_um": alt,
        "nuclei_in_tissue": len(nuclei) - excluded,
        "nuclei_excluded": excluded,
        "conflict_um2": int(conflicts.sum()),
        "train_moments": moments(source, train_area),
        "windows": wins,
        "scale_windows": scale_wins,
        "scale_tile_px": scaled_tile,
        "tissue_um2": int(tissue.sum()),
        "forbidden_um2": int(forbidden.sum()),
        "covered_um2": {k: int((covered(grid.shape, w, tile) & tissue).sum()) for k, w in wins.items()},
    }
    return source, stress, tissue, meta


def build(src, dst, section, protocol, mode, expected=None):
    """Verify only Xenium input hashes. This function also runs without a mounted target tree."""
    source_hashes = hash_files([src / k for k in FILES])
    if expected is not None:
        require(all(expected.get(k) == v for k, v in source_hashes.items()), "Xenium source changed")
    key = digest(
        [source_hashes, sha(__file__), sha(Path(__file__).with_name("profiles.py")), protocol, mode]
    )
    output_dir(dst)
    metadata = dst / "channels.json"
    if metadata.exists():
        m = readj(metadata)
        if key == m["key"]:
            verify(m["hashes"])
            return m
    normal, alternate, tissue, m = arrays(src, section, protocol, mode)
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        for name, a in [("x", normal), ("stress", alternate), ("tissue", tissue)]:
            np.save(Path(tmp) / (name + ".npy"), a, allow_pickle=False)
        files = [dst / p.name for p in Path(tmp).iterdir()]
        for f in files:
            os.replace(Path(tmp) / f.name, f)
    m.update(key=key, hashes=hash_files(files), source_hashes=source_hashes)
    writej(metadata, m)
    return readj(metadata)
