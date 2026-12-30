"""Blood-only Method A. No training, optimization or selection on mouse sections."""

import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst import geometry
from arborst.common import readj, require, sha, writej
from arborst.xenium import Grid
from blood_review.predict import BloodPrediction

from .core import (
    CACHE,
    CALL_GENES,
    OUT,
    PLAN,
    ROOT,
    SAMPLES,
    calls,
    check,
    hashes,
    private,
    protocol,
    task,
)

VARIANTS = ("base", "strict", "immune", "held", "dual", "all")
SOURCES = [
    "yummer/core.py",
    "yummer/infer.py",
    "yummer/plan.json",
    "src/arborst/geometry.py",
    "src/arborst/profiles.py",
    "blood_review/predict.py",
    "configs/protocol.yaml",
    "results/geometry_lock.json",
]


def inputs(sample):
    base = CACHE / sample
    meta = readj(base / "intake.json")
    check(ROOT, meta["software"])
    check(base, meta["files"])
    grid = Grid(**meta["grid"])
    cells = pd.read_parquet(base / "cells.parquet")
    nuc = pd.read_parquet(base / "nuclei.parquet", columns=["cell_id", "geometry"])
    require(cells.cell_id.is_unique and nuc.cell_id.isin(cells.cell_id).all(), "Barcode mismatch")
    return grid, cells, nuc


def thinning(sample, cells, draw):
    medians = [
        readj(CACHE / name / "intake.json")["metadata"]["median_transcripts_per_cell"]
        for name in SAMPLES
    ]
    p = min(medians) / medians[SAMPLES.index(sample)]
    require(0 < p < 1, "Only thin the higher-depth section")
    gen = np.random.default_rng([PLAN["seed"], draw])
    data = cells[CALL_GENES].copy()
    data.loc[:, :] = gen.binomial(data.to_numpy(), p).astype(np.int32)
    return calls(data)


def section(sample, variant, grid, cells, nuc):
    with np.load(CACHE / sample / "support.npz") as z:
        mask = z["all" if variant == "all" else "main"]
    use = cells[["cell_id", "x_um", "y_um", "geometry", "repaired"]].copy()
    if variant.startswith("thin"):
        use["call"] = thinning(sample, cells, int(variant[4:]))
    else:
        use["call"] = calls(cells, "base" if variant == "all" else variant)
    if variant != "all":
        use = use[cells.main].copy()
        nuc = nuc[nuc.cell_id.isin(use.cell_id)]
    require(set(use.call) <= {"blood", "uncertain", "other"}, "Non-blood targets")
    return geometry.Section(sample, grid, use, nuc, mask, mask)


def predict(features, gap):
    """Use the original tracer with its native evidence tests and validate two blood planes."""
    original, edges = geometry.predict(features, gap, protocol())
    require(not original.masks[2:].any() and not original.ids[1].any(), "Non-blood geometry")
    result = BloodPrediction(
        original.masks[:2].copy(),
        original.unknown[:2].copy(),
        original.ids[:1].copy(),
        original.support,
        original.table,
        original.grid,
        original.section,
        original.method,
    ).check()
    return result, edges


def representative(ids):
    """A unique in-mask pixel per component, breaking ties by row-major scan."""
    points = []
    for j, sl in enumerate(ndi.find_objects(ids), 1):
        y, x = np.nonzero(ids[sl] == j)
        i = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
        points.append((x[i] + sl[1].start, y[i] + sl[0].start))
    return np.array(points, int).reshape(-1, 2)


def save(sample, variant, features, gap):
    r, edges = predict(features, gap)
    label = variant if gap == 8 else f"gap{gap}"
    out = private((OUT if label == "base" else CACHE) / sample / label)
    table = r.table.copy()
    ids = r.ids[0]
    grid = r.grid
    require(np.array_equal(table.local_id, np.arange(1, len(table) + 1)), "Nonconsecutive profile IDs")
    points = representative(ids)
    require(np.array_equal(ids[points[:, 1], points[:, 0]], table.local_id), "Anchor is not on wall")
    table[["anchor_x_um", "anchor_y_um"]] = grid.physical(points)
    raw = features.raw[0]
    wall = ids > 0
    require(
        np.allclose(
            np.bincount(ids[raw], minlength=1 + len(table))[1:], table.confidence * table.area_um2
        ),
        "Direct area differs",
    )
    require(np.isclose(wall.sum(), table.area_um2.sum()), "Wall area differs")
    require((table.n_cells >= 1).all(), "Unsupported profile")
    series = ["profiles.parquet", "maps.npz", "calls.parquet"]
    # Masks are exact at 1 µm. Store the retained evidence separately from inferences.
    np.savez_compressed(out / "maps.npz", ids=ids, raw=raw, lumen=r.masks[1], unknown=r.unknown[0])
    table.to_parquet(out / "profiles.parquet", index=False, compression="zstd")
    features.cells[["cell_id", "call"]].to_parquet(
        out / "calls.parquet", index=False, compression="zstd"
    )
    if label == "base":
        edges.to_parquet(out / "edges.parquet", index=False, compression="zstd")
        features.properties.to_parquet(out / "nodes.parquet", index=False, compression="zstd")
        series += ["edges.parquet", "nodes.parquet"]
    summaries = {
        "name": sample,
        "variant": label,
        "grid": grid.to_dict(),
        "gap": gap,
        "n_calls": int((features.cells.call == "blood").sum()),
        "n_ambiguous": int((features.cells.call == "uncertain").sum()),
        "n_profiles": len(table),
        "n_multi": int((table.n_cells >= 2).sum()),
        "n_truncated": int(table.truncated.sum()),
        "n_openings": int(table.visible_lumen.sum()),
        "n_caliber": int(table.caliber_um.notna().sum()),
        "n_edges": len(edges),
        "n_adding": int((edges.added_um2 > 0).sum()),
        "edge_reasons": edges.reason.value_counts().to_dict(),
        "support_um2": int(r.support.sum()),
        "wall_um2": int(wall.sum()),
        "unknown_um2": int((r.unknown[0] & r.support).sum()),
        "direct_um2": int((wall & raw).sum()),
        "polygon_um2": int(raw.sum()),
        "contour_um": float(table.length_um.sum()),
        "inputs": sha(CACHE / sample / "intake.json"),
        "code": hashes(ROOT, SOURCES),
        "files": hashes(out, series),
        "job": os.environ.get("SLURM_JOB_ID"),
    }
    writej(out / "receipt.json", summaries)
    print(sample, label, summaries["n_calls"], len(table), int(wall.sum()), int(r.support.sum()))


def run(index):
    if index < 2 * len(VARIANTS):
        sample, variant = SAMPLES[index % 2], VARIANTS[index // 2]
    else:
        draw = index - 2 * len(VARIANTS)
        require(0 <= draw < PLAN["thinning_draws"], "Thinning index")
        sample, variant = SAMPLES[0], f"thin{draw:02d}"
    data = section(sample, variant, *inputs(sample))
    print(sample, variant, data.cells.call.value_counts().to_dict())
    features = geometry.build_features(data, protocol())
    for gap in [8, 4, 2] if variant == "base" else [8]:
        save(sample, variant, features, gap)


if __name__ == "__main__":
    run(task())
