"""Spatial and measurement sensitivity tests. No sampling model for the two tumors."""

import cv2
import numpy as np
import pandas as pd

from arborst.common import require, sha, writej

from .core import CACHE, OUT, PLAN, ROOT, SAMPLES, check, hashes, private, task
from .tiles import STD, anatomy, frame, measure, prediction

SCALES = (100, 150, 200, 250, 300, 400)
VARIANTS = ["base", "gap2", "gap4", "strict", "immune", "dual", "held"]
DOMAIN = ["inner50", "inner100", "middle", "dense", "nuclear"]


def domains(a):
    # Change only the integration mask. Never retrace a wall at a tile or erosion boundary.
    yield "inner50", a.mask & (a.edge > 50)
    yield "inner100", a.mask & (a.edge > 100)
    yield "middle", a.mask & (a.edge > 50) & (a.edge <= 500)
    z = np.ones(a.mask.shape, np.uint8)
    x, y = np.floor(a.cells[["x_um", "y_um"]].to_numpy() - a.grid.origin).astype(int).T
    z[y, x] = 0
    yield "dense", a.mask & (cv2.distanceTransform(z, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 20)
    # Restrict to areas with local nuclear signal. The rule is scaled to the DAPI of each section.
    dapi = np.load(CACHE / a.name / "dapi.npy", mmap_mode="r")
    intensity = cv2.blur(dapi.astype(np.float32), (51, 51))
    yield "nuclear", a.mask & (intensity >= 0.25 * np.median(intensity[a.mask]))


def series(name, versions=VARIANTS, spatial=True):
    files = {}
    a = anatomy(name)
    fixed = frame(a)
    rows = []
    for v in versions:
        w = prediction(a, v, distances=(v == "base"))
        tab = measure(a, w, fixed)
        if v == "base":
            original = pd.read_csv(OUT / name / "tiles.tsv", sep="\t")
            require(np.array_equal(original.wall, tab.wall), "Different frames")
        rows.append(tab.assign(variant=v))
        path = (OUT if v == "base" else CACHE) / name / v / "receipt.json"
        files[str(path.relative_to(ROOT))] = sha(path)
        if v == "base" and spatial:
            for kind, sub in domains(a):
                rows.append(measure(a, w, frame(a, mask=sub), sub).assign(variant=kind))
            for scale in SCALES:
                for offset in (0, scale // 2):
                    if scale == STD["tile_um"] and offset == 0:
                        continue
                    tab = measure(a, w, frame(a, scale, offset))
                    rows.append(tab.assign(variant=f"grid{scale}_{offset}"))
        del w
    if spatial:
        a = anatomy(name, all_islands=True)
        w = prediction(a, "all", distances=False)
        rows.append(measure(a, w, frame(a)).assign(variant="all"))
        path = CACHE / name / "all/receipt.json"
        files[str(path.relative_to(ROOT))] = sha(path)
    return pd.concat(rows, ignore_index=True), files


def run(j):
    out = private(CACHE / "stress")
    if j < 2:
        data, receipts = series(SAMPLES[j])
    else:
        versions = [f"thin{k:02d}" for k in range(j - 2, PLAN["thinning_draws"], 4)]
        data, receipts = series(SAMPLES[0], versions, False)
    fname = f"part{j}.parquet"
    data.to_parquet(out / fname, compression="zstd", index=False)
    check(ROOT, receipts)
    writej(
        out / f"part{j}.json",
        {
            "sources": hashes(
                ROOT, ["yummer/stress.py", "yummer/tiles.py", "yummer/core.py", "yummer/plan.json"]
            ),
            "receipts": receipts,
            "measurements": hashes(out, [fname]),
        },
    )
    print(data.groupby("variant")[["area", "wall", "multi", "profiles"]].sum())


if __name__ == "__main__":
    run(task())
