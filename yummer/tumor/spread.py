"""Check spatial spread with direct molecule positions, independent of cell segmentation."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import readj, require, sha, tsv, writej

from ..core import CACHE, raw, task
from ..molecules import index
from .domains import HERE, counts, expand, read_masks, support
from .matrices import MAIN, O, T
from .measure import load_wall
from .molecule_audit import CORE, HELD

EXTRA = readj(HERE / "checks.json")
RADII = EXTRA["radii"]


def locations(name, mask):
    src = raw(name)[0] / "transcripts.parquet"
    orig = readj(CACHE / name / "molecule/verification.json")
    require(sha(src) == orig["parquet_sha256"], "Raw coordinates changed")
    features = pd.Index(HELD + CORE)
    chunks = []
    n = 0
    for b in pq.ParquetFile(src).iter_batches(
        500000, columns=["qv", "feature_name", "is_gene", "x_location", "y_location"]
    ):
        good = (b["qv"].to_numpy() >= 20) & pc.fill_null(b["is_gene"], False).to_numpy(
            zero_copy_only=False
        )
        n += int(good.sum())
        ix = index(b["feature_name"], features)
        use = good & (ix >= 0)
        if not use.any():
            continue
        x, y = [np.floor(b[k + "_location"].to_numpy()[use]).astype(int) for k in ["x", "y"]]
        valid = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        valid[valid] = mask[y[valid], x[valid]]
        chunks.append(np.column_stack([ix[use][valid], y[valid], x[valid]]))
    require(n == orig["Q20"], "Invalid QC threshold")
    data = np.vstack(chunks)
    ref = pd.read_csv(O / name / "molecules.tsv", sep="\t").set_index("region")
    require(
        np.array_equal(
            np.bincount(data[:, 0], minlength=len(features)), ref.loc["main", features].to_numpy(int)
        ),
        "Marker location disagreement",
    )
    return {k: data[data[:, 0] == j, 1:] for j, k in enumerate(features)}


def add_dist(first, second, nxt):
    """Running first and second smallest distances across different gene symbols."""
    return np.minimum(first, nxt), np.minimum(second, np.maximum(first, nxt))


def summary(name, label, dist, m, rows, planes):
    d = dist[m]
    require(np.isfinite(d).all(), "Missing signal")
    params = {
        "sample": name,
        "source": label,
        "area": int(m.sum()),
        "mean_distance": np.mean(d, dtype=np.float64),
        "median_distance": np.median(d),
    }
    for v in RADII:
        valid = (dist <= v) & m
        params["near" + str(v)] = int(valid.sum())
        params["pct" + str(v)] = 100 * params["near" + str(v)] / params["area"]
        if v in [25, 50]:
            planes[label + "_" + str(v)] = counts(valid).astype(np.uint16)
    rows.append(params)


def distance(positive):
    require(positive.any(), "No signal")
    return cv2.distanceTransform((~positive).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def run(name):
    cv2.setNumThreads(2)
    m = expand(read_masks(name)["main"], support(name))
    coords = locations(name, m)
    rows = []
    planes = {}
    for label, genes in [("held", HELD), ("core", CORE)]:
        first = np.full(m.shape, np.inf, dtype=np.float32)
        second = first.copy()
        for key in genes:
            layer = np.zeros_like(m)
            y, x = coords[key].T
            layer[y, x] = True
            d = distance(layer)
            summary(name, key, d, m, rows, planes)
            first, second = add_dist(first, second, d)
        summary(name, label + "_one", first, m, rows, planes)
        summary(name, label + "_two", second, m, rows, planes)
    sources = {}
    for v in ["base", "held", "alternative"]:
        ids, sizes, _, _, _, path = load_wall(name, v)
        sources[v] = sha(path / "receipt.json")
        for cutoff in [1, 2, 4]:
            layer = (sizes[ids] >= cutoff) & m
            summary(name, v + "_" + str(cutoff), distance(layer), m, rows, planes)
    table = pd.DataFrame(rows)
    target = O / name / "spread.tsv"
    tsv(table, target)
    small = T / name / "spread.npz"
    np.savez_compressed(small, **planes)
    writej(
        target.with_suffix(".json"),
        {
            "sample": name,
            "boundary": sha(O / "boundary.json"),
            "plan": sha(HERE / "checks.json"),
            "program": sha(Path(__file__)),
            "inputs": sha(O / name / "molecules.tsv"),
            "predictions": sources,
            "tiles": sha(small),
            "table": sha(target),
        },
    )
    print(table[["source", "pct10", "pct25", "pct50", "pct100"]].round(2).to_string(index=False))


if __name__ == "__main__":
    run(MAIN[task()])
