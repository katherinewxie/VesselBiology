"""Measure distances on an identical pre-existing domain, with no tissue outcomes."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import shapely as sg
from scipy.spatial import cKDTree

from arborst.common import digest, writej
from biology import allocation, geometry

from .freeze import CACHE, OUT, check, read, require, sha

SPEC = Path(__file__).with_name("distance.json")
BASE = CACHE / "distance"
COMPARISONS = {"wall_polygon": (0, 1), "wall_center": (0, 2), "polygon_center": (1, 2)}


def plan():
    check()
    spec = read(SPEC)
    require(
        spec["prior"] == sha(SPEC.with_name("arcs.json")) == read(OUT / "arcs.json")["plan"],
        "Unexpected arc specification",
    )
    return spec


def summary(x, y):
    n = len(x)
    require(
        n == len(y) and n > 0 and np.isfinite(x).all() and np.isfinite(y).all(), "Bad distance support"
    )
    k = (n + 9) // 10

    def tail(a):
        # Stable sort preserves row-major tie order, even after masking.
        order = np.argsort(-a, kind="stable")[:k]
        z = np.zeros(n, bool)
        z[order] = True
        return z

    return np.array(
        [
            n,
            k,
            np.count_nonzero(tail(x) & tail(y)),
            np.count_nonzero((x <= 40) ^ (y <= 40)),
            np.count_nonzero(np.abs(x - y) > 5),
            np.count_nonzero(np.abs(x - y) > 10),
        ],
        np.int64,
    )


def pooled(rows):
    n, k, both, changed, more5, more10 = [int(i) for i in np.sum(rows, axis=0)]
    return {
        "n": n,
        "tail": k,
        "shared": both,
        "shared_fraction": both / k,
        "band_changes": changed,
        "band_change_fraction": changed / n,
        "over_5um": more5,
        "over_10um": more10,
    }


def component_queries(points, components, pxy, pcomponent, pg=None):
    # Keep all components separated. A missing centroid never leads to cross-component borrowing.
    result = np.full((len(points), 2), np.nan)
    for c in np.unique(components):
        take = np.flatnonzero(components == c)
        loc = np.flatnonzero(pcomponent == c)
        if not len(loc):
            continue
        pos = points[take]
        result[take, 1] = cKDTree(pxy[loc]).query(pos)[0]
        if pg is None:
            continue
        tree = sg.STRtree(pg[loc])
        q = sg.points(pos)
        ids = tree.nearest(q)
        result[take, 0] = sg.distance(q, pg[loc[ids]])
        # Independent nearest-neighbor check on a systematic subset of query sites.
        for ix in np.arange(0, len(q), len(q) // 16 + 1):
            brute = [sg.distance(q[ix], pg[loc]).min(), np.linalg.norm(pos[ix] - pxy[loc], axis=1).min()]
            require(np.allclose(brute, result[take[ix]], rtol=1e-10, atol=1e-9), "Wrong distance")
    return result


def tile_values(y, x, values, shape, spec):
    w = spec["tile_um"]
    m = spec["grid_um"]
    require(w % m == 0, "Inexact support fraction")
    codes = y // w * ((shape[1] + w - 1) // w) + x // w
    ids = np.argsort(codes, kind="stable")
    _, start, count = np.unique(codes[ids], return_index=True, return_counts=True)
    return np.array(
        [
            np.percentile(values[ids[a : a + n]], 90, axis=0)
            for a, n in zip(start, count, strict=True)
            if 2 * n >= (w // m) ** 2
        ]
    ).reshape(-1, 3)


def measure(part, calls, off, spec, idx):
    m = spec["grid_um"]
    y, x = np.nonzero(part.labels[off::m, off::m])
    y, x = y * m + off, x * m + off
    xy = part.coords(y, x)
    q = part.query(xy)
    n = xy.shape[0]
    active = q.owner >= 0
    xy = xy[active]
    comp = q.component[active]
    pxy = calls[["x_um", "y_um"]].to_numpy(float)
    pg = sg.from_wkb(calls.geometry.to_numpy())
    pc = part.query(pxy).component
    require(sg.is_valid(pg).all() and (sg.area(pg) > 0).all(), "Invalid blood polygons")
    result = component_queries(xy, comp, pxy, pc, pg)
    eligible = (result[:, 0] > 0) & (result[:, 1] > 0)
    vals = np.c_[q.distance[active], result][eligible]
    points, labels = xy[eligible], comp[eligible]
    tiles = tile_values(y[active][eligible], x[active][eligible], vals, part.labels.shape, spec)
    rows = [summary(vals[:, a], vals[:, b]) for a, b in COMPARISONS.values()]
    excluded = [n, active.sum(), np.isnan(result[:, 1]).sum(), np.sum(result[:, 0] == 0), len(vals)]
    require(sum(excluded[2:]) == excluded[1], "Eligibility not accounted for")
    # Same draws at either origin. Remove calls from those with centroids on support.
    pool = np.flatnonzero(pc > 0)
    ndrop = math.floor(len(pool) * spec["loss"] + 0.5)
    losses = []
    for iteration in range(spec["draws"]):
        rng = np.random.default_rng([spec["seed"], idx, iteration])
        take = np.ones(len(pc), bool)
        take[rng.choice(pool, size=ndrop, replace=False)] = False
        dist = component_queries(points, labels, pxy[take], pc[take])[:, 1]
        use = np.isfinite(dist)
        require((dist[use] >= vals[use, 2] - 1e-9).all(), "Distances decreased under dropout")
        losses.append(summary(vals[use, 2], dist[use]))
    return vals, tiles, rows, excluded, losses, [len(pool), ndrop]


def run(i):
    os.umask(0o077)
    spec = plan()
    frozen, roster, _ = allocation.setup()
    row = roster[i]
    section = row["section"]
    profiles, _, domain, origin = allocation.load(frozen, row)
    part = geometry.Partition(profiles, domain, section=section, origin_um=origin)
    path = frozen.source(f"data/derived/inputs/{section}/cells.parquet")
    cells = pd.read_parquet(
        path, columns=["call", "geometry", "x_um", "y_um"], filters=[("call", "=", "blood")]
    )
    require(cells.call.eq("blood").all(), "Invalid cell type")
    BASE.mkdir(exist_ok=True, parents=True)
    for off in spec["offsets_at_1um_pixels"]:
        vals, tiles, rows, excluded, losses, drop = measure(part, cells, off, spec, i)
        path = BASE / f"{i}-{off}.npz"
        np.savez_compressed(
            path, vals=vals, tiles=tiles, rows=rows, excluded=excluded, losses=losses, drop=drop
        )
        writej(
            path.with_suffix(".json"),
            {
                "id": i,
                "off": off,
                "section": section,
                "code": sha(__file__),
                "plan": sha(SPEC),
                "data": sha(path),
                "sources": digest(frozen.inputs),
            },
        )
        print("Lattice", off, "index", i, "sites", len(vals), "tiles", len(tiles))


def quant(x):
    return np.percentile(x, [50, 90, 95, 99], axis=0).tolist()


def assemble(roster, off, spec):
    results = []
    receipts = []
    for i, row in enumerate(roster):
        path = BASE / f"{i}-{off}.npz"
        r = read(path.with_suffix(".json"))
        require(
            r["id"] == i
            and r["off"] == off
            and r["section"] == row["section"]
            and r["code"] == sha(__file__)
            and r["plan"] == sha(SPEC)
            and r["data"] == sha(path),
            "Inputs changed",
        )
        with np.load(path, allow_pickle=False) as z:
            results.append(dict(z))
        receipts.append(r["sources"])
    vals, tiles = (np.concatenate([r[k] for r in results]) for k in ["vals", "tiles"])
    excluded = np.sum([r["excluded"] for r in results], axis=0)
    require(len(vals) == excluded[-1] and vals.min() > 0, "Inconsistent denominator")
    pooled_stats = {}
    for ix, (name, (a, b)) in enumerate(COMPARISONS.items()):
        pooled_stats[name] = {
            **pooled([r["rows"][ix] for r in results]),
            "abs_um": quant(np.abs(vals[:, a] - vals[:, b])),
            "tile_abs_um": quant(np.abs(tiles[:, a] - tiles[:, b])),
            "tile_rank_corr": float(pd.Series(tiles[:, a]).rank().corr(pd.Series(tiles[:, b]).rank())),
            "per_section_shared_min_median_max": np.percentile(
                [r["rows"][ix, 2] / r["rows"][ix, 1] for r in results], [0, 50, 100]
            ).tolist(),
        }
    losses = [pooled([r["losses"][idx] for r in results]) for idx in range(spec["draws"])]
    return {
        "offset": off,
        "counts": dict(
            zip(
                ["support", "wall_usable", "no_center", "cell_footprint", "common"],
                excluded.tolist(),
                strict=True,
            )
        ),
        "tiles": len(tiles),
        "distance_um": quant(vals),
        "tile_p90_um": quant(tiles),
        "sources": digest(receipts),
        "comparison": pooled_stats,
        "centers_and_removed": np.sum([r["drop"] for r in results], axis=0).tolist(),
        "loss_min_median_max": {
            k: np.percentile([r[k] for r in losses], [0, 50, 100]).tolist()
            for k in ("n", "shared_fraction", "band_change_fraction", "over_5um")
        },
    }


def collect():
    spec = plan()
    _, roster, _ = allocation.setup()
    out = {
        "scope": spec["scope"],
        "plan": sha(SPEC),
        "code": sha(__file__),
        "sections": len(roster),
        "people": len({r["donor"] for r in roster}),
        "distance_columns": ["outer wall", "blood polygon", "blood centroid"],
        "percentiles": [50, 90, 95, 99],
        "grids": [assemble(roster, off, spec) for off in spec["offsets_at_1um_pixels"]],
        "patient_effects": False,
    }
    target = OUT / "distance.json"
    if target.exists():
        require(read(target) == out, "Different geometric discrepancies")
    else:
        writej(target, out)
    print("Checked distances", sha(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
