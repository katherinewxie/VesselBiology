"""Common-area local contrasts and disjoint, caliper-matched near/far tiles."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from arborst.common import require, tsv

from ...core import SAMPLES, private, task
from ...tumor.domains import STEP
from . import MARKERS, PLAN, TMP
from .analysis import finish, gradient, upstream

LOC = PLAN["local"]
TUMOR = list(MARKERS).index("tumor12") + 2


def origins(size):
    require(size % (STEP * 2) == 0, "Origins must align with tiles")
    return product([0, size // 2], repeat=2)


def blocks(x, y, size, ox=0, oy=0):
    columns = (x + ox) // size
    rows = (y + oy) // size
    return np.unique(rows * (columns.max() + 1) + columns, return_inverse=True)[1]


def aggregate(values, ids):
    groups = np.zeros((ids.max() + 1, *values.shape[1:]), "i8")
    np.add.at(groups, ids, values)
    require(np.array_equal(groups.sum(0), values.sum(0)), "Loss in spatial partition")
    return groups


def tile_arms(counts, ring=False):
    near = counts[:, 2] if ring else counts[:, :3].sum(axis=1)
    far = counts[:, 4]
    return np.stack([near, far], axis=1)


def support(values, area, genic):
    return (values[:, :, 0] >= area) & (values[:, :, 1] >= genic)


def common(values, ids):
    grouped = aggregate(values, ids)
    valid = support(grouped, LOC["min_area_um2"], LOC["min_genic"]).all(axis=1)
    obs = grouped[valid]
    weight = 2 / (1.0 / obs[:, :, 0]).sum(axis=1)
    return obs, weight


def optimize(cost, allowed):
    """Maximum admissible pair count first, minimum cost second."""
    require(
        cost.shape == allowed.shape and np.all((cost[allowed] >= 0) & (cost[allowed] <= 3.000001)),
        "Cost bound",
    )
    # One infeasible pair costs more than the largest feasible sum.
    row, col = linear_sum_assignment(np.where(allowed, cost, 4 * (min(cost.shape) + 1)))
    keep = allowed[row, col]
    require(
        int(keep.sum()) == int((maximum_bipartite_matching(csr_matrix(allowed)) >= 0).sum()),
        "Non-maximal pairing",
    )
    return row[keep], col[keep]


def pairs(x, y, values, composition=True, context=()):
    """Tile pieces are eligible only if over half the native tile belongs to the arm."""
    valid = support(values, LOC["min_tile_area_um2"], LOC["min_tile_genic"])
    require(not valid.all(axis=1).any(), "Overlapping tile arms")
    zone = blocks(x, y, LOC["pair_block_um"])
    xy = np.column_stack([x, y])
    selected = []
    for i in np.unique(zone):
        a, b = [np.flatnonzero((zone == i) & valid[:, k]) for k in [0, 1]]
        if not len(a) or not len(b):
            continue
        n = values[a, 0]
        f = values[b, 1]
        spatial = cdist(xy[a], xy[b]) / LOC["distance_um"]
        density = np.abs(np.log((n[:, 1] / n[:, 0])[:, None] / (f[:, 1] / f[:, 0]))) / np.log(
            LOC["density_ratio"]
        )
        tumor = (
            np.abs((n[:, TUMOR] / n[:, 1])[:, None] - f[:, TUMOR] / f[:, 1]) * 1e4 / LOC["tumor_caliper"]
        )
        if not composition:
            tumor = np.zeros_like(tumor)
        dimensions = [spatial, density, tumor]
        dimensions.extend(np.abs(z[a, 0, None] - z[b, 1]) for z in context)
        allowed = np.logical_and.reduce([d <= 1 for d in dimensions])
        if not allowed.any():
            continue
        cost = sum(d**2 for d in dimensions) * (3 / len(dimensions))
        u, v = optimize(cost, allowed)
        selected.extend(zip(a[u], b[v], strict=True))
    pair = np.asarray(selected)
    require(len(pair) > 0 and np.unique(pair).size == pair.size, "Insufficient disjoint pairs")
    a, b = pair.T
    require((zone[a] == zone[b]).all() and valid[a, 0].all() and valid[b, 1].all(), "Invalid pair")
    return pair, np.stack([values[a, 0], values[b, 1]], axis=1), zone[a], valid.sum(0)


def describe(name, key, all_values, obs, weights, **extra):
    w = weights / weights.sum()
    return {
        "sample": name,
        "design": key,
        "units": len(obs),
        "effective_units": 1 / (w @ w),
        "near_area_fraction": obs[:, 0, 0].sum() / all_values[:, 0, 0].sum(),
        "far_area_fraction": obs[:, 1, 0].sum() / all_values[:, 1, 0].sum(),
        "near_genic_fraction": obs[:, 0, 1].sum() / all_values[:, 0, 1].sum(),
        "far_genic_fraction": obs[:, 1, 1].sum() / all_values[:, 1, 1].sum(),
        "near_genic_um2": w @ (obs[:, 0, 1] / obs[:, 0, 0]),
        "far_genic_um2": w @ (obs[:, 1, 1] / obs[:, 1, 0]),
        "near_tumor12": w @ (obs[:, 0, TUMOR] / obs[:, 0, 1]) * 1e4,
        "far_tumor12": w @ (obs[:, 1, TUMOR] / obs[:, 1, 1]) * 1e4,
        **extra,
    }


def main(name):
    folder = private(TMP / name)
    _, cache = upstream(name, "measure", ["tiles.npz"])
    with np.load(folder / "tiles.npz") as data:
        x, y, tiles = [data[k] for k in ("x", "y", "counts")]
    gradients, designs, joined = [], [], {}
    for ring in [False, True]:
        suffix = "_ring" if ring else ""
        arms = tile_arms(tiles, ring)
        for size in LOC["field_um"]:
            for ox, oy in origins(size):
                ids = blocks(x, y, size, ox, oy)
                obs, weights = common(arms, ids)
                key = f"field{size}" + (f"_{ox}_{oy}" if ox or oy else "") + suffix
                designs.append(
                    describe(
                        name,
                        key,
                        arms,
                        obs,
                        weights,
                        unit="field",
                        width_um=size,
                        origin_x_um=-ox,
                        origin_y_um=-oy,
                        blocks=len(obs),
                        total_units=int(ids.max() + 1),
                    )
                )
                gradients.append(gradient(name, key, obs, weights=weights))
        for with_composition in [True, False]:
            key = ("matched" if with_composition else "density") + suffix
            pair, obs, ids, admitted = pairs(x, y, arms, with_composition)
            joined[key] = pair
            weights = np.ones(len(pair))
            d = np.hypot(x[pair[:, 0]] - x[pair[:, 1]], y[pair[:, 0]] - y[pair[:, 1]])
            depth = obs[:, :, 1] / obs[:, :, 0]
            burden = obs[:, :, TUMOR] * 1e4 / obs[:, :, 1]
            _, sizes = np.unique(ids, return_counts=True)
            designs.append(
                describe(
                    name,
                    key,
                    arms,
                    obs,
                    weights,
                    unit="pair",
                    width_um=STEP,
                    blocks=len(sizes),
                    effective_blocks=(sizes.sum() ** 2) / (sizes @ sizes),
                    eligible_near=int(admitted[0]),
                    eligible_far=int(admitted[1]),
                    median_distance_um=np.median(d),
                    max_distance_um=np.max(d),
                    median_density_ratio=np.median(depth.max(1) / depth.min(1)),
                    max_density_ratio=np.max(depth.max(1) / depth.min(1)),
                    median_tumor_diff=np.median(np.ptp(burden, axis=1)),
                    max_tumor_diff=np.max(np.ptp(burden, axis=1)),
                )
            )
            gradients.append(gradient(name, key, obs, weights=weights))
    direct = pd.concat(gradients, ignore_index=True)
    audit = pd.DataFrame(designs)
    np.savez_compressed(folder / "pairs.npz", **joined)
    tsv(direct, folder / "local.tsv")
    tsv(audit, folder / "support.tsv")
    finish(
        name,
        "local",
        ["local.tsv", "support.tsv", "pairs.npz"],
        cache,
        designs=len(designs),
        pairs={k: len(v) for k, v in joined.items()},
    )
    cols = ["field100", "field200", "field400", "matched", "density", "field200_ring", "matched_ring"]
    print(
        name,
        audit.set_index("design")
        .loc[
            cols,
            [
                "units",
                "effective_units",
                "blocks",
                "near_area_fraction",
                "far_area_fraction",
                "near_genic_um2",
                "far_genic_um2",
            ],
        ]
        .round(3)
        .to_string(),
        direct.pivot(index="marker", columns="design", values="fold")
        .loc[
            [
                "division",
                "IFN",
                "T_core",
                "cytotoxic",
                "myeloid",
                "Cxcl9",
                "Cxcl10",
                "Ccl2",
                "Ccr2",
                "Igf2bp1",
                "glycolysis_hypoxia",
                "matrix",
                "mural",
            ],
            cols,
        ]
        .round(3)
        .to_string(),
        sep="\n",
    )


if __name__ == "__main__":
    main(SAMPLES[task()])
