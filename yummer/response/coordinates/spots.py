"""Conditional contrasts in T-marker-rich and nearby marker-negative squares within each section."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from arborst.common import require, sha, tsv, writej

from ...core import SAMPLES, hashes, task
from . import HERE, RAW_CACHE, RESULTS
from .aggregate import GROUPS, PLAN, SPOTS, grouped, load_main, offsets, ratio
from .coverage import eligibility


def assignment(admissible, distances):
    """A single extra unmatched edge costs more than all valid costs combined."""
    require(admissible.shape == distances.shape and np.isfinite(distances).all(), "Bad edge grid")
    penalty = (1 + min(admissible.shape)) * (1 + distances.max(initial=0))
    i, j = linear_sum_assignment(np.where(admissible, distances, penalty))
    ok = admissible[i, j]
    best = maximum_bipartite_matching(csr_matrix(admissible), "column")
    require(ok.sum() == (best >= 0).sum(), "Pairing cardinality")
    return i[ok], j[ok]


def pair(f, rich, empty, width, myeloid=False):
    """Independent assignments within disjoint 400 µm blocks, indexed by square center."""
    center = f[["y", "x"]].to_numpy() + width / 2
    grid = np.floor(center / SPOTS["block_um"]).astype(int)
    _, block = np.unique(grid, return_inverse=True, axis=0)
    block = block.ravel()
    density = np.log(np.maximum(f.genic.to_numpy(), 1) / f.area.to_numpy())
    rates = 1e4 / np.maximum(1, f.genic.to_numpy())
    values = [
        density / np.log(SPOTS["max_density_ratio"]),
        f.tumor12.to_numpy() * rates / SPOTS["max_tumor_per10k_difference"],
    ]
    if myeloid:
        values.append(f.myeloid.to_numpy() * rates / SPOTS["max_myeloid_per10k_difference"])
    scaled = np.column_stack(values)
    out = []
    possible = 0
    for unit in np.unique(block[rich]):
        r, c = (np.flatnonzero(ind & (block == unit)) for ind in (rich, empty))
        if not len(c):
            continue
        geo = cdist(center[r], center[c]) / SPOTS["max_distance_um"]
        delta = cdist(scaled[r], scaled[c], "chebyshev")
        allowed = (geo <= 1 + 1e-12) & (delta <= 1 + 1e-12)
        possible += int(allowed.any(axis=1).sum())
        cost = geo**2 + cdist(scaled[r], scaled[c], "sqeuclidean")
        p, q = assignment(allowed, cost)
        out.extend(zip(r[p], c[q], strict=True))
    a, b = np.asarray(out, dtype=int).reshape(-1, 2).T
    require(
        len(np.unique(np.r_[a, b])) == 2 * len(a)
        and (block[a] == block[b]).all()
        and rich[a].all()
        and empty[b].all(),
        "Invalid reuse or block",
    )
    return a, b, block, possible


def impact(rich, empty, block):
    """Equal-pair differences and location sensitivity. A block holds complete pairs."""
    difference = rich - empty
    if not len(difference):
        return {}
    _, inverse = np.unique(block, return_inverse=True)
    inverse = inverse.ravel()
    n = np.bincount(inverse)
    row = {
        "rich_mean": rich.mean(),
        "empty_mean": empty.mean(),
        "mean_diff": difference.mean(),
        "median_diff": np.median(difference),
        "higher": int((difference > 0).sum()),
        "ties": int((difference == 0).sum()),
    }
    if len(n) > 1:
        loo = (difference.sum() - np.bincount(inverse, weights=difference)) / (len(difference) - n)
        row.update(loo_min=loo.min(), loo_max=loo.max())
    return row


def evaluate(f, width, oy, ox, key, myeloid):
    """Save all support counts, including any design with too few informative pairs."""
    _, eligible = eligibility(f, width)
    hits = (f[GROUPS[key]].to_numpy() > 0).sum(axis=1)
    rich = eligible & (hits >= SPOTS["min_T_genes"]) & (f[key].to_numpy() >= SPOTS["min_T_counts"])
    empty = eligible & (f[key].to_numpy() == 0)
    a, b, blocks, possible = pair(f, rich, empty, width, myeloid)
    xy = f[["y", "x"]].to_numpy()
    separation = np.linalg.norm(xy[a] - xy[b], axis=1)
    lib = f.genic.to_numpy(dtype=float)
    area = f.area.to_numpy()
    n = len(a)
    block_counts = np.bincount(blocks[a])
    distinct = np.count_nonzero(block_counts)
    common = {
        "width_um": width,
        "y_offset": oy,
        "x_offset": ox,
        "definition": key,
        "myeloid_balance": myeloid,
    }
    coverage = dict(
        **common,
        squares=len(f),
        eligible=int(eligible.sum()),
        eligible_um2=int(area[eligible].sum()),
        rich=int(rich.sum()),
        empty=int(empty.sum()),
        possible=possible,
        pairs=n,
        blocks=distinct,
        effective_blocks=ratio(n * n, block_counts @ block_counts),
        max_block_pairs=block_counts.max(initial=0),
        rich_um2=int(area[a].sum()),
        empty_um2=int(area[b].sum()),
        rich_all_um2=int(area[rich].sum()),
        empty_all_um2=int(area[empty].sum()),
        median_distance=float(np.median(separation)) if n else None,
        supported=n >= SPOTS["minimum_pairs"] and distinct >= SPOTS["minimum_blocks"],
    )
    pooled = {}
    for label, value in [
        ("genic_um2", lib / area),
        ("tumor12", 1e4 * f.tumor12.to_numpy() / np.maximum(1, lib)),
        ("myeloid", 1e4 * f.myeloid.to_numpy() / np.maximum(1, lib)),
    ]:
        if n:
            coverage[label + "_rich"] = float(value[a].mean())
            coverage[label + "_empty"] = float(value[b].mean())
            coverage[label + "_mean_abs"] = float(np.abs(value[a] - value[b]).mean())
    record = pd.DataFrame(
        {**common, "rich_index": a, "empty_index": b, "block": blocks[a], "distance": separation}
    )
    for endpoint in SPOTS["endpoints"]:
        require(not set(GROUPS[endpoint]) & set(GROUPS[key]), "Selection and endpoint genes overlap")
        amounts = f[endpoint].to_numpy()
        rows = dict(**common, marker=endpoint)
        for label, sel in [("wide_rich", rich), ("wide_empty", empty), ("rich", a), ("empty", b)]:
            count = int(amounts[sel].sum())
            genic = int(lib[sel].sum())
            rows.update(
                {
                    label + "_n": count,
                    label + "_genic": genic,
                    label + "_per10k": ratio(1e4 * count, genic),
                    label + "_mm2": ratio(1e6 * count, area[sel].sum()),
                }
            )
        rows.update(impact(1e4 * amounts[a] / lib[a], 1e4 * amounts[b] / lib[b], blocks[a]))
        pooled[endpoint] = rows
    return coverage, list(pooled.values()), record


def run(name):
    frame = load_main(name)
    meta = []
    effects = []
    pairs = []
    for width in PLAN["widths_um"]:
        for oy, ox in offsets(width):
            f = grouped(frame, width, oy, ox)
            for key, add in [("T_core", False), ("CD3", False), ("T_core", True)]:
                summary, rates, chosen = evaluate(f, width, oy, ox, key, add)
                meta.append(summary)
                effects += rates
                pairs.append(chosen)
    support, comparison = pd.DataFrame(meta), pd.DataFrame(effects)
    internal = RAW_CACHE / name / "local_pairs.parquet"
    pd.concat(pairs, ignore_index=True).to_parquet(internal, index=False)
    root = RESULTS / name
    tsv(support, root / "support.tsv")
    tsv(comparison, root / "spots.tsv")
    writej(
        root / "spots.json",
        {
            "sample": name,
            "inputs": sha(root / "aggregate.json"),
            "code": hashes(HERE, ["spots.py", "coverage.py", "plan.json"]),
            "files": hashes(root, ["spots.tsv", "support.tsv"]),
            "private": sha(internal),
        },
    )

    def inspect(d):
        return d[(d.width_um == 50) & (d.x_offset == 0) & (d.y_offset == 0)]

    print(
        name,
        inspect(support)[
            [
                "definition",
                "myeloid_balance",
                "eligible",
                "rich",
                "empty",
                "pairs",
                "blocks",
                "effective_blocks",
                "median_distance",
            ]
        ]
        .round(2)
        .to_string(index=False),
    )
    print(
        inspect(comparison)
        .head(len(SPOTS["endpoints"]))[
            ["marker", "rich_per10k", "empty_per10k", "mean_diff", "loo_min", "loo_max"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(SAMPLES[task()])
