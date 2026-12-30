"""Stress-test the profile count by combining nearby patches without adding wall."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from arborst.common import readj, require, sha, tsv, writej

from ..core import task
from .domains import HERE, STEP, read_masks, scores
from .matrices import MAIN, O
from .measure import load_wall

PLAN = readj(HERE / "fragmentation.json")
RADII = PLAN["distance_um"]


def close_pairs(coords, max_distance):
    """Exact squared distances for candidate pixel pairs after rectangle pruning."""
    low = np.stack([q.min(axis=0) for q in coords]).astype("i8")
    high = np.stack([q.max(axis=0) for q in coords]).astype("i8")
    pairs = []
    for i, xy in enumerate(coords):
        gap = np.maximum(0, np.maximum(low[i + 1 :] - high[i], low[i] - high[i + 1 :]))
        for j in np.flatnonzero((gap**2).sum(axis=1) <= max_distance**2) + i + 1:
            d2 = min(
                cdist(xy[k : k + 256], coords[j], "sqeuclidean").min() for k in range(0, len(xy), 256)
            )
            require(d2 > 0 and int(d2) == d2, "Overlapping or non-grid profiles")
            if d2 <= max_distance**2:
                pairs.append((i, j, int(d2)))
    return np.asarray(pairs, dtype="i8").reshape(-1, 3)


def components(pairs, keep, cut):
    """First filter original patches on support. Excluded nodes cannot link groups."""
    left, right, dist = pairs.T
    ok = (dist <= cut**2) & keep[left] & keep[right]
    graph = coo_matrix(
        (np.ones(ok.sum(), np.uint8), (left[ok], right[ok])), shape=(len(keep),) * 2
    ).tocsr()
    _, groups = connected_components(graph, directed=False)
    sizes = np.bincount(groups[keep])
    return sizes[sizes > 0]


def coordinates(ids, frame, mask):
    """Preserve original component labels, including any pieces clipped at an edge."""
    iy = frame.anchor_y_um.to_numpy().astype(int) // STEP
    ix = frame.anchor_x_um.to_numpy().astype(int) // STEP
    selected = mask[iy, ix]
    y, x = np.nonzero(ids)
    k = ids[y, x] - 1
    inside = mask[y // STEP, x // STEP] & selected[k]
    order = np.argsort(k[inside], kind="stable")
    ordered = k[inside][order]
    unique, starts = np.unique(ordered, return_index=True)
    require(np.array_equal(unique, np.flatnonzero(selected)), "Missing in-region anchor")
    coords = np.split(np.column_stack((y[inside], x[inside]))[order], starts[1:])
    return coords, frame.n_cells.to_numpy()[selected]


def compute(name):
    masks = read_masks(name)
    area = scores(name)["area"]
    rows = []
    sources = {}
    for variant in PLAN["rules"]:
        ids, _, _, _, frame, path = load_wall(name, variant)
        sources[variant] = sha(path / "receipt.json")
        for key in PLAN["regions"]:
            mask = masks[key]
            mass = int(area[mask].sum())
            coords, support = coordinates(ids, frame, mask)
            edges = close_pairs(coords, max(RADII))
            for cells in PLAN["min_cells"]:
                keep = support >= cells
                n = int(keep.sum())
                previous = n
                for d in RADII:
                    sizes = components(edges, keep, d)
                    count = len(sizes)
                    require(n > 0 and sizes.sum() == n and count <= previous, "Patch conservation")
                    previous = count
                    rows.append(
                        {
                            "sample": name,
                            "region": key,
                            "variant": variant,
                            "min_cells": cells,
                            "distance_um": d,
                            "area_um2": mass,
                            "profiles": n,
                            "groups": count,
                            "group_mm2": count * 1e6 / mass,
                            "single_profile_groups": (sizes == 1).sum(),
                            "largest_group": sizes.max(),
                            "largest_share": sizes.max() / n,
                        }
                    )
    out = O / name / "fragmentation.tsv"
    tsv(pd.DataFrame(rows), out)
    writej(
        out.with_suffix(".json"),
        {
            "program": sha(Path(__file__)),
            "plan": sha(HERE / "fragmentation.json"),
            "boundary": sha(O / "boundary.json"),
            "sources": sources,
            "table": sha(out),
        },
    )
    print(name, len(rows), "group rates computed")


if __name__ == "__main__":
    compute(MAIN[task()])
