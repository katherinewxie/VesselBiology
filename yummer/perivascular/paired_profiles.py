"""Pair positive and negative multicell blood profiles within each treated section."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from arborst.common import require, tsv

from ..core import OUT
from ..response.base import columns
from .base import HERE, RESULTS, WORK, fields, prior, sample, save
from .compartments import read, score
from .data import load

CASES = [
    "base",
    "close",
    "ten",
    "ring",
    "guard",
    "interior",
    "nuclear",
    "twoplus",
    "outer",
    "trim",
    "source_clean",
]
MARKERS = ["CXCL", "Aplnr", "mural"]
METRICS = [
    "division",
    "IFN",
    "joint",
    "D_nuclear",
    "I_nuclear",
    "joint_nuclear",
    "D_interior",
    "I_interior",
    "joint_interior",
    "division_RNA",
    "IFN_RNA",
    "glycolysis_hypoxia_RNA",
    "Ccl2_RNA",
    "Igf2bp1_RNA",
    "mitosis_RNA",
    "gamma_RNA",
    "induced_strict_RNA",
    "area",
    "depth",
    "bg",
    "distance",
    "edge",
    "sites",
]


def prepare(name, a, z):
    p = WORK / name / "profile_states.parquet"
    f = pd.read_parquet(p)
    source = OUT / name / "base/profiles.parquet"
    ledger = pd.read_parquet(source)
    require(
        f.profile_id.equals(ledger.profile_id) and np.array_equal(f.local_id, np.arange(1, len(f) + 1)),
        "Order",
    )
    sources = ledger[["local_id", "source_cell_ids"]].explode("source_cell_ids")
    c = a.c
    i = pd.Index(c.cell_id).get_indexer(sources.source_cell_ids)
    j = sources.local_id.to_numpy() - 1
    require(i.min() >= 0 and c.source.to_numpy()[i].all(), "Source calls")

    def collect(y):
        return np.bincount(j, weights=np.asarray(y)[i], minlength=len(f))

    f["clean_sources"] = collect(c.group.eq("endothelial")) == f.n_cells
    f["edge_distance"] = collect(c.edge) / f.n_cells
    f["block"] = fields(f.anchor_x_um, f.anchor_y_um, 800)
    require(
        np.array_equal(collect(c.depth), f.depth) and np.array_equal(collect(c.region), f.in_region),
        "Source coverage",
    )
    for k in ["CXCL", "Aplnr"]:
        require(np.array_equal(collect(z[k, "Q20"].sum(1)), f[k]), "Exposure")
        for mode in ["interior", "nuclear"]:
            f[k + "_" + mode] = collect(z[k, mode].sum(1))
    ix = a.d["id"] - 1
    genes = RESULTS / "panels.tsv"
    panel = pd.read_csv(genes, sep="\t")
    metrics = {k: 100.0 * a.pos[k] for k in ["division", "IFN", "joint"]}
    for mode in ["nuclear", "interior"]:
        D, I = score(z["division", mode]), score(z["IFN", mode])
        for k, flag in [("D", D), ("I", I), ("joint", D & I)]:
            metrics[k + "_" + mode] = 100.0 * flag
    for k in ["division", "IFN", "glycolysis_hypoxia", "Ccl2", "Igf2bp1"]:
        metrics[k + "_RNA"] = 1e4 * a.reads[k]
    for k in ["mitosis", "gamma", "induced_strict"]:
        g = panel.query("panel==@k and method=='primary'").genes.item().split()
        require(not set(g).intersection({"Cxcl9", "Cxcl10", "Aplnr"}), "Overlapping programs")
        metrics[k + "_RNA"] = 1e4 * np.asarray(a.x[:, columns(a.genes, g)].sum(1)).ravel()
    t = pd.DataFrame(
        {
            **metrics,
            "area": c.area_um2,
            "depth": c.depth,
            "bg": c.background,
            "distance": a.d["base"],
            "edge": c.edge,
            "sites": 1,
            "id": ix,
        }
    )
    keep = (c.region & ~c.source & ~c.has_endothelial).to_numpy()
    t["tumor"] = keep & a.groups()["tumor"]
    t["guard"] = keep & a.groups()["tumor_guard"]
    t["inner"] = c.inner.to_numpy()
    mural = WORK / "mural" / name / "cells.parquet"
    state = pd.read_parquet(mural)
    require(c.cell_id.equals(state.cell_id), "Mural alignment")
    t["not_mural"] = ~state.mural.to_numpy()
    return f, t, [genes], [source, p, mural]


def pool(f, t, case, marker, outer=False):
    cond = t.guard if case == "guard" else t.tumor
    if marker == "mural":
        cond = cond & t.not_mural
    if case == "trim":
        cond = cond & t.inner
    if outer:
        cond = cond & (t.distance > 50) & (t.distance <= 100)
    else:
        cond = cond & (t.distance <= 25)
        if case == "ring":
            cond = cond & (t.distance > 10)
    tab = t.loc[cond, ["id", *METRICS]].groupby("id").sum().reindex(f.index, fill_value=0)
    count = tab.sites.to_numpy()
    yield_ = tab.depth.to_numpy(copy=True)
    x = tab.to_numpy(dtype=float, copy=True)
    for j, k in enumerate(METRICS):
        if k == "sites":
            continue
        total = yield_ if k.endswith("_RNA") else count
        x[:, j] /= np.maximum(1, total)
    return pd.DataFrame(x, columns=METRICS, index=f.index)


def assignment(valid, cost):
    """Maximize number of eligible pairs, then minimize overall dissimilarity."""
    require(cost.shape == valid.shape and valid.dtype == bool, "Pair dimensions")
    require(np.isfinite(cost[valid]).all() and (cost[valid] >= 0).all(), "Invalid matching cost")
    n, m = valid.shape
    if not valid.any():
        return np.zeros(0, int), np.zeros(0, int)
    dummy = (min(n, m) + 1) * (1 + cost[valid].max())
    solve = np.concatenate([np.where(valid, cost, 2 * dummy), np.full((n, n), dummy)], axis=1)
    i, j = linear_sum_assignment(solve)
    eligible = j < m
    i, j = i[eligible], j[eligible]
    require(valid[i, j].all() and len(set(i)) == len(set(j)) == len(i), "Incompatible pair")
    return i, j


def matched(f, metrics, eligible, pos, cut):
    ix = np.flatnonzero(eligible & pos)
    jx = np.flatnonzero(eligible & ~pos)
    coords = f[["anchor_x_um", "anchor_y_um"]].to_numpy()
    d = cdist(coords[ix], coords[jx])

    def difference(v):
        values = np.asarray(v, dtype=float)
        return np.abs(values[ix, None] - values[jx][None, :])

    def fold(v):
        return difference(np.log2(np.maximum(np.asarray(v), 1)))

    count = np.searchsorted([3, 6], f.n_cells.to_numpy())
    source = fold(f.depth)
    area = fold(f.area_um2)
    bg = fold(metrics.bg)
    valid = (d <= cut) & (difference(count) == 0) & (source <= 1) & (area <= np.log2(2.5)) & (bg <= 1)
    cost = (
        (d / cut) ** 2
        + source**2
        + area**2
        + bg**2
        + fold(f.n_cells) ** 2
        + 0.25 * fold(metrics.sites) ** 2
    )
    cost += (difference(f.edge_distance.clip(upper=500)) / 300) ** 2
    a, b = assignment(valid, cost)
    return ix[a], jx[b], d[a, b], cost[a, b], int(valid.sum())


def effects(left, right, block1, block2):
    require(left.shape == right.shape and len(left) > 0, "Empty pairs")
    gap = left - right
    regions = np.unique(np.r_[block1, block2])
    counts = (regions[:, None] != block1) & (regions[:, None] != block2)
    valid = counts.sum(1) > 0
    removed = counts[valid] @ gap / np.maximum(counts[valid].sum(1), 1)[:, None]
    out = {
        "with_marker": left.mean(0),
        "without": right.mean(0),
        "delta": gap.mean(0),
        "median_delta": np.median(gap, axis=0),
        "higher": (gap > 0).sum(0),
        "lower": (gap < 0).sum(0),
        "blocks": len(regions),
        "largest_share": 1 - counts.mean(1).min(),
    }
    if valid.all():
        out.update(drop_min=removed.min(0), drop_max=removed.max(0))
    return out


def analyze(name):
    a = load(name)
    upstream = [prior(k, name) for k in ("junction", "compartments")]
    z, path = read(name, a)
    f, t, sources, cache = prepare(name, a, z)
    rows, pairs = [], []
    for marker in MARKERS:
        for case in CASES:
            if marker == "mural" and case in ("nuclear", "interior", "twoplus"):
                continue
            near = pool(f, t, case, marker)
            far = pool(f, t, case, marker, True)
            if marker != "mural" and case == "base":
                require(np.array_equal(near.sites, f.near_tumor), "Tumor population")
                require(np.allclose(near.division * near.sites / 100, f.near_cycle), "Division replay")
            include = f.inside & (f.n_cells >= 2) & (f.in_region == f.n_cells)
            allowed = include & (near.sites >= (10 if case == "ten" else 5))
            if case == "outer":
                allowed &= far.sites >= 5
            if case == "source_clean":
                allowed &= f.clean_sources
            col = marker + "_" + case if case in ("nuclear", "interior") else marker
            if case == "twoplus":
                allowed &= f[col] != 1
            positive = (f[col] > 0).to_numpy()
            left = np.flatnonzero(allowed & positive)
            right = np.flatnonzero(allowed & ~positive)
            i, j, d, c, edges = matched(
                f, near, allowed.to_numpy(), positive, 350 if case == "close" else 600
            )
            if not len(i):
                continue
            pairs.append(
                pd.DataFrame(
                    {"marker": marker, "case": case, "positive": i, "negative": j, "d_um": d, "cost": c}
                )
            )
            q = {
                "case": case,
                "marker": marker,
                "n_positive": len(left),
                "n_negative": len(right),
                "edges": edges,
                "pairs": len(i),
                "median_distance": np.median(d),
                "max_distance": d.max(),
                "near_n1": int(near.sites.iloc[i].sum()),
                "near_n0": int(near.sites.iloc[j].sum()),
                "outer_n1": int(far.sites.iloc[i].sum()),
                "outer_n0": int(far.sites.iloc[j].sum()),
            }
            diagnostics = f[["n_cells", "area_um2", "depth", "edge_distance", "near_area"]].to_numpy()
            bands = [
                ("near", near.to_numpy(), METRICS),
                (
                    "profiles",
                    diagnostics,
                    ["sources", "wall_area", "source_depth", "boundary", "near_area"],
                ),
            ]
            if case == "outer":
                bands += [
                    ("outer", far.to_numpy(), METRICS),
                    ("gradient", near.to_numpy() - far.to_numpy(), METRICS),
                ]
            for band, m, keys in bands:
                result = effects(m[i], m[j], f.block.to_numpy()[i], f.block.to_numpy()[j])
                result["unpaired_delta"] = m[left].mean(0) - m[right].mean(0)
                rows.append(pd.DataFrame(dict(**q, band=band, outcome=keys, **result)))
    data = pd.concat(rows, ignore_index=True)
    assigned = pd.concat(pairs, ignore_index=True)
    for col in ["positive", "negative"]:
        require(not assigned.duplicated(["marker", "case", col]).any(), "Duplicate pairs")
    files = [RESULTS / name / "profile_pairs.tsv"]
    private_path = WORK / name / "profile_pairs.parquet"
    assigned.to_parquet(private_path, index=False, compression="zstd")
    tsv(data, files[0])
    print(
        data.query("outcome in ('division','IFN','joint') and (case=='base' or marker=='CXCL')")[
            [
                "case",
                "marker",
                "band",
                "outcome",
                "pairs",
                "with_marker",
                "without",
                "delta",
                "higher",
                "lower",
                "drop_min",
                "drop_max",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    save(
        "paired_profiles",
        files,
        [*a.sources, *sources, *upstream, HERE / "coincidence.json", HERE / "compartments.py"],
        name,
        [*a.cache, *cache, path, private_path],
    )


if __name__ == "__main__":
    analyze(sample())
