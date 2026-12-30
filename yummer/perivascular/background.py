"""Probe specificity, local inflammatory context and matching sensitivity for blood markers."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import readj, require, tsv

from ..core import OUT, SAMPLES
from .base import HERE, RESULTS, WORK, prior, sample, save
from .compartments import read
from .data import load
from .paired_profiles import METRICS, assignment, effects, pool, prepare

P = readj(HERE / "background.json")
CASES = [
    "base",
    "small",
    "exact",
    "other",
    "mural",
    "held",
    "coverage",
    "ifn",
    "tight",
    "wide",
    "all_three",
    "combined",
    "nuclear",
    "nuc_ifn",
    "interior",
    "int_ifn",
    "each_count",
]
ANNULUS = ["local_IFN", "local_division", "local_glycolysis_hypoxia"]


def contextualize(a, f, name):
    c = a.c
    region = (c.region & ~c.source & ~c.has_endothelial).to_numpy()
    ok = region & (a.d["base"] > 25)
    sources = cKDTree(f[["anchor_x_um", "anchor_y_um"]].to_numpy())
    outside = cKDTree(c.loc[ok, ["x_um", "y_um"]].to_numpy())
    near = sources.sparse_distance_matrix(outside, 125, output_type="coo_matrix")
    take = near.data > 35
    i = near.row[take]
    j = np.flatnonzero(ok)[near.col[take]]
    require((a.d["base"][j] > 25).all(), "Overlap of background and near outcomes")

    def total(y):
        return np.bincount(i, weights=np.asarray(y)[j], minlength=len(f))

    f["ring_sites"] = np.bincount(i, minlength=len(f))
    f["ring_genic"] = total(c.depth)
    for k in ANNULUS:
        f[k] = 10000 * total(a.reads[k[6:]]) / np.maximum(f.ring_genic, 1)
    p = WORK / "endothelium" / f"{name}.parquet"
    ec = pd.read_parquet(p)
    kept = ec.loc[ec.is_held2, "index"].to_numpy()
    sel = np.zeros(len(c), bool)
    sel[kept] = True
    require(np.all(c.source.to_numpy()[sel] & c.region.to_numpy()[sel]), "Strict population")
    ts = pd.read_parquet(OUT / name / "base/profiles.parquet")[["local_id", "source_cell_ids"]].explode(
        "source_cell_ids"
    )
    indices = pd.Index(c.cell_id).get_indexer(ts.source_cell_ids)
    require(indices.min() >= 0, "Lineage membership")
    f["held"] = np.bincount(ts.local_id - 1, weights=sel[indices], minlength=len(f)) == f.n_cells
    return p


def model(f, m, case, marker):
    eligible = (f.inside & (f.n_cells >= 2) & (f.in_region == f.n_cells) & (m.sites >= 5)).to_numpy()
    require(set(f.n_cells[eligible]) >= {2, 3}, "Source sizes")
    col = marker
    if case in ["nuclear", "nuc_ifn"]:
        col += "_nuclear"
    if case in ["interior", "int_ifn"]:
        col += "_interior"
    if case == "held":
        eligible &= f.held.to_numpy()
    if case in ["small", "combined"]:
        eligible &= f.n_cells.to_numpy() <= 3
    restrict = case in [
        "coverage",
        "ifn",
        "tight",
        "wide",
        "all_three",
        "combined",
        "int_ifn",
        "nuc_ifn",
    ]
    if restrict:
        eligible &= (f.ring_sites.to_numpy() >= 25) & (f.ring_genic.to_numpy() >= 10000)
    positive = f[col].to_numpy() > 0
    positive_ids = np.flatnonzero(eligible & positive)
    negative_ids = np.flatnonzero(eligible & ~positive)
    L, R = np.meshgrid(positive_ids, negative_ids, indexing="ij")

    def diff(v):
        vv = np.asarray(v, dtype="f8")
        return vv[L] - vv[R]

    def loggap(v):
        return np.abs(diff(np.log2(np.maximum(np.asarray(v), 1))))

    distance = np.hypot(diff(f.anchor_x_um), diff(f.anchor_y_um))
    count = f.n_cells if case in ["exact", "combined"] else np.searchsorted([3, 6], f.n_cells)
    w, h, g = loggap(f.depth), loggap(f.area_um2), loggap(m.bg)
    allowed = (distance <= 600) & (diff(count) == 0) & (w <= 1) & (h <= np.log2(2.5)) & (g <= 1)
    penalty = (
        (distance / 600) ** 2
        + w * w
        + h * h
        + g * g
        + loggap(f.n_cells) ** 2
        + (0.5 * loggap(m.sites)) ** 2
    )
    penalty += (diff(f.edge_distance.clip(upper=500)) / 300) ** 2
    if case in ["other", "combined"]:
        other = "CXCL" if marker == "Aplnr" else "Aplnr"
        allowed &= diff(f[other] > 0) == 0
    if case == "mural":
        allowed &= diff(f.mural > 0) == 0
    if case == "each_count":
        allowed &= diff(f.n_cells) == 0
        allowed &= w <= np.log2(1.3)
        allowed &= g <= np.log2(1.3)
    if restrict and case != "coverage":
        limit = {"tight": 1.25, "wide": 2}.get(case, 1.5)
        for k in ANNULUS if case == "all_three" else ANNULUS[:1]:
            gap = loggap(f[k] + 2)
            allowed &= gap <= np.log2(limit)
            penalty += gap**2
    return positive_ids, negative_ids, allowed, penalty, distance


def vary(model, block, y, rng, reps):
    lhs, rhs, allowed, cost, _ = model
    x = np.zeros((reps, y.shape[1]))
    sizes = np.zeros(reps)
    for k in range(reps):
        a, b = assignment(allowed, cost + rng.uniform(0, 0.5, cost.shape))
        sizes[k] = len(a)
        x[k] = (y[lhs[a]] - y[rhs[b]]).mean(0)
    require(np.unique(sizes).size == 1, "Changed maximal assignment")
    z = []
    for omit in np.unique(block[np.r_[lhs, rhs]]):
        mask = (block[lhs] != omit)[:, None] & (block[rhs] != omit)[None, :]
        a, b = assignment(allowed & mask, cost)
        if not len(a):
            continue
        z.append((y[lhs[a]] - y[rhs[b]]).mean(0))
    return {
        "repeats": reps,
        "repeat_lo": np.quantile(x, 0.025, axis=0),
        "repeat_hi": np.quantile(x, 0.975, axis=0),
        "refit_min": np.min(z, axis=0),
        "refit_max": np.max(z, axis=0),
    }


def analyze(name):
    a = load(name)
    previous = [prior(k, name) for k in ["paired_profiles", "compartments"]]
    z, path = read(name, a)
    f, t, sources, cache = prepare(name, a, z)
    cache.append(contextualize(a, f, name))
    links = WORK / name / "profile_pairs.parquet"
    saved = pd.read_parquet(links)
    overlay = pool(f, t, "base", "CXCL")
    controls = ANNULUS + ["ring_sites", "ring_genic", "n_cells", "depth", "edge_distance"]
    y = np.column_stack([overlay.to_numpy(), f[controls].to_numpy()])
    names = [*METRICS, *["blood_depth" if k == "depth" else k for k in controls]]
    block = f.block.to_numpy()
    rng = np.random.default_rng(P["seed"] + SAMPLES.index(name))
    frames = []
    for marker in ("CXCL", "Aplnr", "Cxcl9", "Cxcl10"):
        for case in CASES if marker in ("CXCL", "Aplnr") else ["base", "small", "coverage", "ifn"]:
            data = model(f, overlay, case, marker)
            lhs, rhs, allowed, cost, dist = data
            i, j = assignment(allowed, cost)
            if not len(i):
                continue
            u, v = lhs[i], rhs[j]
            if case == "base" and marker in ("CXCL", "Aplnr"):
                subset = saved.query("marker==@marker and case=='base'")
                require(
                    np.array_equal(subset.positive, u) and np.array_equal(subset.negative, v),
                    "Pair replay",
                )
            summary = effects(y[u], y[v], block[u], block[v])
            if case in ["base", "small", "ifn", "other", "all_three"] and len(i) > 5:
                summary.update(vary(data, block, y, rng, 150))
            result = pd.DataFrame(
                dict(
                    marker=marker,
                    case=case,
                    pairs=len(i),
                    eligible_1=len(lhs),
                    eligible_0=len(rhs),
                    edges=int(allowed.sum()),
                    distance_um=np.median(dist[i, j]),
                    outcome=names,
                    **summary,
                )
            )
            frames.append(result)
    output = pd.concat(frames, ignore_index=True)
    p = RESULTS / name / "background.tsv"
    print(
        output.query("marker in ('CXCL','Aplnr') and outcome in ('division','joint')")[
            [
                "marker",
                "case",
                "pairs",
                "outcome",
                "with_marker",
                "without",
                "delta",
                "drop_min",
                "drop_max",
                "repeat_lo",
                "repeat_hi",
                "refit_min",
                "refit_max",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    tsv(output, p)
    save(
        "background",
        [p],
        [
            *a.sources,
            *sources,
            *previous,
            HERE / "coincidence.json",
            HERE / "paired_profiles.py",
            HERE / "compartments.py",
            HERE / "background.json",
        ],
        name,
        [*a.cache, *cache, links, path],
    )


if __name__ == "__main__":
    analyze(sample())
