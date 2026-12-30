"""Leave the focal cell out of local metabolic and inflammatory RNA estimates."""

import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import readj, require, tsv

from ..core import SAMPLES
from ..response.base import columns
from .base import BANDS, HERE, RESULTS, WORK, prior, sample, save, setup
from .data import load
from .matching import by_stratum, summarize

P = readj(HERE / "context.json")
SCALES = [100, 150, 250]
CASES = [
    "base",
    "count",
    "anchor",
    "100",
    "250",
    "interior",
    "overlap",
    "metabolism",
    "B16",
    "IFN",
    "count_metabolism",
    "count_B16",
    "count_IFN",
    "joint",
    "high_stress",
    "high_IFN",
]


def annulus(xy, low, high):
    t = cKDTree(xy)
    pair = t.sparse_distance_matrix(t, high, output_type="coo_matrix")
    mask = pair.data > low
    n = len(xy)
    adj = sparse.csr_matrix((np.ones(mask.sum(), "i4"), (pair.row[mask], pair.col[mask])), shape=(n, n))
    require(adj.diagonal().sum() == 0 and (adj != adj.T).nnz == 0, "Neighbor alignment")
    return adj


def prepare(name):
    a = load(name)
    c = a.c
    state = prior("state", name)
    expr = prior("expression")
    paths = [WORK / name / k for k in ("state.parquet", "profile_states.parquet")]
    t, f = [pd.read_parquet(p) for p in paths]
    t = t[t.tumor].copy()
    use = a.groups()["tumor"] & c.region.to_numpy()
    pts = c.loc[use, ["x_um", "y_um"]].to_numpy()
    require(
        np.array_equal(t.wall, c.wall_um[use]) and np.array_equal(t.depth, c.depth[use]),
        "Focal cell order",
    )
    all_ec = c.loc[c.source & c.main, ["x_um", "y_um"]].to_numpy()
    all_p = f[["anchor_x_um", "anchor_y_um"]].to_numpy()
    for key, land in [("ec", all_ec), ("anchor", all_p)]:
        tree = cKDTree(land)
        for radius in SCALES:
            t[key + str(radius)] = tree.query_ball_point(pts, radius, return_length=True)
    p = RESULTS / "panels.tsv"
    panel = pd.read_csv(p, sep="\t")
    genes = panel.query("panel=='induced_strict' and method=='primary'").genes.item().split()
    require(len(genes) == 52, "Unexpected B16 reference")
    group = annulus(pts, 20, 60)
    t["neighbors"] = group.getnnz(axis=1)
    t["ring_depth"] = group @ c.depth.to_numpy()[use]
    for key, y in [
        ("metabolism", a.reads["glycolysis_hypoxia"]),
        ("IFN", a.reads["IFN"]),
        ("B16", np.asarray(a.x[:, columns(a.genes, genes)].sum(1)).ravel()),
    ]:
        t["ring_" + key] = 1e4 * (group @ y[use]) / t.ring_depth.clip(lower=1)
    t["tissue_edge"] = c.tissue_edge.to_numpy()[use]
    t["r"] = name == SAMPLES[1]
    use = (t.neighbors >= 5) & (t.ring_depth >= 1500) & (t.background >= 50)
    print(
        name,
        len(t),
        use.sum(),
        t.loc[use, ["ec150", "anchor150", "ring_metabolism", "ring_B16", "ring_IFN"]].quantile(
            [0.1, 0.25, 0.5, 0.75, 0.9]
        ),
    )
    h = WORK / name / "context.parquet"
    t[use].to_parquet(h, index=False, compression="zstd")
    o = RESULTS / name / "context_support.tsv"
    result = []
    for i, b in enumerate(BANDS):
        subset = t.band == i
        for z in [
            "ec150",
            "anchor150",
            "ec100",
            "ec250",
            "ring_metabolism",
            "ring_B16",
            "ring_IFN",
            "neighbors",
            "ring_depth",
        ]:
            x = t.loc[subset & use, z]
            result.append(
                {
                    "band": b,
                    "key": z,
                    "n": subset.sum(),
                    "included": len(x),
                    "avg": x.mean(),
                    "p10": x.quantile(0.1),
                    "q1": x.quantile(0.25),
                    "median": x.median(),
                    "q3": x.quantile(0.75),
                    "p90": x.quantile(0.9),
                }
            )
    tsv(pd.DataFrame(result), o)
    save(
        "context", [o], [*a.sources, HERE / "context.json", expr, p, state], name, [*a.cache, *paths, h]
    )


def bounds(df):
    keys = {}
    for key in ["ec100", "ec150", "ec250", "anchor150", "ring_metabolism", "ring_B16", "ring_IFN"]:
        s = df.loc[~df.r, key]
        r = df.loc[df.r, key]
        cuts = np.unique(
            (s.quantile([0.2, 0.4, 0.6, 0.8]) + r.quantile([0.2, 0.4, 0.6, 0.8])).to_numpy() / 2
        )
        keys[key] = cuts.tolist()
    keys["limits"] = [
        max(s.ec150.quantile(0.1) for _, s in df.groupby("r")),
        min(s.ec150.quantile(0.9) for _, s in df.groupby("r")),
    ]
    return keys


def fit(t, case, mode, limits):
    across = mode == "across"
    if case == "interior":
        t = t[t.tissue_edge > 100]
    if case == "overlap":
        t = t[t.ec150.between(*limits["limits"])]
    if case in ("high_stress", "high_IFN"):
        k = "ring_IFN" if case == "high_IFN" else "ring_metabolism"
        t = t[t[k] > limits[k][2]]
    if not len(t):
        return
    keys = [(t.background // 100).to_numpy()]
    if across:
        keys.extend(
            [
                np.ceil(t.wall.to_numpy() / 5),
                np.searchsorted([50, 80, 120, 180], t.area),
                np.searchsorted([50, 100, 200, 400], t.edge),
            ]
        )
        arm = t.r
    else:
        keys.append(t.field.to_numpy())
        arm = t.band == 0
    extra = []
    if case.startswith("count") or case in ("interior", "joint"):
        extra.append("ec150")
    if case in ("100", "250"):
        extra.append("ec" + case)
    if case == "anchor":
        extra.append("anchor150")
    for val in ("metabolism", "B16", "IFN"):
        if case == val or case == "count_" + val or (case == "joint" and val != "B16"):
            extra.append("ring_" + val)
    keys.extend(np.searchsorted(limits[z], t[z]) for z in extra)
    cols = [
        "division_pct",
        "division_RNA",
        "glycolysis_hypoxia_RNA",
        "IFN_pct",
        "Ccl2_RNA",
        "ec150",
        "anchor150",
        "ring_metabolism",
        "ring_IFN",
        "ring_B16",
        "wall",
        "depth",
        "area",
    ]
    y = t[cols].to_numpy()
    den = np.ones_like(y)
    for j, k in enumerate(cols):
        if k.endswith("_RNA"):
            den[:, j] = t.depth
    rec = by_stratum(keys, arm, y, den, None if across else t.block)
    if rec is None:
        return
    obs, a, b = rec
    out = pd.DataFrame({"marker": cols})
    out["case"] = case
    out["mode"] = mode
    out["chosen"] = arm.sum()
    out["other"] = (~arm).sum()
    if across:
        w = obs["weight"]
        out["arm1"] = w @ a / w.sum()
        out["arm0"] = w @ b / w.sum()
        out["delta"] = out.arm1 - out.arm0
        out["strata"] = len(w)
        out["n1"] = obs["one"].sum()
        out["n0"] = obs["zero"].sum()
    else:
        data, _ = summarize(obs, a, b)
        for k, v in data.items():
            out[{"near": "arm1", "outer": "arm0", "n_near": "n1", "n_outer": "n0"}.get(k, k)] = v
    return out


def compare():
    setup()
    src = [prior("context", n) for n in SAMPLES]
    paths = [WORK / n / "context.parquet" for n in SAMPLES]
    t = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    lim = bounds(t)
    rows = []
    for mode, label, keep in [
        ("S", "gradient", ~t.r & t.band.isin([0, 2])),
        ("R", "gradient", t.r & t.band.isin([0, 2])),
        ("across", "all", np.ones(len(t), bool)),
        *[("across", b, t.band == j) for j, b in enumerate(BANDS)],
    ]:
        for case in CASES:
            tab = fit(t[keep], case, mode, lim)
            if tab is not None:
                tab["band"] = label
                rows.append(tab)
    d = pd.concat(rows, ignore_index=True)
    require(np.isfinite(d.delta).all(), "Context missing")
    print(lim)
    print(
        d.query("marker=='division_pct' and band in ['gradient','all']")[
            ["mode", "case", "arm1", "arm0", "delta", "n1", "n0"]
        ]
        .round(2)
        .to_string(index=False)
    )
    f = RESULTS / "context.tsv"
    tsv(d, f)
    save("context", [f], [*src, HERE / "context.json", HERE / "matching.py"], cache=paths, bins=lim)


if __name__ == "__main__":
    if "summarize" in sys.argv:
        compare()
    else:
        prepare(sample())
