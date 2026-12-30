"""Recompute distances after equalizing the density of size-stratified profile calls."""

import cv2
import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import OUT, SAMPLES
from ..tumor.measure import load_wall
from .base import HERE, RESULTS, WORK, fields, prior, sample, save
from .data import load
from .matching import by_stratum, summarize

P = readj(HERE / "challenge.json")
CUTS = [1, 3, 6]


def common(counts, areas):
    counts = np.asarray(counts)
    a = np.asarray(areas, dtype=float)[:, None]
    rate = np.min(counts / a, axis=0)
    target = np.rint(rate * a).astype(int)
    require((target <= counts).all() and (target >= 0).all(), "Thinning error")
    return target


def setup(name):
    counts = []
    areas = []
    inputs = []
    cache = []
    for label in SAMPLES:
        inputs.extend([prior("junction", label), prior("geometry", label)])
        p = WORK / label / "profile_states.parquet"
        cache.append(p)
        sites = pd.read_parquet(p)
        if name == label:
            f = sites
        counts.append(
            np.bincount(np.searchsorted(CUTS, sites.loc[sites.inside, "n_cells"]), minlength=4)
        )
        tab = pd.read_csv(RESULTS / label / "areas.tsv", sep="\t")
        areas.append(tab.query("variant=='base' and region=='main'").area_um2.sum() * 1e-6)
    i = SAMPLES.index(name)
    target = common(counts, areas)[i]
    bins = np.searchsorted(CUTS, f.n_cells)
    ix = [np.flatnonzero(f.inside & (bins == j)) for j in range(4)]
    require(np.array_equal([len(v) for v in ix], counts[i]), "Profile partition")
    return f, target, ix, inputs, cache, areas[i]


def run(name):
    cv2.setNumThreads(1)
    a = load(name)
    c = a.c
    f, target, ix, inputs, cache, area = setup(name)
    base, n, _, _, ledger, _ = load_wall(name, "base")
    require(
        f.profile_id.equals(ledger.profile_id) and np.array_equal(n[1:], f.n_cells), "Profile identity"
    )
    sources = [
        *a.sources,
        *inputs,
        HERE / "matching.py",
        HERE / "challenge.json",
        HERE.parent / "tumor/measure.py",
    ]
    cache.extend([*a.cache, OUT / name / "base/maps.npz"])
    use = c.region.to_numpy()
    xp = c.x_um.to_numpy(int)[use]
    yp = c.y_um.to_numpy(int)[use]
    x0, y0 = max(0, xp.min() - 105), max(0, yp.min() - 105)
    grid = base[y0 : yp.max() + 106, x0 : xp.max() + 106]
    where = (yp - y0, xp - x0)
    tumor = a.groups()["tumor"][use]
    t = a.groups()["has_T"][use]
    g = a.reads["glycolysis_hypoxia"][use]
    depth = c.depth.to_numpy()[use]
    bg = c.background.to_numpy()[use]
    ind = a.pos["division"][use]
    keys = [fields(xp, yp), bg // 100]
    block = fields(xp, yp, 800)
    num = np.column_stack([ind * 100, g * 1e4])
    den = np.column_stack([np.ones(len(xp)), depth])
    out = []

    def measure(keep, rep):
        blank = (~np.r_[False, keep])[grid].astype("u1")
        d = cv2.distanceTransform(blank, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[where]
        d = np.sqrt(np.rint(d.astype("f8") ** 2))
        if rep == -2:
            require(
                np.array_equal(d.clip(max=101), a.d["base"][use].clip(max=101)),
                "Whole-map Euclidean distances",
            )
        near = d <= 25
        outer = (d > 50) & (d <= 100)
        r = {
            "rep": rep,
            "profiles": keep.sum(),
            "area_mm2": area,
            "covered": 100 * near.mean(),
            "T_n_near": int(t[near].sum()),
            "T_pct": 100 * t[near].sum() / t.sum(),
        }
        for label, mask in [("near", near), ("outer", outer)]:
            k = tumor & mask
            r["n_" + label] = k.sum()
            r["cycle_" + label] = 100 * ind[k].mean()
            r["stress_" + label] = 1e4 * g[k].sum() / depth[k].sum()
            r["T_" + label] = 100 * t[mask].mean()
        sel = tumor & (near | outer) & (bg >= 50)
        obs, l, b = by_stratum([v[sel] for v in keys], near[sel], num[sel], den[sel], block[sel])
        adj, _ = summarize(obs, l, b)
        for k in ("cycle", "stress", "T"):
            r[k] = r[k + "_near"] - r[k + "_outer"]
        for j, k in enumerate(("cycle", "stress")):
            r[k + "_matched"] = adj["delta"][j]
        out.append(r)

    measure(np.ones(len(f), bool), -2)
    measure(f.inside.to_numpy(), -1)
    rng = np.random.default_rng(P["seed"] + SAMPLES.index(name))
    for i in range(P["copies"]):
        keep = np.zeros(len(f), bool)
        for k, nkeep in zip(ix, target, strict=True):
            keep[rng.choice(k, nkeep, replace=False)] = True
        require(keep.sum() == target.sum(), "Count")
        measure(keep, i)
    tab = pd.DataFrame(out)
    print(tab.iloc[:2].to_string(index=False))
    print(tab.iloc[2:].quantile([0.025, 0.50, 0.975]).round(3).to_string())
    o = RESULTS / name / "thin.tsv"
    tsv(tab, o)
    save(
        "thin",
        [o],
        sources,
        name,
        cache,
        target=target.tolist(),
        counts=[len(k) for k in ix],
        area_mm2=area,
    )


if __name__ == "__main__":
    run(sample())
