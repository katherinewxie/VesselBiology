"""Spatial sensitivity within the observed pair. No fields count as animal replicates."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import readj, require, sha, tsv, writej

from ..balance import continuous
from ..core import CACHE, check
from .domains import STEP, P, counts, depth, read_masks, scores, support
from .matrices import MAIN, O, T
from .measure import FIELDS, quantify

TARGETS = [
    "wall_pct",
    "profile_mm2",
    "multi_pct",
    "multi_mm2",
    "four_pct",
    "four_mm2",
    "near50_pct",
    "near_multi_pct",
    "average_um",
    "ec_mm2",
    "direct_pct",
    "ec_held_mm2",
    "far100_pct",
    "raw_held",
    "raw_core",
]
BANDS = [400, 800, 1200]
RATES = FIELDS | {"raw_held": ("held_umi", 1e6), "raw_core": ("core_umi", 1e6)}
COEFS = np.array([RATES[k][1] for k in TARGETS])
COUNT = ["area", *[RATES[k][0] for k in TARGETS]]


def units(name):
    f = O / name
    initial = readj(f / "measured.json")
    check(T / name, initial["cache"])
    raw = readj(f / "molecules.json")
    require(
        raw["tiles"] == sha(T / name / "raw_rna.npz")
        and initial["boundary"] == raw["basis"] == sha(O / "boundary.json"),
        "Inconsistent grid",
    )
    with np.load(T / name / "units.npz") as src:
        a = dict(src)
    with np.load(T / name / "raw_rna.npz") as src:
        a.update(held_umi=src["held"], core_umi=src["core"], q20=src["genic"])
    return a


def matrix(u, keep):
    return np.stack([u[k][keep] for k in COUNT], axis=-1).astype(np.float64)


def rates(x):
    return x[..., 1:] * COEFS / x[..., 0, None]


def blocks(u, m, side, ox=0, oy=0):
    require(side % STEP == ox % STEP == oy % STEP == 0, "Block origin")
    r, c = np.nonzero(m)
    pos = np.column_stack([(r * STEP + oy) // side, (c * STEP + ox) // side])
    keys, code = np.unique(pos, return_inverse=True, axis=0)
    data = matrix(u, m)
    out = np.zeros((len(keys), data.shape[1]))
    np.add.at(out, code.ravel(), data)
    require((out[:, 0] > 0).all() and np.allclose(out.sum(axis=0), data.sum(axis=0)), "Block partition")
    return out, keys


def bootstrap(x, n, rng):
    k = len(x)
    # The sums, with each observed block drawn at equal probability, keep tissue areas.
    w = rng.multinomial(k, np.full(k, 1 / k), size=n)
    return rates(w @ x)


def delete_one(x):
    return rates(x.sum(axis=0) - x)


def effective(w):
    return w.sum() ** 2 / (w @ w)


def spatial(us, ms):
    rng = np.random.default_rng(P["seed"])
    out = []
    delete = []
    for side in BANDS:
        for bx, by in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            ox, oy = bx * side // 2, by * side // 2
            a, ka = blocks(us[0], ms[0], side, ox, oy)
            b, kb = blocks(us[1], ms[1], side, ox, oy)
            s = rates(a.sum(axis=0))
            r = rates(b.sum(axis=0))
            change = bootstrap(b, P["draws"], rng) - bootstrap(a, P["draws"], rng)
            joint = np.vstack([r - delete_one(a), delete_one(b) - s])
            q = np.quantile(change, [0.025, 0.5, 0.975], axis=0)
            meta = {
                "width": side,
                "shift_x": ox,
                "shift_y": oy,
                "n_s": len(a),
                "n_r": len(b),
                "effective_s": effective(a[:, 0]),
                "effective_r": effective(b[:, 0]),
            }
            for i, metric in enumerate(TARGETS):
                out.append(
                    {
                        **meta,
                        "metric": metric,
                        "s": s[i],
                        "r": r[i],
                        "delta": r[i] - s[i],
                        "resample_low": q[0, i],
                        "resample_median": q[1, i],
                        "resample_high": q[2, i],
                        "positive_share": (change[:, i] > 0).mean(),
                        "delete_low": joint[:, i].min(),
                        "delete_high": joint[:, i].max(),
                    }
                )
            for j, (sample, key) in enumerate(
                zip(np.repeat(MAIN, [len(a), len(b)]), np.vstack([ka, kb]), strict=True)
            ):
                delete.append(
                    {
                        **meta,
                        "sample": sample,
                        "row": key[0],
                        "col": key[1],
                        **dict(zip(TARGETS, joint[j], strict=True)),
                    }
                )
    return pd.DataFrame(out), pd.DataFrame(delete)


def worst_ratio(base, choices):
    """Tight min and max of (fixed + any subset) numerator/denominator.

    At a minimum every optional block below the optimum must be added
    and every block above it must be omitted. The maximum reverses that order.
    """
    require(base[0] > 0 and (choices[:, 0] > 0).all(), "Unsupported ambiguity set")
    lows = []
    highs = []
    for j in range(1, len(base)):
        order = np.argsort(choices[:, j] / choices[:, 0])
        stats = []
        for ix in (order, order[::-1]):
            v = np.vstack([base[[0, j]], base[[0, j]] + np.cumsum(choices[ix][:, [0, j]], axis=0)])
            stats.append(v[:, 1] / v[:, 0])
        lows.append(stats[0].min())
        highs.append(stats[1].max())
    return np.array(lows) * COEFS, np.array(highs) * COEFS


def ambiguity(us, regions):
    rows = []
    for level in ["panels", "cutoffs"]:
        x = []
        for j, r in enumerate(regions):
            core = r["intersection"] if level == "panels" else r["hi120"] & r["lo80"] & r["main"]
            possible = r["union"] if level == "panels" else r["hi120"] | r["lo80"] | r["main"]
            y = matrix(us[j], core).sum(axis=0)
            contested = possible & ~core
            optional, _ = blocks(us[j], contested, 100)
            bounds = worst_ratio(y, optional)
            x.append((bounds, len(optional), y[0], optional[:, 0].sum()))
        for i, key in enumerate(TARGETS):
            row = {"set": level, "metric": key}
            for tag, (limits, n, firm, fuzzy) in zip(["s", "r"], x, strict=True):
                row.update(
                    {
                        tag + "_blocks": n,
                        tag + "_fixed": firm,
                        tag + "_disputed": fuzzy,
                        tag + "_low": limits[0][i],
                        tag + "_high": limits[1][i],
                    }
                )
            rows.append(
                {
                    **row,
                    "delta_low": row["r_low"] - row["s_high"],
                    "delta_high": row["r_high"] - row["s_low"],
                }
            )
    return pd.DataFrame(rows)


def weighted_quantile(x, w, q):
    order = np.argsort(x)
    a = np.cumsum(w[order])
    return x[order][np.searchsorted(a, a[-1] * q)]


def tissue_checks(name, u, m):
    dapi = np.load(CACHE / name / "dapi.npy", mmap_mode="r")
    tissue = support(name)
    require(
        sha(CACHE / name / "dapi.npy") == readj(CACHE / name / "intake.json")["files"]["dapi.npy"],
        "DAPI changed",
    )
    parts = counts(dapi.astype(float) * tissue)
    mass = u["area"]
    smooth = ndi.gaussian_filter(parts, 1.5) / np.maximum(
        1, ndi.gaussian_filter(mass.astype(float), 1.5)
    )
    median = weighted_quantile(smooth[m], mass[m], 0.5)
    mad = weighted_quantile(np.abs(smooth[m] - median), mass[m], 0.5)
    limit = median + 3 * 1.4826 * mad
    high = (smooth > limit) & m
    lab, n = ndi.label(high, np.ones((3, 3)))
    size = np.bincount(lab.ravel(), weights=mass.ravel(), minlength=n + 1)
    streak = (lab > 0) & (size[lab] >= 100000)
    drop = ndi.distance_transform_edt(~streak) * STEP <= 50 if streak.any() else streak
    masks = {"all": m, "no_bright": m & ~high, "no_strip": m & ~drop}
    for k, l, h in [("no_decile", 0, 0.9), ("middle", 0.10, 0.90)]:
        lo, hi = [weighted_quantile(smooth[m], mass[m], v) for v in (l, h)]
        masks[k] = m & (smooth >= lo) & (smooth <= hi)
    # Equal area thirds along the long axis use position only.
    ij = np.column_stack(np.nonzero(m))
    w = mass[m]
    axis = np.linalg.eigh(np.cov(ij.T, aweights=w))[1][:, -1]
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    proj = np.indices(m.shape).reshape(2, -1).T @ axis
    proj = proj.reshape(m.shape)
    left, right = [weighted_quantile(proj[m], w, v) for v in [1 / 3, 2 / 3]]
    masks["third_1"] = m & (proj <= left)
    masks["third_2"] = m & (proj > left) & (proj <= right)
    masks["third_3"] = m & (proj > right)
    require(np.array_equal(sum(masks["third_" + str(i)].astype(int) for i in (1, 2, 3)), m), "Thirds")
    np.savez_compressed(T / name / "bright.npz", streak=streak, drop=drop, high=high)
    rows = []
    for k, sel in masks.items():
        row = quantify(u, sel)
        rows.append(
            dict(
                sample=name,
                scenario=k,
                median=median,
                mad=mad,
                cutoff=limit,
                main=mass[m].sum(),
                drop=mass[m & ~sel].sum(),
                stripe=mass[streak].sum(),
                **row,
            )
        )
    return pd.DataFrame(rows)


def frame(name, u, m, d):
    """Fields include only the portion inside the independently localized region."""
    h, w = m.shape
    ids = np.arange(h)[:, None] // 8 * ((w + 7) // 8) + np.arange(w)[None, :] // 8
    keys, group = np.unique(ids[m], return_inverse=True)

    def tally(v):
        return np.bincount(group, weights=v[m], minlength=len(keys))

    row, col = np.divmod(keys, (w + 7) // 8)
    data = pd.DataFrame(
        {
            "sample": name,
            "row": row,
            "col": col,
            "area": tally(u["area"]),
            "cells": tally(u["cells"]),
            "width_um": 200,
        }
    )
    data["edge_um"] = tally(u["area"] * depth(m)) / data.area
    data["cut_um"] = tally(u["edge_sum"]) / data.area
    data["score"] = tally(u["area"] * d["disk"]) / data.area
    data["immune"] = tally(u["immune"]) / data.cells
    data["matrix"] = tally(u["matrix"]) / data.cells
    data["cell_mm2"] = data.cells * 1e6 / data.area
    for k in [
        "area",
        "wall",
        "multi_wall",
        "profiles",
        "multi",
        "four",
        "four_wall",
        "direct",
        "ec",
        "near50",
        "near_multi",
        "held_umi",
    ]:
        data[k] = tally(u[k]).astype(int)
    for k in TARGETS:
        count, multiplier = RATES[k]
        data[k] = tally(u[count]) * multiplier / data.area
    groupdata = pd.read_parquet(T / name / "local_cells.parquet")
    z = groupdata[groupdata.region]
    key = z.iy // 8 * ((w + 7) // 8) + z.ix // 8
    data["median_counts"] = z.groupby(key).transcript_counts.median().reindex(keys).to_numpy()
    data["eligible"] = (data.area >= 24000) & (data.cells > 0)
    require(data.area.sum() == u["area"][m].sum() and data.cells.sum() == len(z), "Field accounting")
    require(data.loc[data.eligible, COVARIATES].notna().all().all(), "Missing tissue covariate")
    return data


BASE = ["edge_um", "score"]
COVARIATES = BASE + ["cell_mm2", "immune", "matrix", "cut_um", "median_counts"]
MODELS = {
    "position": BASE[:1],
    "enrichment": BASE,
    "cellularity": BASE + ["cell_mm2"],
    "context": BASE + ["cell_mm2", "immune", "matrix"],
    "depth": BASE + ["cell_mm2", "immune", "matrix", "median_counts"],
    "tissue": ["cut_um", "immune", "matrix", "cell_mm2"],
    "all": COVARIATES,
}
DESIGNS = {
    "eligible": "Eligible fields",
    "strata": "Shared score and boundary bins",
    "position": "Region edge distance",
    "enrichment": "Edge and tumor score",
    "cellularity": "Add cell density",
    "context": "Add immune and matrix fractions",
    "depth": "Add RNA yield",
    "tissue": "Repeat earlier tissue and density model",
    "all": "All seven tissue features",
}


def strata(frames):
    codes = []
    info = []
    for d in frames:
        k = np.digitize(d.edge_um, [100, 250, 500]) * 8 + np.digitize(d.score, [120, 140, 160, 180, 200])
        codes.append(k)
        info.append(d.loc[d.eligible].groupby(k[d.eligible]).area.agg(["size", "sum"]))
    shared = info[0].join(info[1], lsuffix="s", rsuffix="r", how="inner")
    shared = shared.loc[(shared.sizes >= 3) & (shared.sizer >= 3)]
    if len(shared) == 0:
        return None
    m = 1 / (1 / shared.sums + 1 / shared.sumr)
    return [
        np.where(d.eligible, d.area * (m / v["sum"]).reindex(k, fill_value=0).fillna(0).to_numpy(), 0)
        for d, k, v in zip(frames, codes, info, strict=True)
    ]


def adjusted(frames):
    rows = []
    for design in DESIGNS:
        if design == "eligible":
            weights = [d.area.to_numpy() * d.eligible.to_numpy() for d in frames]
        elif design == "strata":
            weights = strata(frames)
        else:
            weights = continuous(frames, MODELS[design])
        for sample, d, w in zip(
            MAIN, frames, weights if weights is not None else [None, None], strict=True
        ):
            if w is None:
                rows.append({"design": design, "sample": sample, "supported": False})
                continue
            w = w / w.sum()
            d[design + "_weight"] = w
            good = w > 0
            n = effective(w)
            result = {
                k: np.average(d[k].to_numpy()[good], weights=w[good]) for k in COVARIATES + TARGETS
            }
            rows.append(
                dict(
                    design=design,
                    sample=sample,
                    supported=True,
                    n=good.sum(),
                    effective=n,
                    max_weight=float(w.max()),
                    area=d.area[good].sum(),
                    **result,
                )
            )
        if weights is not None and design in MODELS:
            for k in MODELS[design]:
                require(np.isclose(rows[-1][k], rows[-2][k], rtol=1e-7, atol=1e-7), "Unbalanced means")
    return pd.DataFrame(rows)


def run():
    us = [units(n) for n in MAIN]
    regions = [read_masks(n) for n in MAIN]
    ms = [r["main"] for r in regions]
    block, deleted = spatial(us, ms)
    disputed = ambiguity(us, regions)
    frames = [frame(n, u, m, scores(n)) for n, u, m in zip(MAIN, us, ms, strict=True)]
    balanced = adjusted(frames)
    bright = pd.concat(
        [tissue_checks(n, u, m) for n, u, m in zip(MAIN, us, ms, strict=True)], ignore_index=True
    )
    by = {
        "blocks": block,
        "omissions": deleted,
        "bounds": disputed,
        "weighted": balanced,
        "fields": pd.concat(frames, ignore_index=True),
        "position": bright,
    }
    for k, t in by.items():
        tsv(t, O / (k + ".tsv"))
    writej(
        O / "spatial.json",
        {
            "sources": {n: sha(O / n / "measured.json") for n in MAIN},
            "boundary": sha(O / "boundary.json"),
            "exports": {k + ".tsv": sha(O / (k + ".tsv")) for k in by},
            "program": sha(Path(__file__)),
        },
    )
    print(
        block[(block.shift_x == 0) & (block.shift_y == 0) & (block.metric.isin(TARGETS[:5]))]
        .round(4)
        .to_string(index=False)
    )
    print(
        balanced[
            ["design", "sample", "effective", "wall_pct", "profile_mm2", "multi_pct", "multi_mm2"]
        ].round(3)
    )
    print(bright[["sample", "scenario", "area", "stripe", "wall_pct", "profile_mm2"]].round(3))


if __name__ == "__main__":
    run()
