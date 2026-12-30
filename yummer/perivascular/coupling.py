"""Conditional coincidence of disjoint tumor programs in and away from blood-wall neighborhoods."""

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from arborst.common import require, tsv

from ..core import SAMPLES
from .base import BANDS, HERE, RESULTS, WORK, bands, fields, prior, sample, save
from .compartments import CONFIG, read, score
from .data import load

CASES = [
    "pooled",
    "band",
    "field",
    "yield",
    "background_area",
    "main",
    "fine",
    "profile",
    "restricted",
    "guard",
    "inner",
    "small",
    "nuclear",
    "interior",
    "cross_IFN",
    "cross_division",
    "IFN_high",
    "division_high",
]
MODES = {
    "nuclear": ("nuclear", "nuclear"),
    "interior": ("interior", "interior"),
    "cross_IFN": ("non_nuclear", "nuclear"),
    "cross_division": ("nuclear", "non_nuclear"),
}


def draws(n, a, b, rng, reps):
    """Sum hypergeometric draws with fixed margins, grouping identical strata."""
    selected = (a > 0) & (b > 0) & (a < n) & (b < n)
    out = np.full(reps, np.minimum(a[~selected], b[~selected]).sum(), dtype="i8")
    options, count = np.unique(np.column_stack((n, a, b))[selected], axis=0, return_counts=True)
    for (m, k, v), num in zip(options, count, strict=True):
        support = np.arange(max(0, k + v - m), min(k, v) + 1)
        prob = hypergeom.pmf(support, m, k, v)
        require(np.isclose(prob.sum(), 1.0), "Invalid probability table")
        out += rng.multinomial(num, prob / prob.sum(), size=reps) @ support
    return out


def compare(division, ifn, keys, block=None, rng=None, reps=0):
    """Exactly retain non-informative strata for total overlap. Use common support for rates."""
    require(len(division) == len(ifn) and division.dtype == ifn.dtype == bool, "Binary programs")
    _, idx = np.unique(np.column_stack(keys), axis=0, return_inverse=True)
    idx = idx.ravel()
    n = np.bincount(idx)
    a = np.bincount(idx[division], minlength=len(n))
    b = np.bincount(idx[ifn], minlength=len(n))
    z = np.bincount(idx[ifn & division], minlength=len(n))
    expected = a * b / n
    excess = z - expected
    wt = b * (n - b) / n
    variance = a * b * (n - a) * (n - b) / (n.astype(float) ** 2 * np.maximum(n - 1, 1))
    support = wt > 0
    informative = variance > 0
    require(np.max(np.abs(excess[~informative]), initial=0) < 1e-10, "Fixed strata")
    values = {
        "N": len(idx),
        "D": a.sum(),
        "I": b.sum(),
        "both": z.sum(),
        "expected": expected.sum(),
        "total_excess_pp": 100 * excess.sum() / len(idx),
        "conditional_sd": np.sqrt(variance.sum()),
        "strata": len(n),
        "variable_strata": int(informative.sum()),
        "variable_cells": n[informative].sum(),
        "eligible": n[support].sum(),
        "eligible_I": b[support].sum(),
        "weight": wt.sum(),
    }
    if reps:
        ref = draws(n, a, b, rng, reps)
        values.update(
            draws=reps,
            null_lo=np.quantile(ref, 0.025),
            null_hi=np.quantile(ref, 0.975),
            null_mean=ref.mean(),
            null_sd=ref.std(),
        )
    if support.any():
        pos = 100 * np.average(z[support] / b[support], weights=wt[support])
        neg = 100 * np.average((a - z)[support] / (n - b)[support], weights=wt[support])
        require(np.isclose(pos - neg, 100 * excess.sum() / wt.sum()), "Matched gap")
        values.update(with_I=pos, without_I=neg, delta=pos - neg)
    if block is not None and support.any():
        loc = np.full(len(n), -1, np.int64)
        loc[idx] = block
        require(np.array_equal(loc[idx], block), "Crossing blocks")
        _, bin_id = np.unique(loc[support], return_inverse=True)
        sums = np.bincount(bin_id.ravel(), weights=excess[support])
        weights = np.bincount(bin_id.ravel(), weights=wt[support])
        nn = len(weights)
        if nn > 1:
            drop = 100 * (sums.sum() - sums) / (weights.sum() - weights)
            mult = rng.multinomial(nn, np.ones(nn) / nn, size=3000)
            boot = 100 * (mult @ sums) / (mult @ weights)
            values.update(
                blocks=nn,
                drop_min=drop.min(),
                drop_max=drop.max(),
                lo=np.quantile(boot, 0.025),
                hi=np.quantile(boot, 0.975),
            )
    return values


def population(a, z, f, mode):
    c = a.c
    use = (c.region & c.group.eq("tumor")).to_numpy()
    if mode in ("guard", "restricted"):
        use &= c.guard.eq("tumor").to_numpy()
    if mode in ("inner", "restricted"):
        use &= c.inner.to_numpy()
    if mode in ("small", "restricted"):
        use &= c.area_um2.to_numpy() <= 180
    if mode == "restricted":
        use &= ~c.source.to_numpy() & ~c.has_endothelial.to_numpy()
    d_mode, i_mode = MODES.get(mode, ("Q20", "Q20"))
    D = score(z["division", d_mode])
    I = score(z["IFN", i_mode])
    if mode == "IFN_high":
        I &= z["IFN", "Q20"].sum(1) >= 5
    if mode == "division_high":
        D &= z["division", "Q20"].sum(1) >= 5
    band = bands(a.d["base"])
    xy = c[["x_um", "y_um"]].to_numpy()
    key = fields(*xy.T, 100 if mode == "fine" else 200)
    block = fields(*xy.T, 800)
    depth = c.background.to_numpy() // (50 if mode == "fine" else 100)
    area = np.searchsorted([50, 80, 120, 180], c.area_um2.to_numpy())
    keys = [band, key, depth, area]
    if mode == "profile":
        profile = a.d["id"]
        keys = [band, profile, depth, area]
        block = fields(f.anchor_x_um, f.anchor_y_um, 800)[profile - 1]
    elif mode == "pooled":
        keys = [np.zeros(len(c), int)]
        block = None
    elif mode == "band":
        keys = [band]
        block = None
    elif mode == "field":
        keys = [band, key]
    elif mode == "yield":
        keys = [band, key, depth]
    elif mode == "background_area":
        keys = [band, depth, area]
        block = None
    return D, I, use, band, keys, block


def gradient(a, z, f, mode, seed):
    """Compare both marker strata on exactly the same cells' covariate support."""
    D, I, use, band, keys, block = population(a, z, f, mode)
    near = band == 0
    use &= near | (band == 2)
    keys = keys[1:]
    strata = np.unique(np.column_stack(keys), axis=0, return_inverse=True)[1].ravel()
    groups = 2 * I.astype(int) + near
    n = np.bincount(strata[use] * 4 + groups[use], minlength=(strata.max() + 1) * 4).reshape(-1, 4)
    keep = (n > 0).all(1)
    use &= keep[strata]
    if not keep.any():
        return None
    matched = n[keep].astype(float)
    weights = 1 / (1 / matched).sum(1)
    counts = np.bincount(strata[use & D] * 4 + groups[use & D], minlength=n.size).reshape(-1, 4)
    rates = 100 * counts[keep] / matched
    tag = np.zeros(len(n), dtype=int)
    tag[strata[use]] = block[use]
    require(np.array_equal(tag[strata[use]], block[use]), "Block overlap")
    _, ix = np.unique(tag[keep], return_inverse=True)
    w = np.bincount(ix.ravel(), weights=weights)
    common = np.average(rates, weights=weights, axis=0)
    noI = common[1] - common[0]
    yesI = common[3] - common[2]
    result = {
        "case": mode,
        "field_strata": len(weights),
        "blocks": len(w),
        "cells": int(matched.sum()),
        "weight": weights.sum(),
        "division_neg_near": common[1],
        "division_neg_outer": common[0],
        "neg_gradient": noI,
        "division_pos_near": common[3],
        "division_pos_outer": common[2],
        "pos_gradient": yesI,
        "change": yesI - noI,
    }
    for j, k in enumerate(["neg_outer", "neg_near", "pos_outer", "pos_near"]):
        result["n_" + k] = int(matched[:, j].sum())
    if len(w) > 1:
        block_y = np.bincount(
            ix.ravel(), weights=weights * (rates[:, 3] - rates[:, 2] - rates[:, 1] + rates[:, 0])
        )
        drop = (block_y.sum() - block_y) / (w.sum() - w)
        reps = np.random.default_rng(seed).multinomial(len(w), np.ones(len(w)) / len(w), size=3000)
        draw = reps @ block_y / (reps @ w)
        result.update(
            lo=np.quantile(draw, 0.025),
            hi=np.quantile(draw, 0.975),
            drop_min=drop.min(),
            drop_max=drop.max(),
        )
    return result


def run(name):
    a = load(name)
    parents = [prior(k, name) for k in ("compartments", "junction", "state")]
    z, path = read(name, a)
    table = WORK / name / "profile_states.parquet"
    f = pd.read_parquet(table)
    seed = CONFIG["seed"] + SAMPLES.index(name)
    rng = np.random.default_rng(seed)
    result = []
    for mode in CASES:
        D, I, use, band, keys, block = population(a, z, f, mode)
        for j, domain in enumerate([*BANDS, "whole"]):
            sel = use if j == 4 else use & (band == j)
            val = compare(
                D[sel],
                I[sel],
                [col[sel] for col in keys],
                None if block is None else block[sel],
                rng,
                CONFIG["draws"] if mode == "main" else 0,
            )
            result.append({"case": mode, "band": domain, **val})
    df = pd.DataFrame(result)
    records = [
        gradient(a, z, f, mode, seed)
        for mode in ("main", "field", "yield", "guard", "inner", "nuclear", "interior", "profile")
    ]
    comparisons = pd.DataFrame([r for r in records if r])
    inputs = [*a.sources, *parents, HERE / "compartments.py", HERE / "coincidence.json"]
    orig = RESULTS / name / "bands.tsv"
    old = pd.read_csv(orig, sep="\t").query("group=='tumor' and case=='base' and unit=='pct'")
    for k, mark in [("D", "division"), ("I", "IFN"), ("both", "joint")]:
        expected = old[old.marker == mark].set_index("band").loc[BANDS].y.to_numpy()
        current = df.query("case=='main'").set_index("band")
        require(
            np.array_equal(current.loc[BANDS, k], expected)
            and current.loc["whole", k] == expected.sum(),
            "Band replay",
        )
    primary = df.query("case=='main' and band!='whole'")
    require(
        np.isclose(primary.expected.sum(), current.loc["whole", "expected"]), "Expectations must add"
    )
    files = [RESULTS / name / k for k in ("coincidence.tsv", "by_inflammation.tsv")]
    print(
        df.query("band=='whole' or case=='main'")[
            [
                "case",
                "band",
                "N",
                "D",
                "I",
                "both",
                "expected",
                "total_excess_pp",
                "eligible",
                "with_I",
                "without_I",
                "delta",
                "lo",
                "hi",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(comparisons.round(2).to_string(index=False))
    tsv(df, files[0])
    tsv(comparisons, files[1])
    save("coupling", files, [*inputs, orig], name, [*a.cache, path, table])


if __name__ == "__main__":
    run(sample())
