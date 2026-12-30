"""Check spatial scale and the assignment of disjoint cells to the two RNA summaries."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from arborst.common import require

from ..response.base import MODULES
from .base import DRAW, HERE, SEED, before, finish, get_spatial, loadtab, tab
from .spatial import blocks, group_reduce

MET = "glycolysis_hypoxia"
DRIVERS = ["Rhoj", "Cdc42", "Cdc42ep4", "Foxc2", "Ccl2", "IFN", "division"]
PROGRAM = MODULES[MET]
GENES = [*DRIVERS, MET, *PROGRAM, *["omit_" + k for k in PROGRAM]]
PAIRINGS = [(k, MET) for k in DRIVERS] + [("Rhoj", s) for s in GENES[len(DRIVERS) + 1 :]]


def weighted_ranks(v, w):
    """Centered midranks for integer replication weights, including tied observations."""
    order = np.argsort(v, kind="stable")
    x = v[order]
    left = np.searchsorted(x, v, side="left")
    right = np.searchsorted(x, v, side="right")
    c = np.column_stack([np.zeros(len(w)), np.cumsum(w[:, order], axis=1)])
    return (c[:, left] + c[:, right] - c[:, [-1]]) * 0.5


def resample_corr(a, b, w):
    x = weighted_ranks(a, w)
    y = weighted_ranks(b, w)
    xx = (x * x * w).sum(1)
    yy = (y * y * w).sum(1)
    num = (x * y * w).sum(1)
    return np.divide(num, np.sqrt(xx * yy), where=xx * yy > 0, out=np.full(len(num), np.nan))


def rank_corr(t, cov):
    r = rankdata(t, axis=0)
    if cov is not None:
        v = np.column_stack([np.ones(len(r)), rankdata(cov, axis=0)])
        r = r - v @ np.linalg.lstsq(v, r, rcond=None)[0]
    r -= r.mean(axis=0)
    sd = r.std(axis=0)
    return np.divide(r, sd, where=sd > 1e-9, out=np.full(r.shape, np.nan))


def extract(c, g, z, mode):
    x = z[mode]

    def count(k):
        ix = g.get_indexer(MODULES.get(k, [k]))
        require(ix.min() >= 0, "Absent regional program")
        return x[:, ix].sum(1)

    values = np.column_stack([count(k) for k in [*DRIVERS, MET, *PROGRAM]])
    values = np.column_stack([values, values[:, [len(DRIVERS)]] - values[:, -len(PROGRAM) :]])
    excl = {*DRIVERS, *PROGRAM, *MODULES["division"], *MODULES["IFN"]} - {"division", "IFN"}
    lib = c[mode].to_numpy()
    other = lib - x[:, g.get_indexer(sorted(excl))].sum(1)
    require((other >= 0).all(), "Negative background")
    return np.column_stack([np.ones(len(x), int), lib, values, other, c.area_um2, c.wall_um, c.edge])


def estimate(side, scenario, raw, ids, groups, split, den=1, control=0, pairs=PAIRINGS):
    tile = groups[ids]
    x = raw[ids]
    b, m = group_reduce(tile, np.hstack([x * (split[:, None] == k) for k in range(2)]))
    m = m.reshape(len(b), 2, -1)
    ok = (m[:, :, 0].min(1) >= 10) & (m[:, :, den].min(1) > 0)
    b, m = b[ok], m[ok]
    require(len(m) >= 12, "Too few fields for " + scenario)
    rates = m[:, :, 2 : 2 + len(GENES)] / m[:, :, [den]]
    pooled = m.sum(1)
    technical = pooled[:, -4:] / pooled[:, [0]]
    state = pooled[:, [2 + GENES.index(k) for k in ("IFN", "division")]] / pooled[:, [1]]
    cov = [None, technical, np.column_stack([technical, state])][control]
    a, beta = [rank_corr(rates[:, j], cov) for j in range(2)]
    rho = rank_corr(pooled[:, 2 : 2 + len(GENES)] / pooled[:, [den]], cov)
    out = []
    for left, right in pairs:
        if control == 2 and left in ["IFN", "division"]:
            continue
        i, j = GENES.index(left), GENES.index(right)
        ab = a[:, i] @ beta[:, j] / len(m)
        ba = a[:, j] @ beta[:, i] / len(m)
        out.append(
            {
                "side": side,
                "scenario": scenario,
                "first": left,
                "second": right,
                "fields": len(m),
                "cells": int(pooled[:, 0].sum()),
                "ab": ab,
                "ba": ba,
                "split": (ab + ba) / 2,
                "pooled": rho[:, i] @ rho[:, j] / len(m),
            }
        )
    return pd.DataFrame(out), b, m, rates


def primary(side, fields, m, values):
    parent = (fields // 1000 // 4) * 1000 + fields % 1000 // 4
    levels, idx = np.unique(parent, return_inverse=True)
    blocks = len(levels)
    rng = np.random.default_rng(SEED + 211 * ord(side))
    copies = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=DRAW)
    omit = 1 - np.eye(blocks)
    weight = np.vstack([np.ones(blocks), omit, copies])[:, idx]
    outputs = []
    samples = {}
    for key in DRIVERS:
        i, j = GENES.index(key), GENES.index(MET)
        v = (
            resample_corr(values[:, 0, i], values[:, 1, j], weight)
            + resample_corr(values[:, 1, i], values[:, 0, j], weight)
        ) / 2
        samples[key] = v[1 + blocks :]
        lo, hi = np.quantile(samples[key], [0.025, 0.975])
        outputs.append(
            {
                "side": side,
                "anchor": key,
                "fields": len(fields),
                "blocks": blocks,
                "rho": v[0],
                "low": lo,
                "high": hi,
                "omit_min": v[1 : 1 + blocks].min(),
                "omit_max": v[1 : 1 + blocks].max(),
            }
        )
    table = pd.DataFrame({"side": side, "x": fields % 1000, "y": fields // 1000, "block": parent})
    for half, prefix in enumerate(["A", "B"]):
        t = m[:, half]
        frame = pd.DataFrame(
            t[:, : 2 + len(DRIVERS) + 1].astype(int), columns=["cells", "total", *DRIVERS, MET]
        )
        table = pd.concat([table, frame.add_prefix(prefix + "_")], axis=1)
    return outputs, samples, table


def section(side):
    c, g, z = get_spatial(side)
    core = c.region & c.group.eq("tumor")
    idx = np.flatnonzero(core)
    pts = blocks(c, 200)
    raw = extract(c, g, z, "Q20")
    rng = np.random.default_rng(SEED + 2 * ord(side))
    rng.integers(2, size=len(idx))
    tag = rng.integers(2, size=len(idx))
    df, fields, x, rates = estimate(side, "main", raw, idx, pts, tag)
    info, samples, tile = primary(side, fields, x, rates)
    prior = loadtab("field_correlations")
    match = prior[
        (prior.side == side) & prior.width.eq(200) & prior.gene.eq(MET) & prior.anchor.eq("Rhoj")
    ].iloc[0]
    require(
        np.allclose(
            df.iloc[0][["ab", "ba", "split", "pooled"]].astype(float),
            match[["ab", "ba", "split", "pooled"]].astype(float),
        )
        and np.isclose(info[0]["rho"], match.split),
        "Primary rank replay",
    )
    rows = [df]
    for key, col, n in [
        ("technical", 1, 1),
        ("with_states", 1, 2),
        ("independent_depth", -4, 0),
        ("per_cell", 0, 0),
    ]:
        rows.append(estimate(side, key, raw, idx, pts, tag, col, n)[0])
    for mode in ["nuclear", "interior", "nuclear_interior"]:
        rows.append(estimate(side, mode, extract(c, g, z, mode), idx, pts, tag)[0])
    for width, shift in [(100, 0), (200, 100), (400, 0)]:
        rows.append(estimate(side, f"grid_{width}_{shift}", raw, idx, blocks(c, width, shift), tag)[0])
    for name, mask in [
        ("guard", c.region & c.guard.eq("tumor")),
        ("no_vascular", core & ~c.source & ~c.ambiguous & ~c.has_endothelial),
        ("interior_tumor", core & c.inner),
        ("far", core & (c.wall_um > 50)),
        ("near", core & (c.wall_um <= 25)),
    ]:
        use = np.flatnonzero(mask)
        rows.append(estimate(side, name, raw, use, pts, rng.integers(2, size=len(use)))[0])
    for j in range(100):
        rows.append(
            estimate(
                side, f"split_{j}", raw, idx, pts, rng.integers(2, size=len(idx)), pairs=[("Rhoj", MET)]
            )[0]
        )
    return pd.concat(rows, ignore_index=True), info, samples, tile


def main():
    deps = [before("association"), before("native_S", True), before("native_R", True)]
    a, s, x, v = section("S")
    b, r, y, w = section("R")
    scenarios = pd.concat([a, b])
    extra = []
    for i, k in enumerate(DRIVERS):
        change = y[k] - x[k]
        lo, hi = np.quantile(change, [0.025, 0.975])
        extra.append(
            {"side": "R-S", "anchor": k, "rho": r[i]["rho"] - s[i]["rho"], "low": lo, "high": hi}
        )
    summary = pd.DataFrame([*s, *r, *extra])
    print(summary.round(4).to_string(index=False))
    print(
        scenarios[
            (scenarios["first"] == "Rhoj")
            & (scenarios.second == MET)
            & (~scenarios.scenario.str.startswith("split_"))
        ].pivot(index="scenario", columns="side", values="split")
    )
    finish(
        "regional",
        [
            tab("regional_variants", scenarios),
            tab("regional_estimates", summary),
            tab("regional_fields", pd.concat([v, w])),
        ],
        [Path(__file__), HERE / "regional_plan.json", HERE / "spatial.py", *deps],
        genes=PROGRAM,
        draws=DRAW,
        interpretation="Post hoc rank correlations across fields using disjoint cells. Block intervals conditional on one split and two fixed tissue sections.",
    )


if __name__ == "__main__":
    main()
