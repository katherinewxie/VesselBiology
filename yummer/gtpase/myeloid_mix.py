"""Accounting for myeloid RNA changes using observed marker groups, by section."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from . import micro, panel_map
from .base import DRAW, HERE, SEED, before, div, finish, tab
from .myeloid_context import MATRIX, TUMOR
from .spatial import blocks, group_reduce

GENES = ["three_wound", *micro.REPAIR, "Rhoj", "Cdc42", "Cdc42ep4"]
SOURCE = ["main", "two", "Vcan", "mature", "guard", "tight", "nuclear", "interior", "restricted"]


def parts(total, observed):
    """Arrays are section x draw x class (x gene)."""
    w = div(total, total.sum(2, keepdims=True))[:, :, :, None]
    rate = div(observed, total[:, :, :, None], 1e4)
    within = (rate[1] - rate[0]) * w.mean(0)
    composition = (w[1] - w[0]) * rate.mean(0)
    delta = np.diff(div(observed.sum(2), total.sum(2)[:, :, None], 1e4), axis=0)[0]
    require(np.allclose((within[0] + composition[0]).sum(0), delta[0], atol=1e-10), "Decomposition")
    return rate, w, within, composition, delta


def read(side):
    c, g, z, x, genes = panel_map.read(side)
    masks, state, bg = micro.evidence(c, g, z["Q20"])
    y = {}
    for key in ["Q20", "nuclear", "interior"]:
        v, _ = micro.matrix(g, z[key])
        y[key] = v[:, micro.READ.get_indexer(GENES)].astype("i8")
    marker = z["Q20"][:, g.get_loc("Ccr2")].astype("i8")
    idx = genes.get_indexer(TUMOR + MATRIX)
    require(idx.min() >= 0, "Markers")
    clean = x[:, idx].sum(1).A1 == 0
    return c, masks, state, bg, y, marker, clean


def selected(data, name):
    c, masks, state, _bg, y, m, clean = data
    cohort = "myeloid_" + name if name in ["guard", "tight"] else "myeloid"
    use = masks[cohort].copy()
    if name == "restricted":
        use &= clean
    mode = name if name in ("nuclear", "interior") else "Q20"
    group = state["ccr"] if name == "Vcan" else m >= (2 if name == "two" else 1)
    group = group.astype(int)
    if name == "mature":
        group += 2 * state["mature"].astype(int)
    b = blocks(c)[use]
    n = c[mode].to_numpy()[use]
    return group[use], n, y[mode][use], b


def aggregate(data, name, side):
    group, n, y, b = selected(data, name)
    cs = 4 if name == "mature" else 2
    d = np.column_stack([np.ones(len(n)), n, y, y > 0, (y[:, 1:4] > 0).sum(1) >= 2]).astype("i8")
    v = (d[:, None, :] * (group[:, None, None] == np.arange(cs)[None, :, None])).reshape(len(n), -1)
    idx, z = group_reduce(b, v)
    rng = np.random.default_rng(SEED + 8371 + ord(side))
    draw = (
        rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=DRAW)
        if name == "main"
        else np.empty((0, len(idx)))
    )
    q = np.vstack([np.ones(len(idx)), draw]) @ z
    q = q.reshape(len(q), cs, -1)
    require((q[0, :, 1] > 0).all(), "No support for " + name)
    return q, len(idx)


def quantiles(row, tag, x):
    row[tag] = x[0]
    if len(x) > 1:
        v = x[1:][np.isfinite(x[1:])]
        row[tag + "_finite"] = len(v)
        row[tag + "_low"], row[tag + "_high"] = (
            np.quantile(v, [0.025, 0.975]) if len(v) > 0 else (np.nan, np.nan)
        )


def decompose(a, b, name):
    (s, ns), (r, nr) = aggregate(a, name, "S"), aggregate(b, name, "R")
    d = np.stack([s, r])
    k = len(GENES)
    rate, w, within, composition, delta = parts(d[:, :, :, 1], d[:, :, :, 2 : 2 + k])
    rows = []
    for j in range(d.shape[2]):
        for i, g in enumerate(GENES):
            row = {"rule": name, "group": j, "gene": g, "S_blocks": ns, "R_blocks": nr}
            for h, side in enumerate("SR"):
                z = d[h, 0, j]
                for label, value in zip(
                    ["cells", "total", "count", "any", "share", "rate"],
                    [
                        int(z[0]),
                        int(z[1]),
                        int(z[2 + i]),
                        int(z[2 + k + i]),
                        w[h, 0, j, 0],
                        rate[h, 0, j, i],
                    ],
                    strict=True,
                ):
                    row[side + "_" + label] = value
                if not i:
                    row[side + "_multi"] = int(z[-1])
            for tag, value in [
                ("fold", div(rate[1, :, j, i], rate[0, :, j, i])),
                ("within", within[:, j, i]),
                ("composition", composition[:, j, i]),
                ("delta", delta[:, i]),
                ("sum_within", within[:, :, i].sum(1)),
                ("sum_composition", composition[:, :, i].sum(1)),
            ]:
                quantiles(row, tag, value)
            rows.append(row)
    return rows


def matched(a, b):
    """Standardize within marker groups using the existing depth and geometry strata."""
    data = []
    for h, (c, masks, state, bg, y, m, clean) in enumerate((a, b)):
        idx = masks["myeloid"]
        cols = ["area", "wall", "mature"]
        q = pd.DataFrame({k: state[k][idx] for k in cols})
        q["depth"] = bg[idx] // 150
        q["arm"] = h
        q["ccr"] = m[idx] > 0
        q["total"] = c.depth.to_numpy()[idx]
        q["multiple"] = (y["Q20"][idx, 1:4] > 0).sum(1) >= 2
        q[GENES] = y["Q20"][idx]
        data.append(q)
    t = pd.concat(data, ignore_index=True)
    out = []
    for j in range(2):
        z = t[t.ccr == bool(j)]
        for design in ["depth area", "depth area wall mature"]:
            s = z.groupby(design.split(), observed=True).ngroup().to_numpy()
            arm = z.arm.to_numpy()
            count = np.stack([np.bincount(s[arm == i], minlength=s.max() + 1) for i in range(2)])
            mass = count[0] * count[1] / count.sum(0)
            require(mass.sum() > 0, "Empty strata")
            for i, side in enumerate("SR"):
                use = arm == i
                r = z[use]
                w = mass[s[use]] / count[i, s[use]]
                w /= w.sum()
                require(
                    np.allclose(np.bincount(s[use], weights=w, minlength=len(mass)), mass / mass.sum()),
                    "Different overlap",
                )
                for gene in GENES:
                    value = r[gene].to_numpy()
                    out.append(
                        {
                            "design": design,
                            "group": j,
                            "side": side,
                            "gene": gene,
                            "cells": len(r),
                            "used": (w > 0).sum(),
                            "effective": 1 / (w @ w),
                            "strata": (mass > 0).sum(),
                            "total": w @ r.total,
                            "rate": 1e4 * (w @ value) / (w @ r.total),
                            "pct": 100 * (w @ (value > 0)),
                            "pct_multi": 100 * (w @ r.multiple) if gene == "three_wound" else np.nan,
                        }
                    )
    return pd.DataFrame(out)


def main():
    deps = [before(k) for k in ["micro", "myeloid_context", "native_S", "native_R"]]
    a, b = read("S"), read("R")
    t = pd.DataFrame([row for name in SOURCE for row in decompose(a, b, name)])
    m = matched(a, b)
    print(
        t.query("gene=='three_wound'")[
            [
                "rule",
                "group",
                "S_cells",
                "R_cells",
                "S_rate",
                "R_rate",
                "fold",
                "fold_low",
                "fold_high",
                "sum_within",
                "sum_composition",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(m.query("gene=='three_wound'").round(3).to_string(index=False))
    finish(
        "myeloid_mix",
        [tab("mix_myeloid", t), tab("mix_matched", m)],
        [
            Path(__file__),
            HERE / "myeloid_mix_plan.json",
            HERE / "myeloid_context.py",
            HERE / "spatial.py",
            Path(panel_map.__file__),
            Path(micro.__file__),
            *deps,
        ],
        draws=DRAW,
    )


if __name__ == "__main__":
    main()
