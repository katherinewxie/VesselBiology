"""Compare both paralogs directly within fibroblast-like cells across three settings.

The only probability test here uses one matched contrast per GSE208205 library.
Spatial results are descriptive. Nothing in either section measures Rhoq.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arborst.common import require, tsv

from ..response.base import GATES
from ..tumor.matrices import PUBLIC
from . import context_cells as cm
from . import panel_map, stroma_cells, stroma_local
from .base import DRAW, HERE, SEED, TARGETS, before, div, finish, loadtab, tab
from .myeloid_context import select
from .spatial import blocks, group_reduce
from .stroma_cells import FOLDER, SETS

PRIMARY = "Rhoq vs Rhoj"
FULL = (SETS["chemokine"], SETS["interstitial"])
SHARED = (SETS["shared_chemo"], SETS["shared_inter"])
MAPGENES = [*TARGETS[:2], *SHARED[0], *SHARED[1]]


def contrast(background, score, left, right, extra=()):
    """Effective sample sizes and overlap-weighted means by matched stratum."""
    n = len(background)
    require(
        n == len(score) == len(left) == len(right)
        and not (left & right).any()
        and (background >= 100).all()
        and np.isfinite(score).all(),
        "Comparison inputs",
    )
    depth = np.floor(np.log2(background) * 5).astype(int)
    key = np.unique(np.column_stack([depth, *extra]), axis=0, return_inverse=True)[1].ravel()
    a, b = [np.bincount(key[arm], minlength=n) for arm in [left, right]]
    tot = np.maximum(a + b, 1)
    weights = np.vstack([left * (b / tot)[key], right * (a / tot)[key]])
    mass = weights[0].sum()
    overlap = (a > 0) & (b > 0)
    support = n >= 20 and min(left.sum(), right.sum()) >= 5 and mass >= 3 - 1.0e-10
    require(np.isclose(weights[1].sum(), mass), "Unbalanced weights")
    info = {
        "cells": n,
        "left": int(left.sum()),
        "right": int(right.sum()),
        "strata": int(overlap.sum()),
        "matched_left": int(a[overlap].sum()),
        "matched_right": int(b[overlap].sum()),
        "mass": mass,
        "supported": bool(support),
    }
    if not support:
        return info
    avg = weights @ score / mass
    for name, v in zip(["left", "right"], avg, strict=True):
        for col, x in zip(["chem", "inter", "chem_pct", "inter_pct"], v, strict=True):
            info[name + "_" + col] = x
    return info | {
        "chem": avg[0, 0] - avg[1, 0],
        "inter": avg[0, 1] - avg[1, 1],
        "delta": (avg[0, 0] - avg[0, 1]) - (avg[1, 0] - avg[1, 1]),
    }


def extract(data):
    """Unique cell subsets and source molecules are audited before matching."""
    out = {}
    for k in TARGETS:
        if k in data:
            out[k.lower() + "_count"] = int(data[k].sum())
            out[k.lower() + "_positive"] = int(data[k].gt(0).sum())
    if "Rhoq" in data:
        out["joint"] = int((data.Rhoq.gt(0) & data.Rhoj.gt(0)).sum())
    return out


def arm(data, pair):
    x = data[pair[0]].to_numpy() > 0
    if len(pair) == 1:
        return x, ~x
    y = data[pair[1]].to_numpy() > 0
    return x & ~y, y & ~x


def scores(a, panel, omit=None):
    x = np.column_stack(
        [a[["marker_" + g for g in genes if g != omit]].sum(axis=1).to_numpy() for genes in panel]
    )
    return np.column_stack([np.log1p(x * 1e4 / a.other.to_numpy()[:, None]), 100.0 * (x > 0)])


def compare(data, source, unit, label, variant="main"):
    spatial = source == "Xenium"
    tumor = source == "GSE208205"
    d = data[data.other.ge(100)]
    name = {"source": source, "unit": unit, "label": label, "variant": variant}
    total = name | {"gate": len(data), "eligible": len(d), "background": int(d.other.sum())} | extract(d)
    pairs = [("Cdc42",), ("Rhoj",), ("Rhoj", "Cdc42")]
    if not spatial:
        pairs.extend([("Rhoq",), ("Rhoq", "Cdc42"), ("Rhoq", "Rhoj")])
    rows = []

    def add(a, tag, panel, extra=(), omit=None, primary=False):
        y = scores(a, panel, omit)
        for pair in [("Rhoq", "Rhoj")] if primary else pairs:
            result = contrast(a.other.to_numpy(), y, *arm(a, pair), extra)
            rows.append(name | {"design": tag, "comparison": " vs ".join(pair)} | result)

    if spatial:
        add(d, "block", SHARED, [d.block.to_numpy()])
        add(d, "depth", SHARED)
    else:
        add(d, "depth", FULL)
        add(d, "projected", SHARED)
        if variant == "main":
            add(d[(d.Rhoq + d.Rhoj) == 1], "singleton", FULL, primary=True)
            add(
                d,
                "quality",
                FULL,
                [d.Cdc42.gt(0).to_numpy(), (d.complexity // 200).to_numpy()],
                primary=True,
            )
            if source == "atlas":
                add(d, "subtype", FULL, [pd.factorize(d.subtype)[0]], primary=True)
            if tumor:
                for gene in [*FULL[0], *FULL[1]]:
                    add(d, "omit_" + gene, FULL, omit=gene, primary=True)
    return total, rows


def section(side):
    c, _, _, x, g = panel_map.read(side)
    gate = {k for spec in GATES.values() for k in spec["genes"].split()}
    require(not gate.intersection(MAPGENES) and "Rhoq" not in g, "Check Xenium genes")
    num = select(x, g, MAPGENES)
    bg = (
        c.depth.to_numpy()
        - select(x, g, sorted(gate)).sum(axis=1).to_numpy()
        - num.sum(axis=1).to_numpy()
    )
    require((bg >= 0).all(), "Overlapping background")
    area = blocks(c)
    d = num.rename(columns={k: "marker_" + k for k in MAPGENES[2:]}).assign(other=bg, block=area)
    summary, rows, raw, draws = [], [], [], {}
    num["chemokine"] = num[SHARED[0]].sum(1)
    num["interstitial"] = num[SHARED[1]].sum(1)
    for rule, v in [("group", "main"), ("tight", "tight")]:
        keep = (c.region & c[rule].eq("stromal")).to_numpy()
        a, vals = compare(d[keep], "Xenium", side, "stromal", v)
        summary.append(a)
        rows.extend(vals)
        y = num[keep].to_numpy()
        den = c.depth.to_numpy()[keep]
        bins, t = group_reduce(area[keep], np.column_stack([den, y]))
        n = len(bins)
        require(n > 1 and len(y) >= 20, "Insufficient spatial coverage")
        rng = np.random.default_rng(SEED + 1721 + ord(side))
        sims = rng.multinomial(n, np.full(n, 1 / n), size=DRAW)
        z = np.vstack([t.sum(0), sims @ t])
        rate = div(z[:, 1:], z[:, :1], 1e4)
        for j, k in enumerate(num):
            raw.append(
                {
                    "side": side,
                    "variant": v,
                    "gene": k,
                    "cells": len(y),
                    "blocks": n,
                    "total": den.sum(),
                    "count": y[:, j].sum(),
                    "detected": int((y[:, j] > 0).sum()),
                    "rate": rate[0, j],
                }
            )
            draws[(v, k)] = rate[:, j]
    return summary, rows, raw, draws


def sections():
    summary, rows, raw, draws = [], [], [], {}
    for side in "SR":
        a, b, c, d = section(side)
        summary += a
        rows += b
        raw += c
        draws[side] = d
    effects = []
    for (v, k), s in draws["S"].items():
        r = draws["R"][(v, k)]
        row = {"variant": v, "gene": k, "S": s[0], "R": r[0]}
        for name, y in [("delta", r - s), ("fold", div(r, s))]:
            t = y[1:][np.isfinite(y[1:])]
            lo, hi = np.quantile(t, [0.025, 0.975]) if len(t) >= 0.95 * DRAW else (np.nan, np.nan)
            row.update({name: y[0], name + "_n": len(t), name + "_low": lo, name + "_high": hi})
        effects.append(row)
    return summary, rows, pd.DataFrame(raw), pd.DataFrame(effects)


def primary(d):
    whole = d[
        (d.source == "GSE208205")
        & (d.design == "depth")
        & (d.variant == "main")
        & (d.comparison == PRIMARY)
    ]
    require(whole.unit.nunique() == len(whole) == 6, "Incomplete tumor series")
    values = whole.delta.dropna().to_numpy()
    nonzero = values[values != 0]
    positive = int((nonzero > 0).sum())
    p = binomtest(positive, len(nonzero), 0.5, alternative="two-sided").pvalue if len(nonzero) else 1.0
    return pd.DataFrame(
        [
            {
                "attempted": 6,
                "eligible": len(values),
                "positive": positive,
                "negative": int((nonzero < 0).sum()),
                "zero": len(values) - len(nonzero),
                "p": p,
                "success": bool(positive == 6 and p <= 0.05),
            }
        ]
    )


def main():
    require(
        [g for g in cm.SETS["interstitial"] if g not in cm.SETS["fib"]] == FULL[1]
        and FULL[0] == cm.SETS["chemokine"],
        "Marker lists",
    )
    projected = set(loadtab("panel_S").gene)
    require(
        all([g for g in v if g in projected] == s for v, s in zip(FULL, SHARED, strict=True)),
        "Projected gene lists",
    )
    deps = [
        before(k)
        for k in ("marker_check", "roles", "spatial", "panel_S", "panel_R", "native_S", "native_R")
    ]
    summary, rows, local, estimates = sections()
    ids = loadtab("melanoma_rates").groupby("sample").arm.first().to_dict()
    cache = []
    for i, sample in enumerate(PUBLIC):
        d = stroma_cells.read(i)
        deps += stroma_cells.inputs(i)
        cache += list(stroma_cells.paths(i))
        main_mask = d.label.eq("matrix")
        for label, mask in [
            ("main", main_mask),
            ("marker", d.fib_call),
            ("isolated", main_mask & d.fib_isolated & d.tumor.eq(0)),
        ]:
            a, b = compare(d[mask], "GSE208205", sample, ids[sample], label)
            summary.append(a)
            rows.extend(b)
    for i in range(21):
        deps.append(before(f"context_{i}", True))
        x = pd.read_parquet(cm.folder(i))
        for lib, z in x.groupby("library", observed=True):
            a, b = compare(
                z[z.fib_call], "atlas" if i == 20 else z.study.iloc[0], lib, z["sample"].iloc[0]
            )
            summary.append(a)
            rows.extend(b)
    inventory = pd.DataFrame(summary)
    out = pd.DataFrame(rows)
    test = primary(out)
    tables = {
        "stroma_inventory": inventory,
        "stroma_effects": out,
        "stroma_test": test,
        "stroma_spatial": local,
        "stroma_intervals": estimates,
    }
    query = out[(out.comparison == PRIMARY) & (out.variant == "main") & (out.design == "depth")]
    print(query.groupby("source").delta.agg(["size", "count", "median", "min", "max"]))
    print(
        query[query.source == "GSE208205"][
            ["unit", "label", "cells", "left", "right", "chem", "inter", "delta"]
        ].round(3)
    )
    print(test.to_string(index=False), flush=True)
    tables.update(stroma_local.measure(local))
    sources, files = stroma_local.sources()
    deps += sources
    cache += files
    if sys.argv[1:] == ["preview"]:
        for name, v in tables.items():
            tsv(v, FOLDER / (name + ".tsv"))
        return
    require(not sys.argv[1:], "Unexpected arguments")
    finish(
        "stroma",
        [tab(k, t) for k, t in tables.items()],
        [
            Path(__file__),
            Path(panel_map.__file__),
            HERE / "spatial.py",
            HERE.parent / "response/base.py",
            HERE.parent / "response/plan.json",
            HERE.parent / "response/refcheck/plan.json",
            HERE.parent / "response/refcheck/sources.py",
            HERE.parent / "tumor/matrices.py",
            *deps,
        ],
        cache,
        success=bool(test.success.iloc[0]),
        primary=PRIMARY,
        scope="One two-sided sign test. No treatment comparison or local Rhoq.",
    )


if __name__ == "__main__":
    main()
