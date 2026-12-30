"""Independent marker and depth audits of the secondary fibroblast and myeloid differences."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arborst.common import require

from .base import HERE, TARGETS, before, bh, div, finish, tab
from .context_cells import OTHER, ROLES, SERVE, folder
from .replicate import exact
from .skin import rarefied
from .wound_source import MOUSE

TRIALS = [*SERVE, "ribosome_control"]


def rules(d, group):
    k = ROLES[group]
    label = d.label.eq(group)
    mark = d[k + "_call"]
    core = d[k + "_isolated"]
    alt = d[[v for v in OTHER if v != k]].max(axis=1)
    masks = {
        "assigned": label,
        "independent": mark,
        "isolated": core,
        "both": label & mark,
        "mixed": label & alt.ge(2),
        "no_other": label & alt.eq(0),
        "moderate": mark & d.common.between(1000, 8000),
        "deep": mark & d.common.ge(2000),
    }
    if group == "Fibroblast":
        masks.update(
            {
                "matrix": mark & d.matrix.ge(3),
                "not_matrix": mark & d.matrix.lt(3),
                "myofibroblast": mark & d.contractile.ge(3),
                "interstitial": mark & d.interstitial.ge(3),
                "DP_DS_low": mark & d.DP.lt(2) & d.DS.lt(2),
            }
        )
    else:
        masks.update(
            {s: mark & d[s].ge(2) for s in ["macrophage", "monocyte", "resident", "neutrophil"]}
        )
        masks.update(
            {
                "no_matrix_RNA": label & d.fib.eq(0),
                "matrix_RNA": label & d.fib.ge(1),
                "matrix_multi": label & d.fib.ge(2),
                "no_EC_RNA": label & d.ec.eq(0),
            }
        )
    return masks


def rates(d):
    data = []
    for group in ROLES:
        sets = rules(d, group)
        for name, sel in sets.items():
            t = d[sel]
            common = int(t.common.sum())
            molecules = t[TARGETS].sum()
            for k in TARGETS:
                y = t[k].to_numpy()
                baseline = d.loc[sets["assigned"], k].sum()
                q = rarefied(t.common, y, depth=1000)
                hits = np.isfinite(q)
                data.append(
                    {
                        "group": group,
                        "rule": name,
                        "gene": k,
                        "cells": len(t),
                        "common": common,
                        "total": t.total.sum(),
                        "count": y.sum(),
                        "all_assigned": baseline,
                        "detected": (y > 0).sum(),
                        "one_k": hits.sum(),
                        "equal_pct": 100 * q[hits].mean() if hits.any() else np.nan,
                        "cpm": div(y.sum(), common, 1e6).item(),
                        "full_cpm": div(y.sum(), t.total.sum(), 1e6).item(),
                        "mean_cpm": div(y, t.common, 1e6).mean() if len(t) else np.nan,
                        "ratio_to_cdc": (molecules[k] + 0.5) / (molecules.Cdc42 + 0.5)
                        if len(t)
                        else np.nan,
                        "fraction": div(molecules[k], molecules.sum(), 100).item(),
                        "median": t.common.median() if len(t) else np.nan,
                    }
                )
    return data


def adjusted(t, terms):
    n = len(t)
    if n < 20:
        return []
    lib = t.other.to_numpy()
    good = lib >= 100
    if good.sum() < 20:
        return []
    t = t[good]
    lib = lib[good]
    # Fixed depth bins are approximately 15 percent apart, capped only by observed values.
    b = [np.floor(5 * np.log2(lib)).astype(int)]
    if "complexity" in terms:
        b.append(t.complexity.to_numpy() // 200)
    if "subtype" in terms:
        b.append(pd.factorize(t.subtype)[0])
    ix = np.unique(np.column_stack(b), axis=0, return_inverse=True)[1].ravel()
    count = np.bincount(ix)
    values = np.log1p(1e4 * t[[k + "_umi" for k in TRIALS]].to_numpy() / lib[:, None])
    out = []
    for k in TARGETS:
        hit = t[k].to_numpy() > 0
        pos = np.bincount(ix, weights=hit)
        expected = pos[ix] / count[ix]
        wt = np.where(hit, 1 - expected, expected)
        total = wt[hit].sum()
        if total < 3 or min(hit.sum(), (~hit).sum()) < 5:
            continue
        require(np.isclose(total, wt[~hit].sum()), "Unequal standardization mass")
        a = wt[hit] @ values[hit] / total
        z = wt[~hit] @ values[~hit] / total
        for j, name in enumerate(TRIALS):
            out.append(
                {
                    "gene": k,
                    "panel": name,
                    "terms": terms,
                    "delta": a[j] - z[j],
                    "positive": a[j],
                    "negative": z[j],
                    "cells": len(t),
                    "used": np.count_nonzero(wt),
                    "target": hit.sum(),
                    "mass": total,
                }
            )
    return out


def context(data):
    rates_all = []
    co = []
    for library, d in data.groupby("library", observed=True):
        row = {
            "library": library,
            "study": d.study.iloc[0],
            "sample": d["sample"].iloc[0],
            "sex": d.sex.iloc[0],
            "day": d.day.iloc[0],
        }
        rates_all.extend([row | r for r in rates(d)])
        for rule, mask in [
            ("independent", d.fib_call),
            ("concordant", d.fib_call & d.label.eq("Fibroblast")),
            ("assigned", d.label.eq("Fibroblast")),
        ]:
            controls = ["depth", "depth complexity"]
            if d.subtype.iloc[0] != "-":
                controls.extend(["depth subtype", "depth complexity subtype"])
            for key in controls:
                co.extend([row | {"rule": rule} | r for r in adjusted(d[mask], key)])
    return pd.DataFrame(rates_all), pd.DataFrame(co)


def sign_units(co):
    out = []
    for key, d in co.groupby(["study", "rule", "terms", "gene", "panel"], observed=True):
        v = d.delta.to_numpy()
        n = (v != 0).sum()
        p = binomtest((v > 0).sum(), n).pvalue if n >= 3 else 1
        out.append(
            dict(zip(["study", "rule", "terms", "gene", "panel"], key, strict=True))
            | {
                "n": len(v),
                "positive": (v > 0).sum(),
                "median": np.median(v),
                "low": v.min(),
                "high": v.max(),
                "unwounded": d.delta[d.day == 0].median(),
                "wounded": d.delta[d.day > 0].median(),
                "p": p,
            }
        )
    a = pd.DataFrame(out)
    match = a.study.eq(MOUSE) & a.rule.eq("independent") & a.terms.eq("depth") & a.panel.isin(SERVE)
    require(match.sum() == 24, "Context family")
    a.loc[match, "q"] = bh(a.p[match])
    return a


def sensitivity(rates):
    out = []
    for key, d in rates[rates.study.eq(MOUSE)].groupby(["group", "rule", "gene"]):
        meta = dict(zip(["group", "rule", "gene"], key, strict=True))
        for k in ["cpm", "full_cpm", "mean_cpm", "equal_pct", "ratio_to_cdc", "fraction"]:
            m = d.one_k if k == "equal_pct" else d.cells
            pick = d[(m >= 10) & d[k].notna()].copy()
            # For the ratio, take the log directly with a half-molecule offset on both counts.
            if k == "ratio_to_cdc":
                pick[k] = pick[k] - 1
            out.append(meta | {"measure": k} | exact(pick, k))
    return pd.DataFrame(out)


def contributions(x):
    y = x.query(
        'rule=="assigned" or rule=="mixed" or rule=="matrix_RNA" or rule=="matrix_multi" or rule=="no_other" or rule=="independent" or rule=="both"'
    )
    z = y.groupby(["study", "sample", "group", "gene", "rule"], as_index=False, observed=True)[
        ["cells", "count", "common", "detected", "all_assigned", "total"]
    ].sum()
    z["cpm"] = div(z["count"], z.common, 1e6)
    z["source_share"] = div(z["count"], z.all_assigned, 100)
    z.loc[z.rule.eq("independent"), "source_share"] = np.nan
    return z


def main():
    deps = [before(f"context_{i}", True) for i in range(21)]
    m = pd.concat([pd.read_parquet(folder(i)) for i in range(21)], ignore_index=True)
    require(len(m) == 259401 + 107778, "QC changed")
    r, c = context(m)
    tests = sensitivity(r)
    signs = sign_units(c)
    comp = contributions(r)
    print(
        tests.query(
            'rule in ["assigned","both","isolated","independent","no_matrix_RNA","moderate","macrophage"] & measure=="cpm"'
        )[["group", "gene", "rule", "n0", "n4", "delta", "p", "omit_min", "omit_max"]]
        .round(4)
        .to_string(index=False)
    )
    print(
        signs[signs.q.notna()][["gene", "panel", "n", "positive", "median", "unwounded", "wounded", "q"]]
        .round(4)
        .to_string(index=False)
    )
    files = [
        tab("context_rates", r),
        tab("context_tests", tests),
        tab("context_admixture", comp),
        tab("context_programs", c),
        tab("context_sign", signs),
    ]
    finish(
        "context",
        files,
        [
            Path(__file__),
            HERE / "compartment_plan.json",
            HERE / "context_cells.py",
            HERE / "replicate.py",
            HERE / "skin.py",
            *deps,
        ],
        units=m.library.nunique(),
        cells=len(m),
        notes="The sensitivity comparisons are post-discovery. BH applies to the 24 independent fibroblast context checks only.",
    )


if __name__ == "__main__":
    main()
