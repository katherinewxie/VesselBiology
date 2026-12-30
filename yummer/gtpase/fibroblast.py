"""Post hoc checks of whether cell depth, RNA states and detection account for RNA balance."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arborst.common import require

from .base import HERE, TARGETS, before, bh, finish, loadtab, tab
from .context_cells import SERVE, SETS, folder
from .wound_source import MOUSE, POOLED

CASES = [("H20", 4), ("P20", 7), (MOUSE, 4), (POOLED, 3), (POOLED, 7)]
ORDER = [
    "raw",
    "depth",
    "quality",
    "surface",
    "chemokine",
    "matrix",
    "interstitial",
    "contractile",
    "state",
    "subtype",
]


def outcomes(d):
    """Single-cell checks on the same scale, with and without matching."""
    a = d.Rhoq.to_numpy()
    b = d.Cdc42.to_numpy()
    return np.column_stack(
        (
            a,
            b,
            a > 0,
            b > 0,
            (a == 1) & (b == 0),
            (a == 0) & (b == 1),
            d.other,
            d.complexity,
            d.marker_Ly6a > 0,
            d.marker_Pdgfra > 0,
            d.chemokine > 0,
            d.matrix > 0,
        )
    )


def overlap(ids, x, min_cells=3):
    """Harmonic mean of cell fractions across all units on common support."""
    units, keys = np.unique(ids, return_inverse=True)
    keys = keys.ravel()
    levels, bins = np.unique(x, axis=0, return_inverse=True)
    bins = bins.ravel()
    sizes = np.bincount(keys)
    tab = np.zeros((len(units), len(levels)), int)
    np.add.at(tab, (keys, bins), 1)
    supported = (tab >= min_cells).all(0)
    if not supported.any():
        return None
    keep = supported[bins]
    ref = np.zeros(len(levels))
    ref[supported] = 1 / (sizes[:, None] / tab[:, supported]).sum(0)
    ref /= ref.sum()
    weight = ref[bins] / tab[keys, bins]
    require(np.allclose(np.bincount(keys, weights=weight), 1), "Unit mass")
    miness = np.min(1 / np.bincount(keys, weights=weight**2))
    require(miness > 0 and np.isfinite(miness), "Effective size")
    return keep, weight, supported.sum(), miness


def strata(d):
    # No use of the day or outcome genes. Complexity and depth omit all selected markers.
    raw = np.ones(len(d), int)
    depth = np.floor(np.log2(np.maximum(1, d.other.to_numpy()))).astype(int)
    complexity = d.complexity.to_numpy() // 500
    f = (d.marker_Ly6a > 0).astype(int) * 2 + (d.marker_Pdgfra > 0).astype(int)
    yield "raw", raw[:, None]
    yield "depth", depth[:, None]
    yield "quality", np.column_stack([depth, complexity])
    yield "surface", np.column_stack([depth, f])
    for kind in ["chemokine", "matrix", "interstitial", "contractile"]:
        z = np.log1p(1e4 * d[kind + "_umi"] / np.maximum(1, d.other))
        yield kind, np.column_stack([depth, pd.qcut(z, 3, labels=False, duplicates="drop").fillna(0)])
    signatures = np.column_stack(
        [d[k + "_umi"] for k in ["matrix", "interstitial", "chemokine", "contractile"]]
    )
    yield "state", np.column_stack([depth, np.where(signatures.sum(1) > 0, signatures.argmax(1), 4)])
    if d.subtype.nunique() > 1:
        yield "subtype", np.column_stack([depth, pd.factorize(d.subtype)[0]])


def units(data, study, day, rule):
    rows = []
    use = data[(data.study == study) & data.day.isin([0, day])]
    if rule == "marker":
        keep = use.fib_call
    else:
        keep = use.label.eq("Fibroblast")
        if rule == "both":
            keep = keep & use.fib_call
    d = use[keep]
    if d.library.nunique() != use.library.nunique() or d.library.value_counts().min() < 10:
        return []
    y = outcomes(d)
    for name, x in strata(d):
        source = overlap(d.library.to_numpy(), x)
        if source is None:
            continue
        support, w, n, miness = source
        for lib, ix in d.groupby("library", observed=True).indices.items():
            p = d.iloc[ix[0]]
            used = support[ix].sum()
            avg = w[ix] @ y[ix]
            counts = avg[:6] * used

            def r(k, counts=counts):
                return np.log2((counts[k] + 0.5) / (counts[k + 1] + 0.5))

            rows.append(
                {
                    "study": study,
                    "end": day,
                    "day": p.day,
                    "library": lib,
                    "sex": p.sex,
                    "rule": rule,
                    "design": name,
                    "original": len(ix),
                    "used": used,
                    "n_strata": n,
                    "ess": 1 / (w[ix] @ w[ix]),
                    "min_ess": miness,
                    "ratio": r(0),
                    "detect": r(2),
                    "single": r(4),
                    "Rhoq": counts[0],
                    "Cdc42": counts[1],
                    "det_q": counts[2],
                    "det_c": counts[3],
                    "one_q": counts[4],
                    "one_c": counts[5],
                    "other": avg[6],
                    "complexity": avg[7],
                    "Ly6a": avg[8],
                    "Pdgfra": avg[9],
                    "chemokine": avg[10],
                    "matrix": avg[11],
                }
            )
    return rows


def evaluate(v):
    keys = ["study", "end", "rule", "design"]
    rows = []
    for group, d in v.groupby(keys, sort=False):
        res = dict(zip(keys, group, strict=True))
        for col in [
            "ratio",
            "detect",
            "single",
            "other",
            "complexity",
            "Ly6a",
            "Pdgfra",
            "chemokine",
            "matrix",
        ]:
            m = d.groupby(["sex", "day"])[col].mean().unstack()
            require(m.notna().all().all() and m.shape[1] == 2, "Incomplete contrast")
            res[col] = (m.iloc[:, 1] - m.iloc[:, 0]).mean()
        rows.append(
            res
            | {
                "min_ess": d.ess.min(),
                "min_coverage": (d.used / d.original).min(),
                "n": d.used.sum(),
                "units": len(d),
                "n_strata": d.n_strata.iloc[0],
                "min_molecules": d[["Rhoq", "Cdc42"]].min().min(),
                "min_singles": d[["one_q", "one_c"]].min().min(),
            }
        )
    return pd.DataFrame(rows)


def relative_scores(d):
    """Exactly one RNA of a pair. Compare distinct markers within depth and complexity bins."""
    rows = []
    for library, z in d[d.fib_call & (d.other >= 100)].groupby("library"):
        for left, right in [("Rhoq", "Cdc42"), ("Rhoj", "Cdc42"), ("Rhoq", "Rhoj")]:
            t = z[z[left] + z[right] == 1]
            y = t[left].to_numpy()
            if min(y.sum(), len(y) - y.sum()) < 10:
                continue
            x = np.column_stack([np.floor(np.log2(t.other) * 2), t.complexity // 500])
            k = np.unique(x, axis=0, return_inverse=True)[1].ravel()
            p = np.bincount(k, weights=y) / np.bincount(k)
            w = abs(p[k] - y)
            mass = w @ y
            if mass < 5:
                continue
            for key in SERVE:
                f = ["marker_" + g for g in SETS[key] if g not in SETS["fib"] and "marker_" + g in t]
                score = np.log1p(1e4 * t[f].sum(axis=1) / t.other).to_numpy()
                effect = (w * (2 * y - 1)) @ score / mass
                rows.append(
                    {
                        "library": library,
                        "study": t.study.iloc[0],
                        "day": t.day.iloc[0],
                        "pair": left + "/" + right,
                        "panel": key,
                        "n_left": y.sum(),
                        "n_right": len(y) - y.sum(),
                        "mass": mass,
                        "n": (w > 0).sum(),
                        "delta": effect,
                    }
                )
    return pd.DataFrame(rows)


def sign(t):
    rows = []
    for (study, pair, panel), d in t.groupby(["study", "pair", "panel"]):
        z = d.delta[d.delta.abs() > 1e-12]
        rows.append(
            {
                "study": study,
                "pair": pair,
                "panel": panel,
                "n": len(z),
                "positive": (z > 0).sum(),
                "median": d.delta.median(),
                "low": d.delta.min(),
                "high": d.delta.max(),
                "p": binomtest(int((z > 0).sum()), len(z)).pvalue
                if study == MOUSE and len(z)
                else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    use = df.study == MOUSE
    require(use.sum() == 24, "Panel set")
    df.loc[use, "q"] = bh(df.p[use].fillna(1))
    return df


def main():
    deps = [before("balance")]
    names = [
        "study",
        "day",
        "label",
        "sex",
        "subtype",
        "library",
        "other",
        "complexity",
        "fib_call",
        *TARGETS,
        *SERVE,
        *[k + "_umi" for k in SERVE],
        "marker_Ly6a",
        "marker_Pdgfra",
    ]
    names.extend(["marker_" + k for v in SERVE for k in SETS[v] if k not in SETS["fib"]])
    import pyarrow.parquet as pq

    names = sorted(
        set(names) & set.intersection(*(set(pq.ParquetFile(folder(i)).schema.names) for i in range(21)))
    )
    parts = []
    for i in range(21):
        deps.append(before("context_" + str(i), True))
        parts.append(pd.read_parquet(folder(i), columns=names))
    d = pd.concat(parts, ignore_index=True)
    libs = pd.DataFrame(
        [r for k, day in CASES for rule in ["atlas", "marker", "both"] for r in units(d, k, day, rule)]
    )
    out = evaluate(libs)
    check = (
        loadtab("balance_tests")
        .query("lineage=='Fibroblast' and gene=='Rhoq/Cdc42' and offset==0.5")
        .set_index("method")
    )
    for rule, target in [("atlas", "atlas"), ("marker", "independent"), ("both", "both")]:
        value = (
            out[out.rule.eq(rule) & out.design.eq("raw")]
            .set_index("study")
            .loc[["H20", "P20", MOUSE], "ratio"]
        )
        require(
            np.allclose(check.loc[target, ["h20", "p20", "held"]].astype(float), value),
            "RNA ratio replay",
        )
    scores = relative_scores(d)
    signs = sign(scores)
    print(
        out.query("rule=='atlas'")[
            ["study", "end", "design", "ratio", "detect", "single", "min_ess", "min_coverage"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(signs[signs.study == MOUSE].sort_values("p").head(8).round(4).to_string(index=False))
    finish(
        "fibroblast",
        [
            tab("fib_overlap", out),
            tab("fib_units", libs),
            tab("fib_pairs", scores),
            tab("fib_signs", signs),
        ],
        [
            Path(__file__),
            HERE / "context_cells.py",
            HERE / "compartment_plan.json",
            HERE / "sorted_plan.json",
            *deps,
        ],
        controls=names,
        n_units=d.library.nunique(),
        note="Post hoc all-library common support, within-study and sex-balanced where possible. Exact binomial sign tests over mice only in GSE280067.",
    )


if __name__ == "__main__":
    main()
