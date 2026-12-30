"""Predefined six-pair contrast with explicit pilot, lane and cell-selection sensitivities."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha

from .base import HERE, TARGETS, WORK, before, div, finish, loadtab, tab

PLAN = HERE / "paired_plan.json"
PIN = "61319dea9f1b1a1826b9c40602643527258bc9e13d529bbcc3a8a283ce127dc8"
SETS = {k: v.split() for k, v in readj(HERE / "compartment_plan.json")["features"].items()}
IDS = ["M" + str(i) for i in range(1, 7)]
OTHER = ["my", "epi", "ec", "mural"]


def signs(delta):
    """Each mouse contributes a single paired change, irrespective of cell depth."""
    d = np.asarray(delta, float)
    require(d.ndim == 1 and np.isfinite(d).all() and 1 < len(d) <= 7, "Invalid pairs")
    w = np.array(list(product([-1, 1], repeat=len(d))))
    observed = d.mean()
    null = w @ d / len(d)
    loo = (d.sum() - d) / (len(d) - 1)
    return {
        "n": len(d),
        "effect": observed,
        "fold": 2**observed,
        "positive": (d > 0).sum(),
        "permutations": len(null),
        "p": np.mean(abs(null) >= abs(observed) - 1e-12),
        "omit_min": loo.min(),
        "omit_max": loo.max(),
    }


def classify(d):
    found = {k: [v for v in SETS[k] if v in d] for k in ["fib", *OTHER]}
    require(
        len(found["fib"]) == len(SETS["fib"]) and min(len(v) for v in found.values()) >= 5,
        "Insufficient markers",
    )
    counts = {k: (d[v] > 0).sum(axis=1) for k, v in found.items()}
    anchor = (d[["Pdgfra", "Dcn", "Lum"]] > 0).any(axis=1)
    fail = pd.DataFrame({k: counts[k] for k in OTHER}).max(axis=1)
    chosen = anchor & (counts["fib"] >= 3) & (fail < 2)
    original = d.label == "Fibroblast"
    return {
        "main": chosen,
        "same_lane": chosen & ((d.condition == "intact") | d.library.str.endswith("rep2")),
        "other_lane": chosen & ((d.condition == "intact") | d.library.str.endswith("rep1")),
        "authors": original,
        "both": chosen & original,
        "strict": chosen & (fail == 0),
        "quality": chosen & d.features.between(200, 5000) & (d.mt_percent <= 5),
        "Sca1": chosen & d.Ly6a.gt(0),
        "PDGFRA": chosen & d.Pdgfra.gt(0),
        "outside": original & ~chosen,
        "all": pd.Series(True, index=d.index),
    }, found


def aggregate(d):
    by, found = classify(d)
    rows = []
    for name, keep in by.items():
        for (mouse, condition), v in d[keep].groupby(["mouse", "condition"], observed=True):
            total = v.total.sum()
            terms = {t: v[t].sum() for t in TARGETS}
            cpm = {t + "_cpm": 1e6 * v[t].sum() / total for t in TARGETS}
            pct = {t + "_pct": 100 * v[t].gt(0).mean() for t in TARGETS}
            panels = {}
            for k in ["chemokine", "matrix", "interstitial"]:
                col = list(set(SETS[k]) & set(v.columns) - set(SETS["fib"]))
                panels[k] = v[col].sum().sum() * 1e6 / total
            rows.append(
                dict(
                    rule=name,
                    mouse=mouse,
                    condition=condition,
                    n=len(v),
                    age=v.age.iloc[0],
                    libraries=v.library.nunique(),
                    total=total,
                    **terms,
                    **cpm,
                    **pct,
                    **panels,
                    ratio=div(terms["Rhoq"], terms["Cdc42"]).item(),
                    author_pct=100 * (v.label == "Fibroblast").mean(),
                )
            )
    return pd.DataFrame(rows), found


def compare(v):
    rows = []
    for rule, t in v.groupby("rule"):
        ref = t[t.condition == "intact"].set_index("mouse")
        alt = t[t.condition == "wound"].set_index("mouse")
        for mouse in [*IDS, "P1"]:
            if mouse not in ref.index or mouse not in alt.index:
                continue
            a, b = ref.loc[mouse], alt.loc[mouse]
            valid = min(a.n, b.n) >= 20 and min(a.Rhoq, a.Cdc42, b.Rhoq, b.Cdc42) > 0
            rows.append(
                dict(
                    rule=rule,
                    mouse=mouse,
                    age=a.age,
                    n_i=a.n,
                    n_w=b.n,
                    eligible=valid,
                    ratio_i=a.ratio,
                    ratio_w=b.ratio,
                    delta=np.log2(b.ratio / a.ratio) if valid else np.nan,
                    **{k: np.log2((b[k + "_cpm"] + 1) / (a[k + "_cpm"] + 1)) for k in TARGETS},
                )
            )
    return pd.DataFrame(rows)


def program_context(d):
    selected = classify(d)[0]["main"]
    rows = []
    for (mouse, condition), t in d[selected].groupby(["mouse", "condition"], observed=True):
        for panel in ["chemokine", "interstitial", "matrix"]:
            features = sorted((set(SETS[panel]) - set(SETS["fib"])) & set(t))
            n = t[features].sum(1).to_numpy()
            other = t.total.to_numpy() - n - t[TARGETS].sum(1).to_numpy()
            require((other > 0).all(), "Depth outside targets")
            depth = np.floor(5 * np.log2(other))
            idx = np.unique(depth, return_inverse=True)[1].ravel()
            for gene in TARGETS:
                y = t[gene].gt(0).to_numpy().astype(int)
                p = np.bincount(idx, weights=y) / np.bincount(idx)
                w = abs(y - p[idx])
                if w @ y < 3 or min(y.sum(), len(y) - y.sum()) < 5:
                    continue
                delta = (w * (2 * y - 1)) @ np.log1p(1e4 * n / other) / (w @ y)
                rows.append(
                    {
                        "mouse": mouse,
                        "condition": condition,
                        "panel": panel,
                        "gene": gene,
                        "n": len(t),
                        "mass": w @ y,
                        "delta": delta,
                    }
                )
    return pd.DataFrame(rows)


def evaluate(paired):
    results = []
    for rule, t in paired.groupby("rule"):
        for pilot in [False, True] if rule == "main" else [False]:
            ids = IDS + ["P1"] if pilot else IDS
            v = t[t.eligible & t.mouse.isin(ids)]
            if len(v) < 2:
                continue
            info = signs(v.delta)
            if rule != "main" or pilot:
                # These subsets were not designated for inference.
                info.pop("p")
            results.append(dict(rule=rule if not pilot else "with_pilot", **info))
    t = pd.DataFrame(results)
    require((t.rule == "main").sum() == 1, "No eligible check")
    r = t[t.rule == "main"].iloc[0]
    return t, bool(r.n == 6 and r.effect > 0 and r.p < 0.05 and r.omit_min > 0)


def main():
    require(sha(PLAN) == PIN, "Predefined check changed")
    deps = [before("paired_source", True), before("sorted_test")]
    d = pd.read_parquet(WORK / "paired_cells.parquet")
    require(
        set(d.mouse) == {*IDS, "P1"}
        and set(d.condition) == {"intact", "wound"}
        and d.library.nunique() == 23,
        "Unresolved sample IDs",
    )
    require(d.groupby("mouse", observed=True).age.nunique().max() == 1, "Age")
    for mouse in IDS:
        t = d[d.mouse == mouse]
        require(
            t.library.str.contains(mouse).all()
            and ((t.library.str.slice(1, 2) == "W") == t.condition.eq("wound")).all(),
            "Paired sources",
        )
    agg, markers = aggregate(d)
    pairs = compare(agg)
    tests, passed = evaluate(pairs)
    context = program_context(d)
    p = loadtab("sorted_tests").set_index("study").loc["equal", "p"]
    q = tests.set_index("rule").loc["main", "p"]
    joint = np.array([p, q])
    order = np.argsort(joint)
    holm = np.minimum(1, np.maximum.accumulate(joint[order] * [2, 1]))[np.argsort(order)]
    multiplicity = pd.DataFrame({"test": ["sorted", "paired"], "p": joint, "holm": holm})
    print(pairs[pairs.rule == "main"].round(4).to_string(index=False))
    print(tests.round(5).to_string(index=False))
    print(multiplicity, passed)
    out = [
        tab("paired_summary", agg),
        tab("paired_changes", pairs),
        tab("paired_tests", tests),
        tab("paired_context", context),
        tab("independent_tests", multiplicity),
    ]
    finish(
        "paired_test",
        out,
        [Path(__file__), PLAN, HERE / "compartment_plan.json", *deps],
        markers=markers,
        success=passed,
        units=6,
        interpretation="One per-mouse paired difference. P1 conflicts in metadata and is excluded. Separate check against physically sorted profiles.",
    )


if __name__ == "__main__":
    main()
