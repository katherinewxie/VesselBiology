"""Follow-up tests for overlapping lineage markers and confounding by other GTPases."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from .base import HERE, TARGETS, before, finish, loadtab, tab
from .context_cells import SETS, folder
from .wound_source import MOUSE, POOLED


def scores(t, panel):
    all_genes = SETS[panel]
    genes = [s for s in all_genes if s not in SETS["fib"]]
    y = t[["marker_" + v for v in genes]].to_numpy()
    total = y.sum(1)
    values = np.column_stack([total, *[total - y[:, j] for j in range(len(genes))], y])
    return ["joint", *["omit_" + v for v in genes], *genes], np.log1p(
        values * 1e4 / t.other.to_numpy()[:, None]
    )


def effect(score, hit, cov):
    ix = np.unique(np.column_stack(cov), axis=0, return_inverse=True)[1].ravel()
    n = np.bincount(ix)
    p = np.bincount(ix, weights=hit) / n
    w = np.where(hit, 1 - p[ix], p[ix])
    mass = w[hit].sum()
    if mass < 3 or min(hit.sum(), (~hit).sum()) < 5:
        return None
    return (w * (2 * hit - 1)) @ score / mass, (w > 0).sum(), mass


def check(a):
    rows = []
    for lib, z in a.groupby("library", observed=True):
        study = z.study.iloc[0]
        for selection, sel in [
            ("marker", z.fib_call),
            ("concordant", z.fib_call & z.label.eq("Fibroblast")),
            ("assigned", z.label.eq("Fibroblast")),
        ]:
            t = z[sel & z.other.ge(100)]
            if len(t) < 20:
                continue
            depth = np.floor(np.log2(t.other.to_numpy()) * 5)
            complexity = t.complexity.to_numpy() // 200
            for panel in ["interstitial", "chemokine"]:
                names, score = scores(t, panel)
                for k in TARGETS:
                    hit = t[k].gt(0).to_numpy()
                    alt = [s for s in TARGETS if s != k]
                    other = (t[alt].to_numpy() > 0) @ np.array([1, 2])
                    terms = {
                        "depth": [depth],
                        "other_GTPases": [depth, other],
                        "complexity": [depth, complexity],
                        "both": [depth, complexity, other],
                    }
                    if study not in [MOUSE, POOLED]:
                        terms["subtype"] = [depth, pd.factorize(t.subtype)[0]]
                    for design, cov in terms.items():
                        result = effect(score, hit, cov)
                        if result is None:
                            continue
                        delta, n, mass = result
                        for j, item in enumerate(names):
                            if j != 0 and (design != "depth" or selection != "marker"):
                                continue
                            rows.append(
                                {
                                    "study": study,
                                    "source": study if study in [MOUSE, POOLED] else "atlas",
                                    "library": lib,
                                    "selection": selection,
                                    "day": t.day.iloc[0],
                                    "panel": panel,
                                    "gene": k,
                                    "terms": design,
                                    "score": item,
                                    "delta": delta[j],
                                    "used": n,
                                    "mass": mass,
                                }
                            )
    return rows


def main():
    deps = [before("context")]
    rows = []
    for i in range(21):
        deps.append(before(f"context_{i}", True))
        rows.extend(check(pd.read_parquet(folder(i))))
    data = pd.DataFrame(rows)
    summary = data.groupby(
        ["source", "selection", "panel", "gene", "terms", "score"], as_index=False
    ).agg(
        n=("delta", "size"),
        positive=("delta", lambda s: (s > 0).sum()),
        median=("delta", "median"),
        lo=("delta", "min"),
        hi=("delta", "max"),
    )
    # Chemokine panel has no fibroblast lineage gate overlap, so agreement is exact.
    x = loadtab("context_programs").query(
        "panel=='chemokine' and rule=='independent' and terms=='depth'"
    )
    y = data.query("selection=='marker' and panel=='chemokine' and terms=='depth' and score=='joint'")
    match = x.merge(y, on=["gene", "library"])
    require(
        len(match) == len(x) == len(y) and np.allclose(match.delta_x, match.delta_y), "Program replay"
    )
    print(
        summary.query(
            'selection=="marker" and score=="joint" and source!="GSE297449" and ((gene=="Rhoj" and panel=="interstitial") or (gene=="Rhoq" and panel=="chemokine"))'
        )
        .round(3)
        .to_string(index=False)
    )
    finish(
        "marker_check",
        [tab("marker_sensitivity", data), tab("marker_robustness", summary)],
        [Path(__file__), HERE / "context_cells.py", HERE / "balance_plan.json", *deps],
        removed=sorted(set(SETS["interstitial"]) & set(SETS["fib"])),
    )


if __name__ == "__main__":
    main()
