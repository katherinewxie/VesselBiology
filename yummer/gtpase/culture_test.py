"""Post hoc, triplicate-level checks across four PV1 arms. No inference from local sections."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from .base import HERE, TARGETS, before, bh, finish, loadtab, tab
from .comparators import read_culture
from .skin import designs, loo


def estimate_contrasts(y):
    """Input has one row per end point and columns P.DMSO, P.D.T, AR.DMSO, AR.D.T."""
    w = designs(3, 3)
    suffix = np.array(list(product([1, -1], repeat=6))) / 6
    results = []
    for tag, pairs in [("line", [[0, 2], [1, 3]]), ("acute", [[0, 1], [2, 3]])]:
        v = y.to_numpy().reshape(len(y), 4, 3)
        a, b = [np.hstack([v[:, i], v[:, j]]).T for i, j in pairs]
        p, q = w @ a, w @ b
        null = ((p[:, None] + q[None, :]) / 2).reshape(400, -1)
        dx = a[3:] - a[:3]
        dy = b[3:] - b[:3]
        paired = suffix @ np.vstack([dx, dy])
        all_loo = np.vstack([(loo(a, 3) + q[0]) / 2, (loo(b, 3) + p[0]) / 2])
        require(
            np.allclose(paired[0], null[0]) and np.allclose(all_loo.mean(0), null[0]), "Factorial means"
        )

        def two_tail(mat):
            return (np.abs(mat) >= np.abs(mat[0]) - 1e-10).mean(0)

        results.append(
            pd.DataFrame(
                {
                    "gene": y.index,
                    "contrast": tag,
                    "first": p[0],
                    "second": q[0],
                    "delta": null[0],
                    "interaction": q[0] - p[0],
                    "p": two_tail(null),
                    "p_suffix": two_tail(paired),
                    "omit_min": all_loo.min(0),
                    "omit_max": all_loo.max(0),
                    "paired_agree": (np.sign(np.vstack([dx, dy])) == np.sign(null[0])).sum(0),
                }
            )
        )
    d = pd.concat(results, ignore_index=True)
    return d


def project(t, panel):
    x = panel.loc[(panel.screen & panel.clean) & panel.index.isin(t.index[t.mean(axis=1) > 0])]
    require(len(x) > 1500 and not x.index.isin(TARGETS).any(), "Projection coverage")
    sensitivity = []
    markers = []
    score = None
    for frac in [0.05, 0.1, 0.2]:
        for chrom in [None, *sorted(x.chrom.unique())] if frac == 0.1 else [None]:
            block = x if chrom is None else x[x.chrom != chrom]
            n = int(np.floor(len(block) * frac))
            ordered = block.sort_values("tumor", kind="stable").index
            lo, hi = ordered[:n], ordered[-n:]
            value = (t.loc[hi].mean(0) - t.loc[lo].mean(0)).rename("local_score")
            if frac == 0.1 and chrom is None:
                score = value
                for direction, members in [("high", hi), ("low", lo)]:
                    markers.extend(
                        [
                            {"gene": k, "arm": direction, "local": x.tumor[k], "chrom": x.chrom[k]}
                            for k in members
                        ]
                    )
            q = estimate_contrasts(value.to_frame().T)
            sensitivity.append(q.assign(per_arm=n, fraction=frac, excluded=chrom or "none"))
    return score, markers, pd.concat(sensitivity, ignore_index=True), len(x)


def main():
    deps = [before("comparators"), before("references")]
    t = read_culture()
    panel = loadtab("comparators").set_index("gene")
    score, markers, robust, n = project(t, panel)
    y = pd.concat([t.loc[TARGETS], score.to_frame().T])
    effects = estimate_contrasts(y)
    effects["q"] = bh(effects.p)
    effects["q_suffix"] = bh(effects.p_suffix)
    ref = loadtab("model_deltas").pivot(index="gene", columns="comparison", values="delta")
    for tag, z in effects[effects.gene != "local_score"].groupby("contrast"):
        columns = ["AR_vehicle", "AR_drug"] if tag == "line" else ["drug_parent", "drug_AR"]
        require(np.allclose(z[["first", "second"]], ref.loc[z.gene, columns]), "Culture replay")
    print(effects.round(4).to_string(index=False))
    print(robust.groupby("contrast").delta.agg(["min", "max"]))
    finish(
        "culture_test",
        [
            tab("culture_tests", effects),
            tab("culture_projection", markers),
            tab("culture_robust", robust),
            tab("culture_score", y.rename_axis("gene").reset_index()),
        ],
        [Path(__file__), HERE / "comparators.py", HERE / "skin.py", HERE / "systems_plan.json", *deps],
        n_genes=n,
        per_arm=len(markers) // 2,
        comparisons=8,
        permutations=400,
        suffix_permutations=64,
    )


if __name__ == "__main__":
    main()
