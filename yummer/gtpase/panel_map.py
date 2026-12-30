"""Map all 5,006 genes and compare tumor-like gradients under identical support."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import require

from ..response.base import BASE as RESPONSE
from ..response.base import MODULES, matrix
from .base import HERE, WORK, before, div, finish, get_spatial, loadtab, tab, which
from .nearness import alternatives, design, match
from .spatial import FOCUS, STATES, blocks


def read(side):
    name = ["yummer_tumor", "yummer_resistance"]["SR".index(side)]
    c, g, z = get_spatial(side)
    x, _obs, genes = matrix(name)
    require(
        np.array_equal(x[:, genes.get_indexer(g)].toarray(), z["Q20"])
        and np.array_equal(x.sum(axis=1).A1, c.depth),
        "Reordered native cells",
    )
    return c, g, z, x, genes


def aggregate(idx, x, weight=None):
    ids, k = np.unique(idx, return_inverse=True)
    m = sparse.csr_matrix(
        (np.ones(len(k), np.int64) if weight is None else weight, (k, np.arange(len(k)))),
        shape=(len(ids), len(k)),
    )
    return ids, (m @ x).toarray()


def grid(side, c, x, genes):
    meta = loadtab("spatial_tiles")
    cells = c.region & c.group.eq("tumor")
    ids, n = aggregate(blocks(c, 100)[cells], x[cells.to_numpy()])
    ref = meta[(meta.side == side) & (meta.group == "tumor")].reset_index(drop=True)
    require(
        np.array_equal(ids, ref.y * 1000 + ref.x)
        and np.array_equal(ref.total, n.sum(1))
        and np.array_equal(n.sum(0), loadtab(f"native_{side}").set_index("gene").loc[genes, "tumor"]),
        "Map units or order",
    )
    for k in ref.columns[6:]:
        ix = genes.get_indexer(MODULES[k] if k in STATES else [k])
        require(np.array_equal(ref[k], n[:, ix].sum(1)), f"Disagreeing {k} map")
    require(n.max() < 2**16, "Counts")
    p = WORK / f"map_{side}.npz"
    np.savez_compressed(p, genes=genes.to_numpy(dtype="U"), counts=n.astype("<u2"), ids=ids)
    return p


def area(side):
    deps = [before("native_" + side, True), before("spatial"), before("nearness")]
    c, g, z, x, genes = read(side)
    p = grid(side, c, x, genes)
    keep, field, _bg = design(c, g, z)
    ref = loadtab("near_sections")
    table = []
    for rule, _, near, far, terms, width, shift in alternatives(c, keep):
        if rule not in ["main", "field", "unweighted", "ec", "guard", "multi", "guarded_annulus"]:
            continue
        use, w, n = match(near, far, field, terms)
        q = pd.DataFrame({"gene": genes, "rule": rule, "side": side, "strata": n})
        results = []
        for arm, sel in [("near", near[use]), ("far", far[use])]:
            chosen = use[sel]
            key, sums = aggregate(blocks(c, width, shift)[chosen], x[chosen], w[sel])
            nt = sums.sum()
            means = sums.sum(0)
            v = div(means, nt, 1e4)
            q[arm] = v
            q[arm + "_weighted"] = means
            q[arm + "_raw"] = x[chosen].sum(0).A1
            q[arm + "_total"] = nt
            if rule == "main":
                results.append((key, div(means - sums, nt - sums.sum(1, keepdims=True), 1e4)))
            a = ref[(ref.side == side) & (ref.rule == rule) & ref.gene.isin(FOCUS)]
            require(np.allclose(a[arm], v[genes.get_indexer(a.gene)]), "Did not reproduce matched rates")
        q["fold"] = div(q.near, q.far)
        q["delta"] = q.near - q.far
        if rule == "main":
            (k1, v1), (k2, v2) = results
            require(np.array_equal(k1, k2), "Missing paired block")
            q["omit_min"] = (v1 - v2).min(0)
            q["omit_max"] = (v1 - v2).max(0)
        table.append(q)
    dest = tab("panel_" + side, pd.concat(table, ignore_index=True))
    finish(
        "panel_" + side,
        [dest],
        [Path(__file__), HERE / "systems_plan.json", HERE / "spatial.py", HERE / "nearness.py", *deps],
        [p],
        genes=len(genes),
        rows=sum(len(a) for a in table),
    )


def joint():
    deps = [before("panel_" + k, True) for k in "SR"]
    screen = RESPONSE / "screen.tsv"
    a = pd.read_csv(screen, sep="\t").query('group=="tumor"').set_index("gene")
    s, r = [loadtab(f"panel_{k}").set_index(["rule", "gene"]) for k in "SR"]
    require(s.index.equals(r.index), "Mismatched near/far")
    d = s.add_prefix("s_").join(r.add_prefix("r_")).reset_index()
    d["difference"] = d.r_delta - d.s_delta
    d["ratio"] = div(d.r_fold, d.s_fold)
    d["screen"] = d.gene.isin(a.index[a.screen])
    d["min_counts"] = d[[k + "_weighted" for k in ["s_near", "s_far", "r_near", "r_far"]]].min(axis=1)
    d["eligible"] = d.screen & d.min_counts.ge(50)
    d["rank"] = d.ratio.where(d.eligible).groupby(d.rule).rank(method="min")
    d["omitted_high"] = np.maximum(d.r_omit_max - d.s_delta, d.r_delta - d.s_omit_min)
    d["omitted_low"] = np.minimum(d.r_omit_min - d.s_delta, d.r_delta - d.s_omit_max)
    rows = []
    for k, part in d.groupby("rule"):
        core = part[part.eligible]
        target = core[core.gene == "Rhoj"].iloc[0]
        # Compare to genes of similar local abundance in both groups.
        ref = a.loc["Rhoj"]
        pool = a[
            (a.s_rate.between(ref.s_rate / 2, ref.s_rate * 2))
            & (a.r_rate.between(ref.r_rate / 2, ref.r_rate * 2))
        ].index
        matched = core[core.gene.isin(pool) & core.gene.ne("Rhoj")]
        rows.append(
            {
                "rule": k,
                "genes": len(core),
                "lower": (core.ratio < target.ratio).sum(),
                "ratio": target.ratio,
                "stronger_decline": (core.difference < target.difference).sum(),
                "matched": len(matched),
                "matched_lower": (matched.ratio < target.ratio).sum(),
                "median": core.ratio.median(),
            }
        )
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(
        d.query('rule=="main" and eligible').nsmallest(8, "rank")[["gene", "s_fold", "r_fold", "ratio"]]
    )
    finish(
        "gradient_screen",
        [tab("gradient_screen", d), tab("gradient_ranks", rows)],
        [Path(__file__), HERE / "systems_plan.json", *deps, screen],
        genes=len(a),
        threshold=50,
    )


if __name__ == "__main__":
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        area(which()[1])
    else:
        joint()
