"""Learn signed wound contrasts from two early studies. Never train on the melanoma pair."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from ..response.base import BASE as RESPONSE
from ..response.base import GATES, MODULES
from .atlas_model import AMBIG, HIDDEN
from .base import HERE, PANEL, WORK, before, bh, finish, loadtab, tab
from .papilla import ORDER, panels
from .replicate import CORE
from .skin import loo, randomization


def exclusions():
    return set(AMBIG).union(
        PANEL,
        *panels().values(),
        loadtab("transfer_features").gene,
        *(x["genes"].split() for x in GATES.values()),
        *(MODULES[k] for k in ("division", "synthesis", "IFN", "processing", "chemo_T")),
    )


def skin_counts():
    meta = loadtab("skin_units")
    with np.load(WORK / "skin_units.npz") as z:
        shared = z["shared"]
        g = pd.Index(z["genes"][shared])
        x = z["counts"][:, shared]
        com = z["counts"][:, z["common"]].sum(axis=1)
    require(np.array_equal(com, meta.common) and len(g) == 3621, "Unit mismatch")
    return meta, g, x


def train(meta, g, x):
    exclude = exclusions()
    available = ~g.isin(exclude) & ~g.str.startswith(HIDDEN)
    data = []
    for label in CORE:
        keys = np.concatenate(
            [meta.index[(meta.lineage == label) & (meta["sample"] == k)] for k in ORDER]
        )
        require(len(keys) == 11 and meta.cells[keys].min() >= 20, "Undersupported label")
        a = x[keys]
        com = meta.common.to_numpy()[keys]
        y = np.log2(1 + a * 1e6 / com[:, None])
        ss = randomization(y)
        v, w = loo(y[:5], 2), loo(y[5:], 3)
        keep = available & (a[:5].sum(0) >= 20) & (a[5:].sum(0) >= 20)
        pos = (ss["d4"] > 0) & (ss["d7"] > 0) & (v.min(axis=0) > 0) & (w.min(axis=0) > 0)
        neg = (ss["d4"] < 0) & (ss["d7"] < 0) & (v.max(axis=0) < 0) & (w.max(axis=0) < 0)
        d = pd.DataFrame(
            dict(
                lineage=label,
                gene=g,
                eligible=keep,
                direction=np.select([pos, neg], [1, -1], 0),
                h20=a[:5].sum(axis=0),
                p20=a[5:].sum(axis=0),
                magnitude=np.minimum(np.abs(ss["d4"]), np.abs(ss["d7"])),
                **ss,
            )
        )
        sel = d.eligible & d.direction.ne(0)
        d["position"] = d.magnitude.where(sel).groupby(d.direction).rank(method="first", ascending=False)
        data.append(d)
    all_genes = pd.concat(data, ignore_index=True)
    all_genes["selected"] = all_genes.position.le(20)
    all_genes.loc[all_genes.eligible, "q_training"] = bh(all_genes.p[all_genes.eligible])
    require(not set(all_genes.gene[all_genes.selected]) & exclude, "Leak into repair score")
    return all_genes


def arms(selected):
    return [selected.gene[selected.direction == s].tolist() for s in [1, -1]]


def lists(full):
    x = full[full.selected]
    n = x.groupby("gene").size()
    for k, part in full.groupby("lineage"):
        for size in [10, 20, 40]:
            for unique in [False, True] if size == 20 else [False]:
                p = part[part.position <= size]
                if unique:
                    p = p[p.gene.isin(n[n == 1].index)]
                a, b = arms(p)
                yield k, ("unique" if unique else str(size)), a, b


def differences(a, b):
    return {
        "up": np.median(a),
        "down": np.median(b),
        "delta": np.median(a) - np.median(b),
        "mean": a.mean() - b.mean(),
        "like": ((a > 0).sum() + (b < 0).sum()) / (len(a) + len(b)),
    }


def apply_spatial(full, path):
    t = pd.read_csv(path, sep="\t")
    records = []
    by_gene = []
    for label, k, up, down in lists(full):
        if min(len(up), len(down)) < 5:
            continue
        for group in ["tumor", "myeloid", "stromal", "endothelial", "all"]:
            m = t[t.group == group].set_index("gene").loc[up + down]
            ok = m.s_count + m.r_count >= 20
            for scale in [0.05, 0.01, 0.1]:
                contrast = np.log2((m.r_rate + scale) / (m.s_rate + scale))
                for selected in [False, True] if scale == 0.05 else [False]:
                    use = contrast[ok] if selected else contrast
                    a = use[use.index.isin(up)].to_numpy()
                    b = use[use.index.isin(down)].to_numpy()
                    if min(len(a), len(b)) < 5:
                        continue
                    n_low = (~ok).sum()
                    records.append(
                        dict(
                            lineage=label,
                            panel=k,
                            group=group,
                            n_up=len(a),
                            n_down=len(b),
                            low_support=n_low,
                            min_count=20 if selected else 0,
                            offset=scale,
                            **differences(a, b),
                        )
                    )
                if scale == 0.05 and k == "20":
                    by_gene.append(
                        m[["s_count", "r_count", "s_rate", "r_rate"]]
                        .assign(
                            group=group, lineage=label, log2=contrast, up=m.index.isin(up), sufficient=ok
                        )
                        .reset_index()
                    )
    return pd.DataFrame(records), pd.concat(by_gene, ignore_index=True)


def libraries(meta, g, x, full):
    # Compute all atlas scores in the original lineage, never across unequal cell mixtures.
    rows = []
    for label, tag, u, d in lists(full):
        if min(len(u), len(d)) < 5:
            continue
        for ix in meta.index[meta.lineage.eq(label)]:
            unit = meta.loc[ix]
            y = np.log2(1 + x[ix] * 1e6 / unit.common)
            a, b = y[g.get_indexer(u)], y[g.get_indexer(d)]
            rows.append(
                {
                    "lineage": label,
                    "panel": tag,
                    "sample": unit["sample"],
                    "library": unit.library,
                    "cells": unit.cells,
                    "up": a.mean(),
                    "down": b.mean(),
                    "score": a.mean() - b.mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    deps = [before(k) for k in ["skin", "atlas_model", "references", "spatial"]]
    path = RESPONSE / "screen.tsv"
    meta, g, x = skin_counts()
    full = train(meta, g, x)
    stats, genes = apply_spatial(full, path)
    units = libraries(meta, g, x, full)
    print(full[full.selected].groupby(["lineage", "direction"]).gene.agg(" ".join).to_string())
    print(stats.query('panel=="20" & min_count==0 & offset==0.05').round(3).to_string(index=False))
    files = [
        tab("repair_training", full),
        tab("repair_units", units),
        tab("repair_spatial", stats),
        tab("repair_genes", genes),
    ]
    finish(
        "repair",
        files,
        [
            Path(__file__),
            HERE / "repair_plan.json",
            HERE / "skin.py",
            HERE / "atlas_model.py",
            HERE / "replicate.py",
            HERE / "papilla.py",
            *deps,
            path,
        ],
        selected=int(full.selected.sum()),
        eligible=int(full.eligible.sum()),
    )


if __name__ == "__main__":
    main()
