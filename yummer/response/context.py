"""Explore local Ifng, influence of single genes and the broader cross-section contrast."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import require, tsv

from .base import (
    BASE,
    HERE,
    MODULES,
    SAMPLES,
    SEED,
    WORK,
    columns,
    finish,
    per10k,
    previous,
    ratio,
    rowsums,
)
from .location import flatten, guarded, paired
from .robust import KEYS, prepare

CONTEXT = [
    "division",
    "IFN",
    "IFNg_induced",
    "Ccl2",
    "Ccl7",
    "Cd274",
    "chemo_T",
    "Mki67",
    "processing",
    "Igf2bp1",
    "glycolysis_hypoxia",
    "Axl",
    "Ngf",
]
SETS = {
    "tumor": ["division", "synthesis", "IFN", "processing", "glycolysis_hypoxia", "ERK_feedback"],
    "has_T": ["cytotoxic", "inhibitory"],
    "myeloid": ["IFN", "division"],
    "endothelial": ["chemo_T"],
}


def influence(screen):
    rows = []
    for group, names in SETS.items():
        table = screen[screen.group == group].set_index("gene")
        for marker in names:
            measures = table.loc[MODULES[marker], ["s_rate", "r_rate"]].to_numpy()
            rates = measures.sum(axis=0)
            omit = rates[None, :] - measures
            folds = ratio(omit[:, 1], omit[:, 0])
            require(np.isfinite(folds).all(), "Zero denominator in leave-one-out comparison")
            row = {
                "group": group,
                "marker": marker,
                "genes": len(measures),
                "positive": np.sum(measures[:, 1] > measures[:, 0]),
                "down": np.sum(measures[:, 1] < measures[:, 0]),
                "low": folds.min(),
                "high": folds.max(),
                "low_gene": MODULES[marker][np.argmin(folds)],
                "high_gene": MODULES[marker][np.argmax(folds)],
            }
            rows.append(row)
    return pd.DataFrame(rows)


def local(c, width, by_depth):
    b = (c.x_um.to_numpy() // width).astype(int) + 1000 * (c.y_um.to_numpy() // width).astype(int)
    if by_depth:
        return b * 100 + np.digitize(c.depth.to_numpy(), [200, 450, 750, 1200])
    return b


def source_effect(name, c, signals, masks, expression, tags, ref):
    lib = c.depth.to_numpy()
    main = c.region.to_numpy()
    tumor = main & masks["tumor"]
    xy = c[["x_um", "y_um"]].to_numpy(dtype=float)
    t = main & masks["has_T"]
    tree = cKDTree(xy[tumor])
    lab = signals["Ifng"] > 0
    eligible = t | ((ref == "T") & ~tumor)
    cases = cKDTree(xy[eligible])
    links = cases.sparse_distance_matrix(tree, 100, output_type="coo_matrix")
    rows = []
    for radius in (25, 50, 100):
        nb = links.tocsr()
        nb.data[:] = ((nb.data > 10) & (nb.data <= radius)).astype(float)
        pooled = nb @ expression[tumor]
        denom = nb @ lib[tumor]
        n = np.asarray(nb.sum(1)).ravel()
        good = (n >= 5) & (denom >= 1000)
        rates = per10k(pooled, np.maximum(denom, 1)[:, None])
        values = np.column_stack(
            [rates, n, denom, lib[eligible], 100 * (nb @ tags[tumor]) / np.maximum(n, 1)]
        )
        names = [*CONTEXT, "neighbors", "neighbor_depth", "T_depth", "div_pct"]
        for group, u in {
            "T_core": t,
            "T_only": main & masks["T"],
            "guard": (ref == "T") & ~tumor,
        }.items():
            valid = good & u[eligible]
            pos = lab[eligible][valid]
            for width, depth in [(400, True), (400, False), (200, True), (800, True)]:
                strata = local(c, width, depth)[eligible][valid]
                info = paired(
                    pos,
                    strata,
                    values[valid],
                    local(c, 800, False)[eligible][valid],
                    seed=SEED + 60,
                    perm=999 if width == 400 and depth and radius == 50 else 0,
                )
                rows.extend(
                    flatten(
                        info,
                        names,
                        sample=name,
                        group=group,
                        radius=radius,
                        width=width,
                        depth=depth,
                        all_sites=u.sum(),
                        with_Ifng=np.sum(lab & u),
                    )
                )
    return rows


def residual(name, c, g, x, pools, genes):
    lib = c.depth.to_numpy()
    loc = local(c, 200, False) * 100 + np.digitize(
        lib, [100, 200, 300, 450, 600, 800, 1000, 1250, 1600, 2000, 3000]
    )
    blocks = local(c, 800, False)
    all_rows = []
    matched = []
    for direction, targets in genes.items():
        hit = x[:, columns(g, targets)].toarray()
        for group, u in pools.items():
            for m in (5, 10, 20):
                lead = hit[:, 0] > 0
                rest = hit[:, 1:m].sum(axis=1)
                many = np.count_nonzero(hit[:, 1:m], axis=1) >= 2
                for label, use in [("all", u), ("detected", u & lead), ("undetected", u & ~lead)]:
                    b, q = rowsums(np.column_stack([lib[use], rest[use]]), blocks[use])
                    both = rest[use] > 0
                    all_rows.append(
                        {
                            "sample": name,
                            "direction": direction,
                            "group": group,
                            "subset": label,
                            "lead": targets[0],
                            "k": m,
                            "n": use.sum(),
                            "lib": lib[use].sum(),
                            "other": rest[use].sum(),
                            "rate": 1e4 * rest[use].sum() / lib[use].sum(),
                            "detected": both.sum(),
                            "two": many[use].sum(),
                            "blocks": len(b),
                            "positive": (q[:, 1] > 0).sum(),
                            "genes": " ".join(targets[1:m]),
                        }
                    )
                vals = np.column_stack([per10k(rest[u], lib[u]), 100 * (rest[u] > 0), 100 * many[u]])
                info = paired(
                    lead[u], loc[u], vals, blocks[u], seed=SEED + 70, perm=999 if m == 10 else 0
                )
                matched.extend(
                    flatten(
                        info,
                        ["other_rate", "other_pct", "two_pct"],
                        sample=name,
                        direction=direction,
                        group=group,
                        k=m,
                        lead=targets[0],
                    )
                )
    return all_rows, matched


def run():
    previous(WORK / "leads.json")
    previous(WORK / "stimulation.json")
    screen = pd.read_csv(BASE / "screen.tsv", sep="\t")
    genes = {
        k: screen.query("group=='tumor' and screen").sort_values("rank_" + k).gene.tolist()[:20]
        for k in ["up", "down"]
    }
    require(genes["up"][0] == "Igf2bp1", "Review changed lead")
    stim = (
        pd.read_csv(BASE / "stim_members.tsv", sep="\t")
        .query("cutoff==2 and list=='gamma'")
        .gene.tolist()
    )
    signal_sets = []
    colocated = []
    cytokine = []
    footprint = []
    inputs = []
    for name in SAMPLES:
        c, y, _, sets, _, x, g = prepare(name)
        labels, files = guarded(name, c)
        inputs.extend([WORK / name / "cells.json", *files])
        tumor = c.region.to_numpy() & sets["tumor"]
        markers = {k: y[:, i] for i, k in enumerate(KEYS)}
        markers["Igf2bp1"] = x[:, columns(g, ["Igf2bp1"])].toarray().ravel()
        markers["IFNg_induced"] = np.asarray(x[:, columns(g, stim)].sum(1)).ravel()
        tag = (markers["division"] >= 3) & (x[:, columns(g, MODULES["division"])].getnnz(axis=1) >= 2)
        expr = np.column_stack([markers[k] for k in CONTEXT])
        cytokine.extend(source_effect(name, c, markers, sets, expr, tag, labels))
        pools = {"tumor": tumor, "concordant": tumor & (labels == "tumor")}
        r, m = residual(name, c, g, x, pools, genes)
        signal_sets.extend(r)
        colocated.extend(m)
        for group, u in pools.items():
            for key, idx in [
                ("all", u),
                ("detected", u & (markers["Igf2bp1"] > 0)),
                ("undetected", u & (markers["Igf2bp1"] == 0)),
            ]:
                denom = c.depth.to_numpy()[idx].sum()
                for j, s in enumerate(CONTEXT):
                    num = expr[idx, j].sum()
                    footprint.append(
                        {
                            "sample": name,
                            "group": group,
                            "subset": key,
                            "marker": s,
                            "n": idx.sum(),
                            "molecules": num,
                            "genic": denom,
                            "rate": 1e4 * num / denom,
                            "share": num / expr[u, j].sum() if expr[u, j].sum() else None,
                        }
                    )
    files = []
    for k, df in {
        "components": influence(screen),
        "opposite": pd.DataFrame(signal_sets),
        "coexpression": pd.DataFrame(colocated),
        "cytokine": pd.DataFrame(cytokine),
        "footprint": pd.DataFrame(footprint),
    }.items():
        path = BASE / (k + ".tsv")
        tsv(df, path)
        files.append(path)
        if k == "components":
            print(df.round(3).to_string(index=False))
        if k == "cytokine":
            print(
                df.query(
                    "group=='T_core' and permutations>0 and marker in ['division','IFN','Ccl2','IFNg_induced']"
                )
                .round(2)
                .to_string(index=False)
            )
        if k == "opposite":
            print(df.query("group=='tumor' and k==10 and subset=='all'").round(2).to_string(index=False))
    finish(
        WORK / "context.json",
        files,
        [
            *inputs,
            WORK / "leads.json",
            WORK / "stimulation.json",
            Path(__file__),
            HERE / "context.json",
            HERE / "robust.py",
            HERE / "base.py",
            HERE / "location.py",
            HERE / "expression.py",
        ],
    )


if __name__ == "__main__":
    run()
