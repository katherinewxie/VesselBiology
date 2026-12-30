"""Follow up independent wound genes and concordant melanoma leads at the native assignments."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from ..response.base import GATES, MODULES
from .base import HERE, before, div, finish, get_spatial, loadtab, tab
from .spatial import blocks, group_reduce, interval

REPAIR = ["Acp5", "Egln3", "Fam20c"]
UP = ["Has2", "Msln", "Igf2bp1"]
EXTRA = [
    "Timp1",
    "Fcgr4",
    "Gpnmb",
    "Ctsk",
    "Mrc1",
    "Ccr2",
    "Vcan",
    "Vegfa",
    "Arg1",
    "Slc2a1",
    "Ldha",
    "Ccl2",
    "Ccl7",
    "Uchl1",
    "Synpo2",
    "Gcnt4",
    "Foxc2",
    "Cdc42",
    "Cdc42ep4",
    "Rhoj",
    "Efnb2",
    "Notch4",
    "Pak1",
    "Mki67",
]
PANELS = {
    "three_wound": REPAIR,
    "three_line": UP,
    "glycolysis_hypoxia": MODULES["glycolysis_hypoxia"],
    "IFN": MODULES["IFN"],
    "division": MODULES["division"],
}
READ = pd.Index([*REPAIR, *UP, *EXTRA, *PANELS])


def matrix(g, x):
    def columns(v):
        idx = g.get_indexer(v)
        require((idx >= 0).all(), f"Missing marker {v}")
        return x[:, idx]

    y = columns([*REPAIR, *UP, *EXTRA])
    modules = [columns(f) for f in PANELS.values()]
    return (
        np.column_stack([y, *[a.sum(1) for a in modules]]),
        np.column_stack([y > 0, *[(a > 0).sum(1) >= 2 for a in modules]]),
    )


def evidence(c, g, x):
    def selected(v):
        j = g.get_indexer(v.split())
        require((j >= 0).all(), f"Missing checks for {v}")
        return x[:, j]

    def genes(v):
        return (selected(v) > 0).sum(1)

    def state(k):
        m = selected(" ".join(MODULES[k]))
        return (m.sum(1) >= 3) & ((m > 0).sum(1) >= 2)

    removed = {*REPAIR, *UP, *EXTRA}.union(
        *PANELS.values(),
        *(a["genes"].split() for a in GATES.values()),
        ["Mertk", "Adgre1", "Csf1r", "Cd68", "Fcgr1", "Itgam", "Ccr2", "Vcan", "Trem2", "Cx3cr1"],
    )
    bg = c.depth.to_numpy() - selected(" ".join(sorted(removed))).sum(1)
    area = np.searchsorted([50, 80, 120, 180], c.area_um2)
    mature = genes("Mertk Adgre1 Csf1r Trem2") >= 3
    monocytic = genes("Ccr2 Vcan") > 0
    states = {
        "depth": bg // 150,
        "area": area,
        "wall": np.searchsorted([25, 50, 100], c.wall_um),
        "mature": mature,
        "ccr": monocytic,
        "activation": state("IFN") * 1 + 2 * state("division"),
        "metabolic": state("glycolysis_hypoxia"),
        "edge": np.searchsorted([100, 250], c.edge),
    }
    masks = {}
    for k in ["tumor", "myeloid", "endothelial", "stromal", "mixed", "other"]:
        masks[k] = (c.region & c.group.eq(k)).to_numpy()
    for k in ["tumor", "myeloid"]:
        for rule in ["guard", "tight", "panel_b"]:
            masks[k + "_" + rule] = (c.region & c[rule].eq(k)).to_numpy()
        for j, t in enumerate(["near", "middle", "outer", "far"]):
            masks[k + "_" + t] = masks[k] & (states["wall"] == j)
    masks["all"] = c.region.to_numpy()
    masks["pigment"] = masks["tumor"] & (genes("Mitf Sox10 Dct Tyr Tyrp1") > 0)
    masks["core_tumor"] = masks["tumor"] & c.inner.to_numpy()
    masks["tumor_no_ec"] = (
        masks["tumor"]
        & (genes(GATES["endothelial"]["genes"]) == 0)
        & ~c.ambiguous.to_numpy()
        & ~c.source.to_numpy()
    )
    masks["tumor_clean"] = (
        masks["tumor_no_ec"]
        & (genes(GATES["stromal"]["genes"]) == 0)
        & (genes(GATES["myeloid"]["genes"]) == 0)
    )
    for k, m in [
        ("mature", mature),
        ("ccr", monocytic),
        ("metabolic", states["metabolic"]),
        ("repair", (genes(" ".join(REPAIR)) >= 2)),
    ]:
        masks["myeloid_" + k] = masks["myeloid"] & m
        masks["myeloid_not_" + k] = masks["myeloid"] & ~m
    for name in ["tumor", "myeloid"]:
        masks[name + "_any"] = c.region.to_numpy() & c["has_" + name].to_numpy()
    return masks, states, bg


def section(side):
    c, g, z = get_spatial(side)
    masks, states, bg = evidence(c, g, z["Q20"])
    rows = []
    fields = {}
    bygroup = {}
    for mode in ["Q20", "nuclear", "interior"]:
        y, h = matrix(g, z[mode])
        lib = c[mode].to_numpy()
        for name, sel in masks.items():
            main = name in ["myeloid", "tumor", "stromal", "endothelial", "all"]
            if (
                mode != "Q20"
                and not main
                and name
                not in ["pigment", "tumor_clean", "tumor_no_ec", "myeloid_guard", "myeloid_mature"]
            ):
                continue
            n = sel.sum()
            total = lib[sel].sum()
            counts = y[sel].sum(axis=0)
            hit = h[sel].sum(0)
            rate = div(counts, total, 1e4)
            for j, k in enumerate(READ):
                rows.append(
                    {
                        "side": side,
                        "mode": mode,
                        "group": name,
                        "gene": k,
                        "cells": n,
                        "total": total,
                        "count": counts[j],
                        "positive": hit[j],
                        "pct": div(hit[j], n, 100).item(),
                        "rate": rate[j],
                    }
                )
            if main or (
                mode == "Q20"
                and name in ["myeloid_guard", "tumor_guard", "myeloid_mature", "tumor_clean", "pigment"]
            ):
                fields[(name, mode, 800, 0)] = group_reduce(
                    blocks(c)[sel], np.column_stack([lib[sel], y[sel]])
                )
            if mode == "Q20" and name in ["myeloid", "tumor"]:
                frame = pd.DataFrame({key: k[sel].astype("i8") for key, k in states.items()})
                frame["bg"] = bg[sel]
                frame["total"] = lib[sel]
                frame["size"] = c.area_um2.to_numpy()[sel]
                bygroup[name] = (frame, y[sel], h[sel])
    return rows, fields, bygroup


def standardize(left, right, group):
    a = pd.concat([left[0], right[0]], ignore_index=True)
    y = np.vstack([left[1], right[1]])
    h = np.vstack([left[2], right[2]])
    arm = np.repeat([0, 1], [len(left[0]), len(right[0])])
    records = []
    for design in [
        "depth area",
        "depth area wall edge",
        "depth area wall edge activation",
        "depth area wall mature ccr",
        "depth area wall mature ccr activation",
        "depth area wall mature ccr activation metabolic",
    ]:
        if "mature" in design and group != "myeloid":
            continue
        ix = np.unique(a[design.split()].to_numpy(), axis=0, return_inverse=True)[1].ravel()
        n = np.array([np.bincount(ix[arm == j], minlength=ix.max() + 1) for j in [0, 1]])
        mass = n[0] * n[1] / (n[0] + n[1])
        for j, side in enumerate("SR"):
            sel = arm == j
            w = mass[ix[sel]] / n[j, ix[sel]]
            w = w / w.sum()
            require(
                np.allclose(np.bincount(ix[sel], weights=w, minlength=len(mass)), mass / mass.sum()),
                "Unequal mass",
            )
            den = w @ a.total.to_numpy()[sel]
            rate = 1e4 * (w @ y[sel]) / den
            pct = w @ h[sel] * 100
            item = {
                "total": den,
                "bg": w @ a.bg.to_numpy()[sel],
                "area": w @ a["size"].to_numpy()[sel],
                "original": sel.sum(),
                "used": (w > 0).sum(),
                "effective": 1 / (w @ w),
                "strata": (mass > 0).sum(),
            }
            for i, k in enumerate(READ):
                records.append(
                    item
                    | {
                        "side": side,
                        "design": design,
                        "group": group,
                        "gene": k,
                        "rate": rate[i],
                        "pct": pct[i],
                    }
                )
    return records


def main():
    deps = [before("native_" + s, True) for s in "SR"] + [
        before("spatial"),
        before("comparators"),
        before("external_repair"),
    ]
    comp = loadtab("comparators")
    best = comp[comp.repeated.eq(True) & (comp.tumor > 0)].nlargest(3, "min_magnitude")
    require(set(best.gene) == set(UP), "Check lead list")
    changes = loadtab("external_genes").query('lineage=="Myeloid" and q<0.05 and concordant and delta>0')
    require(set(REPAIR).issubset(changes.gene), "Wound evidence")
    x, a, left = section("S")
    y, b, right = section("R")
    data = pd.DataFrame([*x, *y])
    estimates, ledger = interval(a, b, READ)
    d = pd.DataFrame(estimates)
    stats = pd.DataFrame([r for k in left for r in standardize(left[k], right[k], k)])
    orig = loadtab("spatial_groups")
    common = orig.merge(data, on=["side", "mode", "group", "gene"], suffixes=("_old", ""))
    require(len(common) > 200 and np.array_equal(common["count_old"], common["count"]), "Rate replay")
    for k, sel in [
        ("tumor", UP + ["Rhoj", "Foxc2", "Cdc42", "Cdc42ep4", "Notch4", "Efnb2", "Ccl2", "Ccl7"]),
        ("myeloid", REPAIR + ["three_wound", "Fcgr4", "Timp1", "Ccr2", "Gpnmb", "Ctsk", "Vegfa"]),
    ]:
        print(k)
        print(
            d[d.group.eq(k) & d.gene.isin(sel)]
            .pivot(index="gene", columns="mode", values="fold")
            .round(3)
        )
    print(
        stats[stats.gene.eq("three_wound") & stats.group.eq("myeloid")][
            ["design", "side", "used", "effective", "rate", "pct"]
        ]
        .round(2)
        .to_string(index=False)
    )
    files = [
        tab("micro_rates", data),
        tab("micro_intervals", d),
        tab("micro_blocks", ledger),
        tab("micro_matched", stats),
    ]
    finish(
        "micro",
        files,
        [Path(__file__), HERE / "micro_plan.json", HERE / "spatial.py", *deps],
        individual_genes=[k for k in READ if k not in PANELS],
        pairs=PANELS,
    )


if __name__ == "__main__":
    main()
