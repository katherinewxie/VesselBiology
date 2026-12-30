"""Compartment-specific rates, block sensitivity, matched estimates and unbiased maps."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import require

from ..core import OUT, ROOT
from ..response.base import GROUPS, MODULES
from .base import DRAW, SEED, before, div, finish, get_spatial, tab

FOCUS = [
    "Rhoj",
    "Cdc42",
    "Cdc42ep4",
    "Cdc42bpb",
    "Foxc2",
    "Notch4",
    "Efnb2",
    "Ephb4",
    "Pak1",
    "Pak2",
    "Pak3",
    "Rhoa",
    "Rac1",
    "Rhoc",
    "Igf2bp1",
    "Axl",
    "Met",
    "Bad",
    "Mki67",
    "Cxcl10",
    "Ccl2",
    "Has2",
]
STATES = ["division", "IFN", "glycolysis_hypoxia", "synthesis", "pigment", "ERK_feedback"]
MAPS = [
    "Rhoj",
    "Cdc42",
    "Cdc42ep4",
    "Foxc2",
    "Efnb2",
    "Notch4",
    "Igf2bp1",
    "Pak1",
    "Mki67",
    "IFN",
    "division",
    "Ccl2",
    "Axl",
]
BANDS = ["0-25", "25-50", "50-100", "100+"]


def blocks(c, width=800, shift=0):
    return ((c.y_um.to_numpy() + shift) // width).astype(int) * 1000 + (
        (c.x_um.to_numpy() + shift) // width
    ).astype(int)


def group_reduce(keys, values):
    levels, idx = np.unique(keys, return_inverse=True)
    m = sparse.csr_matrix(
        (np.ones(len(idx), np.int64), (idx.ravel(), np.arange(len(idx)))), shape=(len(levels), len(idx))
    )
    return levels, m @ values


def programs(z, g, mode="Q20", markers=FOCUS):
    def values(names):
        j = g.get_indexer(names)
        require(j.min() >= 0, "Missing gene")
        return z[mode][:, j]

    counts = values(markers)
    hit = counts > 0
    a = []
    b = []
    for name in STATES:
        xx = values(MODULES[name])
        a.append(xx.sum(1))
        b.append((a[-1] >= 3) & ((xx > 0).sum(1) >= 2))
    keys = pd.Index([*markers, *STATES])
    return keys, np.column_stack([counts, *a]), np.column_stack([hit, *b])


def subsets(c):
    inreg = c.region.to_numpy()
    tumor = c.group.eq("tumor").to_numpy()
    main = c.main.to_numpy()
    ec = c.source.to_numpy()
    wall = c.wall_um.to_numpy()
    groups = c.group.to_numpy()
    yield "entire", "Q20", np.ones(len(c), bool)
    yield "supported", "Q20", main
    yield "outside", "Q20", main & ~inreg
    yield "all", "Q20", inreg
    for name in GROUPS:
        yield name, "Q20", inreg & (groups == name)
    yield "blood", "Q20", inreg & ec
    yield "has_T", "Q20", inreg & c.has_T.to_numpy()
    yield "has_myeloid", "Q20", inreg & c.has_myeloid.to_numpy()
    for name in ["endothelial", "stromal", "myeloid", "tumor", "other", "mixed"]:
        yield "outside_" + name, "Q20", main & ~inreg & (groups == name)
    for name in ["tight", "loose", "guard", "panel_b"]:
        yield name, "Q20", inreg & c[name].eq("tumor").to_numpy()
    yield "region35", "Q20", c.alternate.to_numpy() & c.panel_b.eq("tumor").to_numpy()
    yield "both", "Q20", c.both.to_numpy() & tumor
    yield "core100", "Q20", c.inner.to_numpy() & tumor
    yield "no_strip", "Q20", c.no_strip.to_numpy() & tumor
    yield (
        "no_vascular",
        "Q20",
        inreg & tumor & ~ec & ~c.ambiguous.to_numpy() & ~c.has_endothelial.to_numpy(),
    )
    yield "far", "Q20", inreg & tumor & (wall > 50)
    for index, label in enumerate(BANDS):
        yield "band_" + label, "Q20", inreg & tumor & (np.searchsorted([25, 50, 100], wall) == index)
    for mode in ["Q30", "nuclear", "interior", "nuclear_interior"]:
        for group in ["tumor", "endothelial", "stromal", "myeloid", "blood"]:
            yield group, mode, inreg & (ec if group == "blood" else (groups == group))
    for k in ["endothelial", "stromal", "myeloid"]:
        yield k + "_tight", "Q20", inreg & c.tight.eq(k).to_numpy()


def ledger(side, c, g, z):
    keys, vals, hit = programs(z, g)
    tumor = (c.region & c.group.eq("tumor")).to_numpy()
    state = hit[:, keys.get_indexer(["division", "IFN", "glycolysis_hypoxia"])]
    depth = c.depth.to_numpy()
    # Four extra labels hold the same cell rule fixed within strata of division and IFN.
    extra = [
        (name, "Q20", tumor & (state[:, 0] == d) & (state[:, 1] == i))
        for name, d, i in [
            ("neither", 0, 0),
            ("division_only", 1, 0),
            ("IFN_only", 0, 1),
            ("joint", 1, 1),
        ]
    ]
    panels = {"Q20": (keys, vals, hit)}
    p = blocks(c)
    records = []
    chunks = {}
    for group, mode, use in [*subsets(c), *extra]:
        if mode not in panels:
            panels[mode] = programs(z, g, mode)
        _, a, b = panels[mode]
        lib = c[mode].to_numpy()
        counts = a[use].sum(0)
        det = b[use].sum(0)
        n = use.sum()
        total = lib[use].sum()
        equal = div(a[use], lib[use, None], 10000)
        m = np.nanmean(equal, axis=0) if total else np.full(len(keys), np.nan)
        for j, k in enumerate(keys):
            records.append(
                {
                    "side": side,
                    "group": group,
                    "mode": mode,
                    "gene": k,
                    "cells": n,
                    "denominator": total,
                    "count": counts[j],
                    "positive": det[j],
                    "rate": div(counts[j], total, 1e4).item(),
                    "per_cell": div(counts[j], n).item(),
                    "pct": div(det[j], n, 100).item(),
                    "equal_cell": m[j],
                    "n_blocks": len(np.unique(p[use])),
                }
            )
        if (
            mode == "Q20"
            and group
            in [
                "all",
                "tumor",
                "stromal",
                "endothelial",
                "blood",
                "myeloid",
                "far",
                "tight",
                "guard",
                "outside",
                "entire",
                "supported",
            ]
        ) or (group == "tumor" and mode in ["interior", "nuclear"]):
            grids = [(800, 0)]
            if mode == "Q20" and group in ["tumor", "all", "blood", "endothelial"]:
                grids.extend([(400, 0), (400, 200), (800, 400), (1200, 0), (1200, 600)])
            for w, h in grids:
                idx, hold = group_reduce(blocks(c, w, h)[use], np.column_stack([lib[use], a[use]]))
                chunks[group, mode, w, h] = (idx, hold)
    excluded = set(FOCUS).union(*(MODULES[k] for k in STATES))
    bg = depth - z["Q20"][:, g.get_indexer(sorted(excluded))].sum(1)
    require(bg.min() >= 0, "Background")
    cov = pd.DataFrame(
        {
            "bg": bg,
            "total": depth,
            "area": c.area_um2,
            "edge": c.edge,
            "wall": c.wall_um,
            "cycle": state[:, 0] * 1,
            "ifn": state[:, 1] * 1,
            "metabolic": state[:, 2] * 1,
            "x": c.x_um,
            "y": c.y_um,
        }
    )
    return (
        pd.DataFrame(records),
        chunks,
        (keys, cov[tumor].reset_index(drop=True), vals[tumor], hit[tumor]),
    )


def interval(one, two, keys):
    rng = np.random.default_rng(SEED)
    out = []
    saved = []
    for key, (i1, b1) in one.items():
        i2, b2 = two[key]
        group, mode, width, shift = key
        fields = [b1, b2]
        sampled = []
        observed = []
        mind = []
        maxd = []
        for side, idx, b in zip("SR", [i1, i2], fields, strict=True):
            n = len(b)
            v = b.sum(0)
            draws = rng.multinomial(n, np.ones(n) / n, size=DRAW).astype(float) @ b
            sampled.append(div(draws[:, 1:], draws[:, 0:1], 1e4))
            observed.append(1e4 * v[1:] / v[0])
            omit = div(v[None, 1:] - b[:, 1:], v[0] - b[:, :1], 1e4)
            mind.append(np.nanmin(omit, axis=0))
            maxd.append(np.nanmax(omit, axis=0))
            for block, totals in zip(idx, b, strict=True):
                saved.append(
                    dict(
                        group=group,
                        mode=mode,
                        width=width,
                        shift=shift,
                        side=side,
                        block=block,
                        total=totals[0],
                        **dict(zip(keys, totals[1:], strict=True)),
                    )
                )
        delta = sampled[1] - sampled[0]
        fold = div(sampled[1], sampled[0])
        low, high = np.nanquantile(delta, [0.025, 0.975], axis=0)
        for j, k in enumerate(keys):
            good = np.isfinite(fold[:, j])
            ri = np.quantile(fold[good, j], [0.025, 0.975]) if good.sum() == DRAW else [None, None]
            out.append(
                {
                    "group": group,
                    "mode": mode,
                    "width": width,
                    "shift": shift,
                    "gene": k,
                    "n_s": len(b1),
                    "n_r": len(b2),
                    "s": observed[0][j],
                    "r": observed[1][j],
                    "delta": observed[1][j] - observed[0][j],
                    "low": low[j],
                    "high": high[j],
                    "fold": div(observed[1][j], observed[0][j]).item(),
                    "fold_low": ri[0],
                    "fold_high": ri[1],
                    "finite_ratios": int(good.sum()),
                    "omit_min": min(mind[1][j] - observed[0][j], observed[1][j] - maxd[0][j]),
                    "omit_max": max(maxd[1][j] - observed[0][j], observed[1][j] - mind[0][j]),
                }
            )
    return out, saved


def decomposition(frame):
    rows = []
    for gene, t in frame[frame["mode"].eq("Q20")].groupby("gene"):
        sides = []
        for side in "SR":
            x = t[t.side.eq(side)].set_index("group")
            a = x.loc[GROUPS]
            require(
                a.cells.sum() == x.loc["all", "cells"]
                and a["count"].sum() == x.loc["all", "count"]
                and a.denominator.sum() == x.loc["all", "denominator"],
                "Group closure",
            )
            # Merge sparse immune lineages only if a denominator is absent.
            a = a.assign(label=["minor" if k in ["NK", "T", "B"] else k for k in a.index])
            grouped = a.groupby("label")[["denominator", "count", "cells"]].sum()
            grouped["weight"] = grouped.denominator / grouped.denominator.sum()
            grouped["rate"] = grouped["count"] / grouped.denominator * 1e4
            grouped["share"] = grouped["count"] / grouped["count"].sum()
            sides.append(grouped)
        s, r = sides
        within = (s.weight + r.weight) * (r.rate - s.rate) / 2
        mix = (r.weight - s.weight) * (s.rate + r.rate) / 2
        require(
            np.isclose((within + mix).sum(), (r.weight * r.rate - s.weight * s.rate).sum()),
            "Decomposition",
        )
        for key in s.index:
            rows.append(
                {
                    "gene": gene,
                    "group": key,
                    "s_share": s.share[key],
                    "r_share": r.share[key],
                    "s_mass": s.weight[key],
                    "r_mass": r.weight[key],
                    "s_rate": s.rate[key],
                    "r_rate": r.rate[key],
                    "within": within[key],
                    "mix": mix[key],
                    "delta": within[key] + mix[key],
                }
            )
    return rows


def compare_matched(tumors):
    keys = tumors[0][0]
    cov = pd.concat([p[1] for p in tumors], ignore_index=True)
    vals = np.vstack([p[2] for p in tumors])
    hit = np.vstack([p[3] for p in tumors])
    tag = np.repeat([0, 1], [len(p[1]) for p in tumors])
    fields = {
        "yield": cov.bg // 100,
        "fine": cov.bg // 50,
        "area": np.digitize(cov.area, [50, 80, 120, 180]),
        "boundary": np.digitize(cov.edge, [100, 250, 500]),
        "wall": np.searchsorted([25, 50, 100], cov.wall),
        "division": cov.cycle,
        "IFN": cov.ifn,
        "metabolic": cov.metabolic,
    }
    tests = [
        "yield",
        "yield area",
        "yield area wall boundary",
        "yield area wall boundary division IFN",
        "fine area wall boundary division IFN metabolic",
    ]
    rows = []
    for k in tests:
        frame = np.column_stack([fields[s] for s in k.split()])
        _, h = np.unique(frame, axis=0, return_inverse=True)
        h = h.ravel()
        n = np.array([np.bincount(h[tag == s], minlength=h.max() + 1) for s in [0, 1]])
        mass = n[0] * n[1] / (n[0] + n[1])
        for j, side in enumerate("SR"):
            weights = np.where(tag == j, div(mass[h], n[j, h]), 0.0)
            weights /= weights.sum()
            require(np.isfinite(weights).all() and np.isclose(weights.sum(), 1), "Bad overlap")
            good = weights > 0
            cm = weights @ vals
            den = weights @ cov.total
            pct = 100 * (weights @ hit)
            for i, g in enumerate(keys):
                rows.append(
                    dict(
                        design=k,
                        side=side,
                        gene=g,
                        used=good.sum(),
                        effective_cells=1 / (weights @ weights),
                        strata=(mass > 0).sum(),
                        rate=cm[i] / den * 10000,
                        per_cell=cm[i],
                        positive_pct=pct[i],
                        **{
                            a: weights @ cov[a]
                            for a in ["bg", "total", "area", "edge", "wall", "cycle", "ifn", "metabolic"]
                        },
                    )
                    | {"cells": int((tag == j).sum())}
                )
    return pd.DataFrame(rows)


def maps(side, c, g, z):
    keys, a, _ = programs(z, g)
    out = []
    for group, use in [
        ("tumor", c.region & c.group.eq("tumor")),
        ("blood", c.region & c.source),
        ("all", c.region),
    ]:
        idx = use.to_numpy()
        field = blocks(c, 100)[idx]
        b = keys.get_indexer(MAPS)
        require((b >= 0).all(), "Missing map key")
        ids, sums = group_reduce(
            field, np.column_stack((np.ones(idx.sum(), int), c.depth[idx], a[idx][:, b]))
        )
        means = pd.DataFrame(sums, columns=["cells", "total", *MAPS])
        means.insert(0, "x", ids % 1000)
        means.insert(0, "y", ids // 1000)
        means.insert(0, "group", group)
        means.insert(0, "side", side)
        out.append(means)
    return pd.concat(out, ignore_index=True)


def main():
    frames = []
    chunks = []
    tumors = []
    tiles = []
    sources = []
    for side in "SR":
        sources.append(before("native_" + side, True))
        c, g, z = get_spatial(side)
        f, block, t = ledger(side, c, g, z)
        frames.append(f)
        chunks.append(block)
        tumors.append(t)
        tiles.append(maps(side, c, g, z))
    summary = pd.concat(frames, ignore_index=True)
    data, archive = interval(*chunks, tumors[0][0])
    dec = pd.DataFrame(decomposition(summary))
    paired = compare_matched(tumors)
    screen = OUT / "response/screen.tsv"
    old = pd.read_csv(screen, sep="\t")
    new = summary[(summary["mode"] == "Q20") & summary.group.isin(old.group.unique())]
    for side in "SR":
        b = new[new.side == side].merge(old, on=["group", "gene"], validate="one_to_one")
        require(
            (b["count"] == b[side.lower() + "_count"]).all() and len(b) == len(FOCUS) * 8, "RNA ledger"
        )
    ints = pd.DataFrame(data)
    print(
        ints.query("group=='tumor' and width==800 and shift==0 and mode=='Q20'")
        .round(3)
        .to_string(index=False)
    )
    print(dec.query("gene=='Rhoj'").round(3).to_string(index=False))
    print(paired[paired.gene.isin(["Rhoj", "Cdc42"])].round(3).to_string(index=False))
    files = [
        tab("spatial_groups", summary),
        tab("spatial_intervals", ints),
        tab("spatial_blocks", archive),
        tab("spatial_mix", dec),
        tab("spatial_matched", paired),
        tab("spatial_tiles", pd.concat(tiles)),
    ]
    finish(
        "spatial",
        files,
        [Path(__file__), screen, ROOT / "yummer/response/plan.json", *sources],
        draws=DRAW,
        seed=SEED,
        summaries=len(summary),
        intervals=len(data),
        maps=MAPS,
    )


if __name__ == "__main__":
    main()
