"""Localize screen-selected Ccl3 RNA and challenge the gradient within myeloid calls."""

import numpy as np
import pandas as pd

from arborst.common import readj, require, tsv

from ..core import SAMPLES
from ..response.base import MODULES, columns
from .base import BANDS, HERE, RESULTS, bands, blocks, fields, sample, save
from .data import PANELS, load
from .matching import by_stratum, summarize

P = readj(HERE / "challenge.json")
MARKS = [
    "Ccl3",
    "Ccl2",
    "Acod1",
    "Ccr2",
    "Ccr1",
    "Ccr5",
    "Hspa1b",
    "Hmox1",
    "Arg1",
    "Mrc1",
    "Igfbp3",
    "Igf2bp1",
    "Vegfa",
    "Tnf",
    "IFN",
    "inflammatory",
    "scavenger",
    "glycolysis_hypoxia",
    "stress",
    "chemo_T",
]
CASES = [
    "primary",
    "field",
    "guard",
    "multi",
    "four",
    "tight",
    "clean",
    "depth",
    "edge",
    "core",
    "size",
    "intensity",
    "myeloid",
    "Arg1",
    "phenotype",
    "Ccr2",
    "noCcr2",
    "noArg1",
    "stress",
    "hypoxia",
    "IFN",
    "fine",
    "broad",
    "shift",
    "no_strip",
]


def partition(a, values):
    c = a.c
    g = a.groups()
    gates = {k: c.group.eq(k).to_numpy() for k in sorted(c.group.unique())}
    gates.update(
        whole=g["all"],
        blood=c.source.to_numpy(),
        M_inclusive=g["has_myeloid"],
        M_guard=g["myeloid_guard"],
        T_inclusive=g["has_T"],
    )
    bin = bands(a.d["base"])
    site = blocks(c)
    out = []
    for k, keep in gates.items():
        for band, mask in [("region", g["all"]), *[(b, bin == j) for j, b in enumerate(BANDS)]]:
            sel = keep & mask & c.region.to_numpy()
            if not sel.any():
                continue
            local = site[sel]
            lib = int(c.depth.to_numpy()[sel].sum())
            for marker, x in values.items():
                m = x[sel]
                total = x[c.region.to_numpy() & mask].sum()
                n = m.sum()
                top = np.bincount(local, weights=m).max()
                out.append(
                    {
                        "group": k,
                        "band": band,
                        "marker": marker,
                        "sites": len(m),
                        "molecules": n,
                        "depth": lib,
                        "positive": (m > 0).sum(),
                        "two": (m >= 2).sum(),
                        "per10k": 1e4 * n / lib if lib else None,
                        "pct": 100 * (m > 0).mean(),
                        "pct_share": 100 * n / total if total else None,
                        "max_site": m.max(),
                        "blocks": len(np.unique(local[m > 0])),
                        "largest": top,
                        "co_Ccl3": int(((m > 0) & (values["Ccl3"][sel] > 0)).sum()),
                    }
                )
    return pd.DataFrame(out)


def condition(a, values, case, bg):
    c = a.c
    mask = c.region.to_numpy().copy()
    g = a.groups(case if case in ("guard", "tight") else "main")
    mask &= g["myeloid"] & (c.depth.to_numpy() > 0)
    if case == "clean":
        mask &= ~(c.source | c.has_endothelial | c.ambiguous).to_numpy()
    if case == "core":
        mask &= c.edge.to_numpy() > 200
    if case == "no_strip":
        mask &= c.no_strip.to_numpy()
    if case.startswith("no") and case[2:] in ("Ccr2", "Arg1"):
        mask &= values[case[2:]] == 0
    w = {"fine": 100, "broad": 400}.get(case, 200)
    shift = 100 if case == "shift" else 0
    keys = [fields(c.x_um, c.y_um, w, shift)]
    if case != "field":
        mask &= bg >= 50
        keys.append(bg // (50 if case == "depth" else 100))
    if case == "size":
        keys.append(np.searchsorted([50, 80, 120, 180], c.area_um2))
    if case == "intensity":
        keys.append(np.searchsorted([50, 100, 200, 400], c.edge))
    if case == "myeloid":
        keys.append(np.searchsorted([4, 8, 15, 29], a.reads["myeloid"]))
    if case in ("Ccr2", "Arg1"):
        keys.append(values[case] > 0)
    if case == "phenotype":
        keys.extend([values[k] > 0 for k in ("Ccr2", "Arg1", "Mrc1")])
    if case in ("stress", "hypoxia", "IFN"):
        k = "glycolysis_hypoxia" if case == "hypoxia" else case
        keys.append(np.searchsorted([0, 2, 5, 9, 15, 29], values[k]))
    d = a.d[case] if case in ("multi", "four") else a.d["base"]
    near = (d <= 25) & (d > 10 if case == "edge" else True)
    outer = (d > 50) & (d <= 100)
    mask &= near | outer
    return mask, [k[mask] for k in keys], near[mask], fields(c.x_um, c.y_um, 800, shift)[mask]


def run(name):
    a = load(name)
    definitions = {k: MODULES.get(k, [k]) for k in MARKS}
    values = {k: np.asarray(a.x[:, columns(a.genes, v)].sum(1)).ravel() for k, v in definitions.items()}
    omit = sorted(set().union(*PANELS.values(), *definitions.values()))
    lib = a.c.depth.to_numpy()
    bg = lib - np.asarray(a.x[:, columns(a.genes, omit)].sum(1)).ravel()
    require((bg >= 0).all(), "Background")
    comp = partition(a, values)
    x = np.column_stack(list(values.values()))
    y = np.column_stack([1e4 * x, 100.0 * (x > 0), 100.0 * (x >= 2)])
    z = np.ones_like(y)
    z[:, : len(values)] = lib[:, None]
    out = []
    for case in CASES:
        mask, keys, d, b = condition(a, values, case, bg)
        m = by_stratum(keys, d, y[mask], z[mask], b)
        if m is None:
            continue
        stats, _ = summarize(*m, P["seed"] + SAMPLES.index(name), 3000 if case == "primary" else 0)
        t = pd.DataFrame(
            [(k, u) for u in ("RNA", "pct", "two") for k in MARKS], columns=["marker", "unit"]
        )
        t["case"] = case
        for k, v in stats.items():
            t[k] = v
        out.append(t)
    table = pd.concat(out, ignore_index=True)
    print(
        comp.query(
            "marker=='Ccl3' and group in ('myeloid','tumor','mixed','whole','M_inclusive') and band in ('region','near','outer')"
        )
        .round(2)
        .to_string(index=False)
    )
    print(
        table.query("marker=='Ccl3' and unit=='RNA'")[
            ["case", "near", "outer", "delta", "n_near", "n_outer", "drop_min", "drop_max", "lo", "hi"]
        ]
        .round(2)
        .to_string(index=False)
    )
    p = RESULTS / name / "sources.tsv"
    q = RESULTS / name / "chemokine.tsv"
    tsv(comp, p)
    tsv(table, q)
    save(
        "chemokine",
        [p, q],
        [*a.sources, HERE / "challenge.json", HERE / "matching.py"],
        name,
        a.cache,
        background_excluded=omit,
    )


if __name__ == "__main__":
    run(sample())
