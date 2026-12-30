"""RNA associations in six dissociated tumors and the two local sections, summarized separately."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require

from ..response.base import MODULES
from .base import HERE, TARGETS, WORK, before, div, finish, get_spatial, loadtab, tab
from .spatial import blocks, group_reduce

MODULE_KEYS = ["division", "synthesis", "IFN", "glycolysis_hypoxia", "pigment", "ERK_feedback"]
INDIVIDUAL = [
    "Cdc42ep4",
    "Cdc42bpb",
    "Pak1",
    "Foxc2",
    "Notch4",
    "Efnb2",
    "Igf2bp1",
    "Has2",
    "Ccl2",
    "Axl",
    "Bad",
    "Met",
]


def residualize(y, strata):
    """Center within local depth (and optionally measured cell complexity) strata."""
    key = np.unique(strata, axis=0, return_inverse=True)[1].ravel()
    counts = np.bincount(key)
    _, total = group_reduce(key, y)
    res = y - total[key] / counts[key, None]
    return res, (counts[key] > 1).sum()


def measurements(genes, x, lib, rest):
    use = {}
    for k in [*TARGETS, *INDIVIDUAL]:
        if k in genes:
            use[k] = [k]
    for k in MODULE_KEYS:
        a = [v for v in MODULES[k] if v in genes]
        require(len(a) == len(MODULES[k]), "Incomplete shared program")
        use[k] = a
    require(set(TARGETS).isdisjoint(set().union(*(MODULES[k] for k in MODULE_KEYS))), "Check outcomes")
    ix = genes.get_indexer(sorted(set().union(*use.values())))
    bg = lib - x[:, ix].sum(axis=1)
    require(bg.min() > 0, "Background count")
    depth = np.floor(10 * np.log2(bg))
    target = pd.Index(use)
    v = np.column_stack([x[:, genes.get_indexer(a)].sum(axis=1) for a in use.values()])
    score = np.log1p(v * 1e4 / bg[:, None])
    rows = []
    for method, terms in [("depth", [depth]), ("full", [depth, *rest])]:
        residual, n = residualize(score, np.column_stack(terms))
        for k in TARGETS:
            if k not in use:
                continue
            j = target.get_loc(k)
            rx = residual[:, j]
            for l, gene in enumerate(target):
                if j == l:
                    continue
                ry = residual[:, l]
                ratio = div(rx @ ry, np.sqrt((rx @ rx) * (ry @ ry))).item()
                rows.append(
                    {
                        "terms": method,
                        "anchor": k,
                        "gene": gene,
                        "cells": len(lib),
                        "usable": n,
                        "detected_x": (v[:, j] > 0).sum(),
                        "detected_y": (v[:, l] > 0).sum(),
                        "r": ratio,
                    }
                )
    return rows


def main():
    rows = []
    deps = []
    lib = []
    for i in range(6):
        p = before(f"melanoma_{i}")
        deps.append(p)
        sample = readj(p)["sample"]
        a = loadtab(f"melanoma_{i}")
        lib.append(a)
        with np.load(WORK / f"melanoma_{i}.npz") as f:
            mask = f["label"] == "tumor"
            g = pd.Index(f["genes"])
            v = f["values"][mask]
            total = f["lib"][mask]
            single = a[a.group == "tumor"].set_index("gene").loc[TARGETS]
            require(
                np.array_equal(single["count"], v[:, g.get_indexer(TARGETS)].sum(0))
                and single.n.eq(len(v)).all()
                and single.total.eq(total.sum()).all(),
                "Public counts",
            )
            block = [f["detected"][mask] // 400]
            results = measurements(g, v, total, block)
            rows.extend(
                [{"source": "GSE208205", "sample": sample, "arm": readj(p)["arm"]} | r for r in results]
            )
    for side in "SR":
        deps.append(before("native_" + side, True))
        c, g, z = get_spatial(side)
        keep = (c.region & c.group.eq("tumor")).to_numpy()
        block = [
            blocks(c, 200)[keep],
            np.searchsorted([50, 80, 120, 180], c.area_um2[keep]),
            np.searchsorted([25, 50, 100], c.wall_um[keep]),
        ]
        results = measurements(g, z["Q20"][keep], c.depth.to_numpy()[keep], block)
        rows.extend([{"source": "Xenium", "sample": side, "arm": side} | r for r in results])
    v = pd.DataFrame(rows)
    avg = (
        v[v.source == "GSE208205"]
        .groupby(["terms", "anchor", "gene"], as_index=False)
        .agg(
            libraries=("r", "count"),
            median=("r", "median"),
            minimum=("r", "min"),
            maximum=("r", "max"),
            positives=("r", lambda a: (a > 0).sum()),
        )
    )
    for side in "SR":
        s = v[v["sample"] == side][["terms", "anchor", "gene", "r"]].rename(columns={"r": side})
        avg = avg.merge(s, how="left", on=["terms", "anchor", "gene"])
    print(
        avg.query('terms=="full" and (gene in @MODULE_KEYS or gene=="Ccl2" or abs(median)>0.07)')
        .round(4)
        .to_string(index=False)
    )
    files = [
        tab("melanoma_rates", pd.concat(lib, ignore_index=True)),
        tab("melanoma_context", v),
        tab("melanoma_agreement", avg),
    ]
    finish(
        "roles",
        files,
        [Path(__file__), HERE / "spatial.py", HERE / "melanoma.py", *deps],
        programs=MODULE_KEYS,
        note="Correlations are within annotation, location and depth controls. No assignment of resistance to public libraries. No inferred Rhoq in either Xenium section.",
    )


if __name__ == "__main__":
    main()
