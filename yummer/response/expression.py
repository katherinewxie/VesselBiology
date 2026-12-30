"""Cell evidence, program rates, mixture accounting inputs and full panel screen."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from .base import (
    BASE,
    GROUPS,
    HERE,
    READOUTS,
    WORK,
    boundaries,
    finish,
    load_cells,
    matrix,
    per10k,
    rowsums,
    sample,
)

# "has_X" includes mixed profiles. Other named groups are mutually exclusive.
SUBSETS = ["all", *GROUPS, "has_T", "has_myeloid", "has_tumor", "CD8_T", "nonimmune"]
FOCUS = [
    "all",
    "tumor",
    "myeloid",
    "T",
    "has_T",
    "has_myeloid",
    "has_tumor",
    "endothelial",
    "stromal",
    "CD8_T",
    "nonimmune",
]


def subsets(c, y):
    yk = list(READOUTS)
    g = c.group.to_numpy()
    keep = {"all": np.ones(len(g), bool), **{k: g == k for k in GROUPS}}
    keep.update({k: c[k].to_numpy() for k in ("has_T", "has_myeloid", "has_tumor")})
    keep["CD8_T"] = keep["has_T"] & (y[:, yk.index("CD8")] > 0)
    keep["nonimmune"] = ~(
        c.has_T | c.has_NK | c.has_B | c.has_myeloid | c.has_stromal | c.has_endothelial
    ).to_numpy()
    return keep


def rates(c, y, ng, masks, d):
    # A sum of RNA proportions measures a panel footprint, not pathway activity.
    lib = c.depth.to_numpy()
    sets = subsets(c, y)
    region = c.region.to_numpy()
    good = (ng >= 2) & (y >= 3)
    positive = y > 0
    yrows = []
    nkeys = list(READOUTS)

    def measure(use, scenario, label, region_key):
        n = int(use.sum())
        if n == 0:
            return
        count = y[use].sum(axis=0)
        tot = lib[use].sum()
        many = good[use].sum(axis=0)
        area = d["area"][masks[region_key]].sum()
        integral = per10k(y[use], np.maximum(lib[use], 1)[:, None]).sum(0)
        dframe = pd.DataFrame(
            {
                "scenario": scenario,
                "group": label,
                "marker": nkeys,
                "n": n,
                "area_um2": area,
                "genic": tot,
                "count": count,
                "detected": positive[use].sum(axis=0),
                "multiple": many,
                "rate": per10k(count, tot),
                "mm2": count * 1e6 / area,
                "per_cell": count / n,
                "equal_cell": integral / max(1, (lib[use] > 0).sum()),
                "positive_pct": positive[use].sum(axis=0) * 100 / n,
                "multiple_pct": np.where(
                    [len(v) > 1 for v in READOUTS.values()], many * 100 / n, np.nan
                ),
            }
        )
        yrows.append(dframe)

    for label, keep in sets.items():
        measure(keep & region, "main", label, "main")
        if label not in FOCUS:
            continue
        for scenario, col in [
            ("whole", "main"),
            ("intersection", "both"),
            ("panel_b", "alternate"),
            ("inner100", "inner"),
            ("no_strip", "no_strip"),
        ]:
            measure(keep & c[col].to_numpy(), scenario, label, scenario)
        for scenario, threshold in [("depth100", 100), ("depth300", 300)]:
            measure(keep & region & (lib >= threshold), scenario, label, "main")
        if label in GROUPS:
            for key in ("loose", "tight", "counts", "panel_b"):
                measure((c[key].to_numpy() == label) & region, "gate_" + key, label, "main")
    return pd.concat(yrows, ignore_index=True)


def gene_screen(x, genes, c, y):
    """Full-panel rates, molecular numerators, equal-cell weighting and single-block deletions."""
    sets = subsets(c, y)
    key = (c.y_um // 800).astype(int) * 1000 + (c.x_um // 800).astype(int)
    blocks = key.to_numpy()
    out = []
    for label in [
        "all",
        "tumor",
        "myeloid",
        "T",
        "has_T",
        "has_myeloid",
        "endothelial",
        "stromal",
        "nonimmune",
    ]:
        use = c.region.to_numpy() & sets[label]
        a = x[use]
        lib = c.depth.to_numpy()[use]
        _, b = rowsums(a, blocks[use])
        counts = b.sum(axis=0)
        total = lib.sum()
        require(
            np.array_equal(counts, np.asarray(a.sum(0)).ravel()) and total == counts.sum(),
            "Gene sum mismatch",
        )
        deletion = per10k(counts - b, total - b.sum(axis=1, keepdims=True))
        agg = np.asarray((1 / np.maximum(lib, 1)) @ a).ravel()
        out.append(
            pd.DataFrame(
                {
                    "group": label,
                    "gene": genes,
                    "n": len(lib),
                    "genic": total,
                    "count": counts,
                    "detected": np.asarray((a > 0).sum(0)).ravel(),
                    "rate": per10k(counts, total),
                    "per_cell": counts / len(lib),
                    "equal_cell": 1e4 * agg / np.count_nonzero(lib),
                    "blocks": len(b),
                    "blocks_with_rna": (b > 0).sum(axis=0),
                    "omit_min": np.nanmin(deletion, axis=0),
                    "omit_max": np.nanmax(deletion, axis=0),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def run(name):
    f, out = WORK / name, BASE / name
    c = load_cells(name)
    x, obs, g = matrix(name)
    require(c.cell_id.equals(obs.cell_id), "Changed cell order")
    masks, d = boundaries(name)
    with np.load(f / "reads.npz") as r:
        y, seen = r["counts"], r["detected"]
    rates_frame = rates(c, y, seen, masks, d)
    gene_frame = gene_screen(x, g, c, y)
    tsv(rates_frame, out / "rates.tsv")
    tsv(gene_frame, out / "genes.tsv")
    print(name, rates_frame.shape, gene_frame.shape)
    print(
        rates_frame.query(
            "scenario == 'main' and group in ['all','myeloid','T','has_T','tumor','has_myeloid'] and marker in ['Arg1','Mki67','division','IFN','cytotoxic','Cd274','Ngf','Pdcd1']"
        )
        .pivot(index="marker", columns="group", values="rate")
        .round(3)
        .to_string()
    )
    finish(
        f / "expression.json",
        [out / "rates.tsv", out / "genes.tsv"],
        [Path(__file__), HERE / "base.py", HERE / "plan.json", f / "cells.json"],
        name=name,
        rows=len(rates_frame),
        gene_rows=len(gene_frame),
    )


if __name__ == "__main__":
    run(sample())
