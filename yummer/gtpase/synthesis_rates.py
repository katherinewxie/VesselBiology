"""Descriptive matched detection frequencies for the synthesis association."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from arborst.common import readj, require
from yummer.gtpase import common_matrix, panel_map
from yummer.gtpase import metabolic as met
from yummer.gtpase.base import DEST, HERE, WORK, before, finish, tab
from yummer.gtpase.spatial import blocks

PLAN = Path(__file__).with_name("rates_plan.json")
CYCLE = Path(__file__).with_name("cycle_plan.json")
SPEC = readj(CYCLE)
PANEL = SPEC["panel"]
TARGETS = SPEC["targets"]
ATLAS = "Skin atlas"


def score(v, bins):
    return np.floor(bins * (rankdata(v) - 0.5) / len(v)).astype(int)


def strata(x, detected, total=None, location=None):
    """Rows stay in the same complexity bin when their background feature counts tie."""
    other = np.asarray(detected, dtype=int) - (x > 0).sum(axis=1).to_numpy()
    require((other >= 0).all(), "Negative other genes")
    rule = score(other, 20)
    out = {
        "crude": np.zeros(len(other), dtype=int),
        "complexity": rule,
        "Mki67": 2 * rule + (x.Mki67.to_numpy() > 0),
    }
    if total is not None:
        remaining = np.asarray(total, dtype=np.int64) - x.to_numpy(dtype=np.int64).sum(axis=1)
        require((remaining >= 0).all(), "Negative background expression")
        out["depth"] = 10 * score(other, 10) + score(remaining, 10)
    if location is not None:
        out["block"] = 20 * np.asarray(location, dtype=int) + rule
    return out


def measure(x, detected, total, source, sample, group, location=None):
    active = [g for g in TARGETS if g in x]
    require(
        set(TARGETS) - set(active) == ({"Rhoq"} if source == met.SPATIAL else set())
        and x.columns.is_unique,
        "Target coverage",
    )
    shown = x[[*active, *PANEL, "Mki67"]]
    reg = strata(shown, detected, total, location)
    breadth = (shown[PANEL] > 0).sum(axis=1).to_numpy()
    basis = {"source": source, "sample": sample, "group": group}
    n = len(x)
    ref = []
    estimates = []
    for method, bins in reg.items():
        level, j = np.unique(bins, return_inverse=True)
        j = j.ravel()
        counts = []
        for arm in (breadth == 0, breadth >= 2):
            counts.append(np.bincount(j[arm], minlength=len(level)))
        a, b = np.column_stack(counts).astype(float).T
        keep = (a > 0) & (b > 0)
        w = 2 * a[keep] * b[keep] / (a[keep] + b[keep])
        if len(w):
            w = w / w.sum()
        for gene in active:
            key = basis | {"method": method, "gene": gene}
            v = shown[gene].to_numpy()
            p = int((v > 0).sum())
            row = key | {
                "cells": n,
                "positive": p,
                "one": int((breadth == 1).sum()),
                "strata": int(keep.sum()),
            }
            table = pd.DataFrame({"stratum": level, "low_n": a.astype(int), "high_n": b.astype(int)})
            weight = np.zeros(len(level))
            weight[keep] = w
            table["weight"] = weight
            for name, arm, sizes in [("low", breadth == 0, a), ("high", breadth >= 2, b)]:
                denom = sizes[keep]
                pos = np.bincount(j[arm], weights=(v[arm] > 0).astype(float), minlength=len(level))
                table[name + "_positive"] = pos.astype(int)
                row[name + "_cells"] = int(sizes.sum())
                row[name + "_kept"] = int(denom.sum())
                row[name + "_effective"] = 1 / (w @ (w / denom)) if len(w) else 0
                row[name + "_percent"] = 100 * w @ (pos[keep] / denom) if len(w) else np.nan
                if total is not None:
                    counts_per_gene = np.bincount(j[arm], weights=v[arm], minlength=len(level))
                    table[name + "_molecules"] = counts_per_gene.astype(int)
                    row[name + "_mean"] = w @ (counts_per_gene[keep] / denom) if len(w) else np.nan
            row["difference"] = row["high_percent"] - row["low_percent"]
            row["supported"] = bool(
                n >= 200
                and min(p, n - p) >= 10
                and min(row["low_effective"], row["high_effective"]) >= 20 - 1e-9
            )
            estimates.append(row)
            ref.append(table.assign(**key))
    return pd.DataFrame(estimates), pd.concat(ref, ignore_index=True)


def prepare():
    results = []
    keys = [*TARGETS, *PANEL, "Mki67"]
    for i in range(6):
        receipt = readj(DEST / f"melanoma_{i}.json")
        with np.load(WORK / f"melanoma_{i}.npz") as z:
            keep = z["label"] == "tumor"
            j = pd.Index(z["genes"]).get_indexer(keys)
            require(min(j) >= 0, "YUMMER measurement")
            x = pd.DataFrame(z["values"][keep][:, j], columns=keys)
            results.append(
                measure(
                    x,
                    z["detected"][keep],
                    z["lib"][keep],
                    met.DISCOVERY,
                    receipt["sample"],
                    "tumor-like",
                )
            )
    for side in "SR":
        c, _g, _z, y, g = panel_map.read(side)
        keep = (c.region & c.group.eq("tumor")).to_numpy()
        x = y[keep].tocsr()
        x.eliminate_zeros()
        cols = [k for k in keys if k != "Rhoq"]
        idx = g.get_indexer(cols)
        require((idx >= 0).all() and "Rhoq" not in g, "Xenium measurement")
        frame = pd.DataFrame(x[:, idx].toarray(), columns=cols)
        results.append(
            measure(
                frame,
                x.getnnz(axis=1),
                x.sum(axis=1).A1,
                met.SPATIAL,
                side,
                "tumor-like",
                blocks(c)[keep],
            )
        )
    del x, y
    raw, c, g = common_matrix.load_counts()
    selected = c.lineage.isin(SPEC["skin"])
    idx = g.get_indexer(keys)
    require(min(idx) >= 0, "Skin measurement")
    cells = c.reset_index(drop=True)
    for (library, pop), members in cells.loc[selected.to_numpy()].groupby(
        ["sub_sample", "lineage"], observed=True
    ):
        cohort = raw[members.index].tocsr()
        cohort.eliminate_zeros()
        val = pd.DataFrame(cohort[:, idx].toarray(), columns=keys)
        results.append(measure(val, cohort.getnnz(axis=1), cohort.sum(axis=1).A1, ATLAS, library, pop))
    del raw
    info, _files = met.inputs()
    braf, raw, features = met.read_matrix(full=True)
    prefixes = set(info.loc[info.kind == "primary", "sample"])
    idx = features.get_indexer(keys)
    require(min(idx) >= 0, "Braf measurement")
    for sample, unit in braf.groupby("sample"):
        if sample in prefixes and len(unit) >= met.MIN_CELLS:
            val = pd.DataFrame(raw[unit.index][:, idx].toarray(), columns=keys)
            results.append(measure(val, unit.detected, None, met.STUDY, sample, "NC-derived"))
    return tuple(pd.concat(v, ignore_index=True) for v in zip(*results, strict=True))


def main():
    deps = [
        before("metabolic", True),
        before("common_matrix", True),
        *[before("native_" + side, True) for side in "SR"],
        *[before(f"melanoma_{i}", True) for i in range(6)],
    ]
    rates, raw = prepare()
    print(
        rates[rates.supported & (rates.gene == "Rhoq")]
        .groupby(["source", "group", "method"])
        .difference.agg(["mean", "count"])
    )
    finish(
        "synthesis_rates",
        [tab("synthesis_rates", rates), tab("synthesis_bins", raw)],
        [
            Path(__file__),
            PLAN,
            CYCLE,
            Path(met.__file__),
            Path(common_matrix.__file__),
            Path(panel_map.__file__),
            HERE / "spatial.py",
            *deps,
        ],
        scope="Post hoc effect sizes only. The Braf subset has normalized data. Comparisons use detection within each sample. No Rhoq on the spatial panel.",
    )


if __name__ == "__main__":
    main()
