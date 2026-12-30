"""External mouse-level tests with fixed transfer and exact, sex-stratified label shuffles."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require

from .base import HERE, before, bh, div, finish, loadtab, tab
from .papilla import DP
from .wound_source import MOUSE, POOLED

SEX = ["Female", "Male"]
CORE = [DP, "Epidermal", "Fibroblast", "Myeloid"]


def allocations(sex, day):
    # The first row must be the observed assignment. Each row gives the
    # female/male balanced difference of group means for that permutation.
    parts = []
    obs = []
    for key in SEX:
        idx = np.flatnonzero(sex == key)
        wound = idx[day[idx] == 4]
        k = len(wound)
        if not 0 < k < len(idx):
            return None
        obs.append(tuple(wound))
        parts.append(list(combinations(idx, k)))
    rows = list(product(*parts))
    j = rows.index(tuple(obs))
    rows[0], rows[j] = rows[j], rows[0]
    weights = np.zeros((len(rows), len(sex)))
    for h, key in enumerate(SEX):
        m = sex == key
        k = len(obs[h])
        weights[:, m] = -0.5 / (m.sum() - k)
        idx = np.array([row[h] for row in rows])
        weights[np.arange(len(rows))[:, None], idx] = 0.5 / k
    require(np.allclose(weights.sum(1), 0) and np.allclose(np.abs(weights).sum(1), 2), "Bad contrast")
    return weights


def exact(d, column="cpm"):
    value = np.log2(d[column].to_numpy() + 1)
    sex = d.sex.to_numpy()
    day = d.day.to_numpy()
    a = allocations(sex, day)
    row = {
        "n0": (day == 0).sum(),
        "n4": (day == 4).sum(),
        "cells": d.cells.sum(),
        "count": d["count"].sum(),
        "supported": False,
        "permutations": 0,
    }
    for key in SEX:
        for j in [0, 4]:
            idx = (sex == key) & (day == j)
            row[key[0] + str(j)] = idx.sum()
        if row[key[0] + "0"] and row[key[0] + "4"]:
            row[key.lower()] = (
                value[(sex == key) & (day == 4)].mean() - value[(sex == key) & (day == 0)].mean()
            )
    if a is None or min(row["n0"], row["n4"]) < 3:
        return row
    diff = a @ value
    loo = []
    for j in range(len(d)):
        i = np.arange(len(d)) != j
        means = [value[i & (sex == key) & (day == k)] for key in SEX for k in [0, 4]]
        if any(len(v) == 0 for v in means):
            continue
        loo.append(np.dot([np.mean(v) for v in means], [-0.5, 0.5, -0.5, 0.5]))
    require(len(loo) > 0 and np.isclose(diff[0], 0.5 * (row["female"] + row["male"])), "Reproduction")
    p = (np.abs(diff) >= abs(diff[0]) - 1e-12).mean()
    return row | {
        "supported": True,
        "permutations": len(a),
        "delta": diff[0],
        "p": p,
        "omit_n": len(loo),
        "omit_min": min(loo),
        "omit_max": max(loo),
        "control_mean": value[day == 0].mean(),
        "wound_mean": value[day == 4].mean(),
    }


def check(mouse):
    results = []
    for (qc, case, label, gene), d in mouse.groupby(["qc", "case", "group", "gene"], sort=False):
        if label not in CORE or (label != DP and case != "main"):
            continue
        for n in [10, 1, 3, 20]:
            for column in ["cpm", "full_cpm"]:
                eligible = d[d.cells >= n].copy()
                row = {
                    "qc": qc,
                    "case": case,
                    "group": label,
                    "gene": gene,
                    "minimum": n,
                    "scale": column,
                }
                results.append(row | exact(eligible, column))
    test = pd.DataFrame(results)
    primary = (
        (test.qc == "strict") & (test.case == "main") & (test.minimum == 10) & (test.scale == "cpm")
    )
    require(primary.sum() == 12, "Secondary family mismatch")
    test.loc[primary, "q"] = bh(test.loc[primary, "p"].fillna(1).to_numpy())
    focus = (test.group == DP) & (test.gene == "Rhoj")
    alt = (
        focus
        & (test.qc == "loose")
        & (test.case == "main")
        & (test.minimum == 10)
        & (test.scale == "cpm")
    )
    main = test[focus & primary].iloc[0]
    loose = test[alt].iloc[0]
    positive = bool(
        main.supported
        and main.p < 0.05
        and main.female > 0
        and main.male > 0
        and main.omit_min > 0
        and loose.supported
        and loose.delta > 0
    )
    print(test[primary].round(4).to_string(index=False))
    print(test[focus & test.minimum.eq(10) & test.scale.eq("cpm")].round(4).to_string(index=False))
    return test, positive


def main():
    deps = [before("wound_source"), before("atlas_model")]
    meta = loadtab("wound_source")
    parts = []
    cover = []
    for i, lib in enumerate(meta.itertuples()):
        p = before(f"heldout_{i}", True)
        entry = readj(p)
        deps.append(p)
        d = loadtab(f"heldout_{i}")
        require(d.gsm.eq(lib.gsm).all() and entry["gsm"] == lib.gsm, "Library ID mismatch")
        x = d.query("qc=='strict' & case=='main'").groupby("gene")
        require(x.cells.sum().eq(lib.strict).all() and x.common.sum().nunique() == 1, "Partition error")
        require(np.allclose(div(d["count"], d.common, 1e6), d.cpm, equal_nan=True), "Rate replay")
        parts.append(d)
        cover.append(
            {k: entry[k] for k in ["gsm", "available", "features", "common", "loose", "strict"]}
        )
    d = pd.concat(parts, ignore_index=True)
    main = d.query('qc=="strict" & case=="main"')
    x = main.loc[main.group.eq(DP) & main.gene.eq("Rhoj")]
    require(
        len(x) == 20 and len(x[x.study == POOLED]) == 6 and len(x[x.study == MOUSE]) == 14, "Mouse units"
    )
    print(x.round(2).to_string(index=False))
    tests, positive = check(d[d.study == MOUSE])
    sums = main.groupby(["study", "day", "group", "gene"], sort=False, as_index=False).agg(
        cells=("cells", "sum"),
        libraries=("gsm", "size"),
        eligible=("cells", lambda m: (m >= 10).sum()),
        total=("common", "sum"),
        count=("count", "sum"),
        positive=("positive", "sum"),
        dp=("DP", "sum"),
        ds=("DS", "sum"),
        ds_only=("DS_only", "sum"),
        ds_only_count=("DS_only_count", "sum"),
    )
    sums["pooled_cpm"] = div(sums["count"], sums.total, 1e6)
    files = [
        tab("validation_rates", main),
        tab("validation_summary", sums),
        tab("validation_tests", tests),
        tab("validation_transfer", cover),
    ]
    finish(
        "replicate",
        files,
        [Path(__file__), HERE / "validation.json", *deps],
        positive=positive,
        units=len(parts),
    )


if __name__ == "__main__":
    main()
