"""Challenge, without refitting, in public tumor and normal preparations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import readj, require, sha, tsv, writej

from .discover import LAB, grouped, lib, normal, top
from .domains import A, read_masks, scores, second
from .matrices import MAIN, PUBLIC, REF, SECOND, M, O, load


def check():
    cutoff = readj(O / "boundary.json")["thresholds"]["disk"]
    rows = []
    b = second()
    rng = np.random.default_rng(251914)

    def evaluate(name, group, x, g, keys, training):
        num = top(x, g, A)
        den = lib(x, g)
        alt = top(x, g, b)
        require(len(den) >= 35 and den.sum() > 0, "Insufficient public cells")
        score = 1e4 * num.sum() / den.sum()
        # Repeated, independent sets of 35 cells drawn without replacement within each set.
        ids = np.stack([rng.choice(len(den), size=35, replace=False) for _ in range(500)])
        numerator = num[ids].sum(axis=1)
        counts = den[ids].sum(axis=1)
        raw = 1e4 * numerator.sum(axis=1) / counts
        high = (raw >= cutoff) & ((numerator > 0).sum(axis=1) >= 6)
        rows.append(
            {
                "sample": name,
                "group": group,
                "discovery": training,
                "cells": len(den),
                "panel_size": len(keys),
                "genes": len(set(A) & keys),
                "other_genes": len(set(b) & keys),
                "score": score,
                "alt": 1e4 * alt.sum() / den.sum(),
                "pool_lo": np.quantile(raw, 0.05),
                "pool_hi": np.quantile(raw, 0.95),
                "above": high.mean(),
                "depth": counts.mean(),
                "missing": ",".join(sorted(set(A) - keys)),
            }
        )

    for name in [*PUBLIC, SECOND]:
        q = grouped("reference" if name in PUBLIC else SECOND)
        x, _, g, keys = load(name)
        for i, group in [(1, "Bmp2-high"), (-1, "immune")]:
            ix = q.loc[(q["sample"] == name) & (q.ref == i), "row"].to_numpy()
            evaluate(name, group, x[ix], g, keys, name in PUBLIC)
    for age in ["5w", "9w"]:
        skin, keys = normal(age, g)
        y = top(skin, g, ["Col1a1", "Col1a2", "Lum", "Col6a3", "Pdgfra"])
        fib = (y.sum(axis=1) >= 5) & ((y > 0).sum(axis=1) >= 2)
        evaluate(age, "normal skin", skin, g, keys, age == "5w")
        if fib.sum() >= 35:
            evaluate(age, "matrix rich", skin[fib], g, keys, age == "5w")
    df = pd.DataFrame(rows)
    tsv(df, O / "reference.tsv")
    print(
        df[["sample", "group", "genes", "cells", "score", "above", "missing"]]
        .round(2)
        .to_string(index=False)
    )
    records = {}
    for name in MAIN:
        d = scores(name)
        m = read_masks(name)
        area = d["area"]

        def overlap(mask1, mask2, area=area):
            return 2 * area[mask1 & mask2].sum() / (area[mask1].sum() + area[mask2].sum())

        stats = {k: overlap(m["main"], v) for k, v in m.items()}
        lab, _n = ndi.label(m["main"], np.ones((3, 3), int))
        stats["regions"] = sorted(
            np.bincount(lab.ravel(), weights=area.ravel())[1:].astype(int).tolist(), reverse=True
        )
        stats["support"] = int(area[d["disk_ok"]].sum())
        stats["tumor_markers_present"] = int((d["disk_ok"] & m["main"]).sum())
        stats["hist"] = np.histogram(
            d["disk"][d["disk_ok"]],
            np.r_[-1, np.arange(10, 280, 10), np.inf],
            weights=area[d["disk_ok"]].astype("i8"),
        )[0]
        records[name] = stats
        print(name, stats["regions"], "secondary agreement", stats["panel_b"])
    writej(
        O / "reference.json",
        {
            "diagnostics": records,
            "candidates": readj(LAB / "public.json"),
            "sources": [readj(REF / (s + ".json")) for s in [*PUBLIC, "skin"]],
            "inputs": {n: sha(M / n / "receipt.json") for n in [*PUBLIC, SECOND, *MAIN]},
            "program": sha(Path(__file__)),
            "reference": sha(O / "reference.tsv"),
            "boundary": sha(O / "boundary.json"),
        },
    )


if __name__ == "__main__":
    check()
