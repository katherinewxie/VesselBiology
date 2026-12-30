"""Sensitivity checks on the spatial changes after the transfer test, without Rhoq."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from ..response.base import GATES, GROUPS
from . import panel_map, stroma_native
from .base import DRAW, SEED, div
from .myeloid_context import select
from .spatial import blocks, group_reduce
from .stroma_cells import SETS

READOUTS = {
    "chemokine": SETS["shared_chemo"],
    "interstitial": SETS["shared_inter"],
    "without_Mfap5": [k for k in SETS["shared_inter"] if k != "Mfap5"],
    "without_three": [k for k in SETS["shared_chemo"] if k not in ["Ccl2", "Ccl7", "Ccl8"]],
    "Ccl2+Ccl7": ["Ccl2", "Ccl7"],
}


def groups(c, x, genes, rhoj):
    a = (c.region & c.group.eq("stromal")).to_numpy()
    competing = GATES["myeloid"]["genes"].split() + GATES["tumor"]["genes"].split()
    isolated = select(x, genes, competing).sum(1).to_numpy() == 0
    strong = (select(x, genes, ["Pdgfra", "Lum"]) > 0).all(1).to_numpy()
    return {
        "main": a,
        "intersection": a & c.tight.eq("stromal").to_numpy(),
        "isolated": a & isolated,
        "strong": a & strong,
        "Rhoj_detected": a & (rhoj > 0),
        "Rhoj_undetected": a & (rhoj == 0),
    }


def source_shares(side, mode, c, d):
    rows = []
    ref = d[c.region].sum()
    cells = c.group.to_numpy()
    for key in GROUPS:
        keep = c.region.to_numpy() & (cells == key)
        totals = d[keep].sum()
        for k, v in totals.items():
            rows.append(
                {
                    "side": side,
                    "mode": mode,
                    "group": key,
                    "gene": k,
                    "cells": int(keep.sum()),
                    "total": int(c[mode][keep].sum()),
                    "count": v,
                    "region_count": ref[k],
                    "share": div(v, ref[k]).item(),
                }
            )
    return rows


def section(side):
    c, _, _, x, g = panel_map.read(side)
    values = stroma_native.read(side)
    keys = stroma_native.GENES
    require(np.array_equal(x[:, g.get_indexer(keys)].toarray(), values["Q20"]), "Panel readback")
    split = groups(c, x, g, values["Q20"][:, keys.get_loc("Rhoj")])
    area = blocks(c)
    records, shares, est = [], [], {}
    for mode, y in values.items():
        d = pd.DataFrame(y, columns=keys)
        for k, names in READOUTS.items():
            d[k] = d[names].sum(1)
        shares += source_shares(side, mode, c, d)
        for rule, mask in split.items():
            a = d[mask].to_numpy()
            dep = c[mode].to_numpy()[mask]
            key, t = group_reduce(area[mask], np.column_stack([dep, a]))
            n = len(key)
            rng = np.random.default_rng(SEED + 1721 + ord(side))
            sims = rng.multinomial(n, np.full(n, 1 / n), size=DRAW) if n else np.zeros((DRAW, 0), int)
            z = np.vstack([t.sum(0), sims @ t])
            rates = div(z[:, 1:], z[:, :1], 1e4)
            ok = n >= 5 and len(a) >= 20
            for j, gene in enumerate(d):
                records.append(
                    {
                        "side": side,
                        "mode": mode,
                        "rule": rule,
                        "gene": gene,
                        "cells": len(a),
                        "blocks": n,
                        "count": int(a[:, j].sum()),
                        "positive": int((a[:, j] > 0).sum()),
                        "total": int(dep.sum()),
                        "rate": rates[0, j],
                        "supported": ok,
                    }
                )
                est[(mode, rule, gene)] = rates[:, j], ok
    return records, shares, est


def measure(main):
    raw, shares, est = [], [], {}
    for side in "SR":
        a, b, est[side] = section(side)
        raw += a
        shares += b
    contrasts = []
    for (mode, rule, gene), (s, ok) in est["S"].items():
        r, rok = est["R"][(mode, rule, gene)]
        support = ok and rok
        result = {"mode": mode, "rule": rule, "gene": gene, "supported": support, "S": s[0], "R": r[0]}
        for stat, x in [("delta", r - s), ("fold", div(r, s))]:
            good = x[1:][np.isfinite(x[1:])]
            full = support and len(good) >= DRAW * 0.95 and np.isfinite(x[0])
            lo, hi = np.quantile(good, [0.025, 0.975]) if full else (np.nan, np.nan)
            result.update(
                {
                    stat: x[0] if full else np.nan,
                    stat + "_n": len(good),
                    stat + "_low": lo,
                    stat + "_high": hi,
                }
            )
        contrasts.append(result)
    a, b, d = map(pd.DataFrame, [raw, shares, contrasts])
    identity = ["side", "gene"]
    previous = main[main.variant == "main"].set_index(identity)
    curr = a[(a["mode"] == "Q20") & (a.rule == "main")].set_index(identity).loc[previous.index]
    for item in ["cells", "blocks", "total", "count", "rate"]:
        require(np.allclose(curr[item], previous[item]), "Difference from original definition")
    return {"stroma_check": a, "stroma_sources": b, "stroma_details": d}


def sources():
    return [
        Path(__file__),
        Path(stroma_native.__file__),
        stroma_native.PLAN,
        Path(stroma_native.native.__file__),
    ], [p for side in "SR" for p in stroma_native.paths(side)]
