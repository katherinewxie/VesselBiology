"""Does the Q4 gradient survive other explanations? Added after the first atlas results, see AMENDMENT3.md.

python -m vessel_biology.followup atlas|ssc     writes outputs/vessel_biology/<cohort>/followup_q4.json and .tsv

Every row is the Q4 slope (log odds of resident among resident and recirculating transcripts of T cells, per 10 um from the wall), one value per donor.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import analyze as AN
from .controls import REPEATS, read
from .data import OUT

PLAN = AN.PLAN
EPITHELIUM = ["KC", "KC_adnexal", "Sweat"]


def around(C):
    """Distance of each T cell to the nearest epithelial and lymphatic endothelial cell, and T cells within 30 um."""
    e, l, n = (np.full(len(C), np.nan) for _ in range(3))
    for _, g in C.groupby("region"):
        t = g[g.type == "T"]
        if not len(t):
            continue
        xy = t[["x", "y"]].to_numpy()
        for out, k in ((e, EPITHELIUM), (l, ["LEC"])):
            q = g[g.type.isin(k)]
            out[t.index] = cKDTree(q[["x", "y"]]).query(xy)[0] if len(q) else 1e6
        n[t.index] = [len(v) - 1 for v in cKDTree(xy).query_ball_point(xy, 30)]
    return C.assign(epi=e, lec=l, crowd=n)


def tcells(C, genes):
    keep = (C.type == "T") & (C.n >= PLAN["min_n"]) & (C.dist > 0) & (C.dist <= PLAN["far_um"])
    names, x = AN.expression(C, keep, genes)
    return C[keep].reset_index(drop=True).join(pd.DataFrame(np.asarray(x.todense()), columns=[f"g_{k}" for k in genes]))


def slopes(c, up, down, stratum):
    k = c[[f"g_{g}" for g in up]].sum(axis=1).to_numpy(float)
    n = k + c[[f"g_{g}" for g in down]].sum(axis=1).to_numpy(float)
    s = c[stratum].astype(str).agg("|".join, axis=1) if isinstance(stratum, list) else c[stratum]
    return pd.Series({d: AN.logit_slope(c.dist.to_numpy()[i] / 10, k[i], n[i], s.to_numpy()[i])[0] for d, i in c.groupby("donor").indices.items()})


def share(c, gene, stratum):
    """Slope of one gene among all transcripts of the cell."""
    k, n = c[f"g_{gene}"].to_numpy(float), c.n.to_numpy(float)
    s = c[stratum].astype(str).agg("|".join, axis=1)
    return pd.Series({d: AN.logit_slope(c.dist.to_numpy()[i] / 10, k[i], n[i], s.to_numpy()[i])[0] if k[i].sum() >= 20 else np.nan for d, i in c.groupby("donor").indices.items()})


def main(cohort):
    kept = pd.read_csv(OUT / "atlas/spill.tsv", sep="\t", index_col=0).kept
    up, down = ([g for g in PLAN["genes"][k] if kept[g]] for k in ("resident", "recirculating"))
    more = ["CD3E", "CD2", "CD5", "S1PR1", "FOXP3", "CTLA4", "CXCR3", "CCR4", "CCR8", "ITGB7", "RUNX3", "ITGA1", "ZNF683"]
    genes = up + down + more
    C, V, A = read(cohort)
    C = around(C)
    c = tcells(C, genes)
    c["epi_band"] = pd.cut(c.epi, [-1, 30, 60, 100, 200, 400, 1e9], labels=False)
    c["crowd_band"] = pd.cut(c.crowd, [-1, 1, 4, 9, 19, 1e9], labels=False)
    c["yield_band"] = pd.cut(c.n, [0, 60, 100, 200, 400, 1e9], labels=False)
    far = c[c.epi > 30]
    base = ["region", "epi_band"]
    q = {"as planned": slopes(c, up, down, "region"),
         "over 30 um from epithelium": slopes(far, up, down, "region"),
         "over 100 um from epithelium": slopes(c[c.epi > 100], up, down, "region"),
         "within bands of distance to epithelium": slopes(c, up, down, base),
         "same, and over 30 um from epithelium": slopes(far, up, down, base),
         "same, within bands of T cell crowding": slopes(far, up, down, base + ["crowd_band"]),
         "same, within bands of transcript yield": slopes(far, up, down, base + ["yield_band"]),
         "same, over 30 um from lymphatic cells": slopes(far[far.lec > 30], up, down, base),
         "same, first 10 um left out": slopes(far[far.dist > 10], up, down, base),
         "same, within one vessel": slopes(far, up, down, ["unit", "epi_band"])}
    if cohort == "atlas":
        lin = far.ann.astype(str)
        q["same, CD4 labels"] = slopes(far[lin.str.startswith(("Th", "Treg", "TRM_IL13"))], up, down, base)
        q["same, without naive and regulatory labels"] = slopes(far[~lin.str.contains("naive|Treg")], up, down, base)
        for k, st in PLAN["states"].items():
            q[f"same, state {k}"] = slopes(far[far.state.isin(st)], up, down, base)
    q |= {f"same, without {g}": slopes(far, [k for k in up if k != g], [k for k in down if k != g], base) for g in up + down}
    parts = []
    for n in range(REPEATS):
        m = tcells(around(read(cohort, f"moved{n}")[0]), up + down)
        parts.append(m.assign(region=f"{n}:" + m.region))
    m = pd.concat(parts, ignore_index=True)
    m["epi_band"] = pd.cut(m.epi, [-1, 30, 60, 100, 200, 400, 1e9], labels=False)
    q["moved outlines, over 30 um from epithelium"] = slopes(m[m.epi > 30], up, down, base)
    main_ = "same, and over 30 um from epithelium"
    q["walls - moved outlines"] = q[main_] - q["moved outlines, over 30 um from epithelium"]
    b = tcells(around(read(cohort, "centers")[0]), up + down)
    b["epi_band"] = pd.cut(b.epi, [-1, 30, 60, 100, 200, 400, 1e9], labels=False)
    q["centers, not walls, over 30 um from epithelium"] = slopes(b[b.epi > 30], up, down, base)
    q |= {f"gene {g}": share(far, g, base) for g in genes}
    s = {k: AN.summarize(v) for k, v in q.items()}
    band = pd.cut(far.dist, [0, 5, 10, 15, 20, 30, 40, 50, 60])
    k, n = far[[f"g_{g}" for g in up]].sum(axis=1), far[[f"g_{g}" for g in up + down]].sum(axis=1)
    t = pd.DataFrame(dict(donor=far.donor, band=band.astype(str), k=k, n=n)).groupby(["donor", "band"]).sum().reset_index()
    t.to_csv(OUT / cohort / "followup_q4_bands.tsv", sep="\t", index=False)
    pd.DataFrame(q).rename_axis("donor").to_csv(OUT / cohort / "followup_q4.tsv", sep="\t", float_format="%.5g")
    (OUT / cohort / "followup_q4.json").write_text(json.dumps(dict(resident=up, recirculating=down, cells=len(c), cells_over_30um=len(far), rows=s), indent=1))
    for a, v in s.items():
        print(a.ljust(50), v.get("donors"), *(f"{v[z]:+.3f}" for z in ("mean", "lo", "hi") if z in v), f"{v.get('positive')} up  p {v.get('p', 1):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    main(sys.argv[1])
