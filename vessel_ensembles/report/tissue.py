"""One tissue window for the page: outlines and cells around a muscular vein.   python -m vessel_ensembles.report.tissue

Rule for the window: among atlas muscular veins with at least three other venous outlines within 400 um, the vein whose CDH23 rate is the median of
those veins. The window is 700 um wide and centered on it. An illustration, not evidence. A first rule (five veins and a muscular artery) left one vein, which had no CDH23.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from vessel_biology.data import CACHE as VB

from ..av import CUT, lineage, reference
from ..load import genes, matrix, regions, table, table_size
from ..private import OUT

HALF, UM = 350, .5
SHOW = ["CDH23", "CYP1B1", "SELE", "CXCL10", "ACTA2"]


def typed(b, k, w, own, d):
    c, o = table("atlas", b, k), table("atlas", b, k, "vessels")
    e = c[(c.unit != "") & (c.n >= 30) & (c.type == "BEC") & (c.dist <= 3)]
    y = matrix(b, e.row.to_numpy())
    cd = pd.Series(np.asarray(y[:, d.index.get_loc("CDH23")].todense()).ravel(), e.index).groupby(e.unit).sum()
    y = y[:, own]
    q = pd.Series(y @ w[own] - np.asarray(y.sum(1)).ravel() * np.log((d.art[own].sum() + 1e-9) / (d.ven[own].sum() + 1e-9)), e.index).groupby(e.unit).agg(["sum", "size"])
    u = o.drop_duplicates("unit").set_index("unit").join(q)
    m = c[(c.type == "SMC") & (c.unit != "") & (c.n >= 30)]
    u["wrap"] = m[m.dist <= 10].groupby("unit").size().reindex(u.index).fillna(0)
    u["cdh23"], u["n"] = cd.reindex(u.index).fillna(0), e.groupby("unit").n.sum().reindex(u.index)
    known = u["size"] >= 3
    u["kind"] = np.select([known & (u["sum"] <= -CUT) & (u.wrap >= 3), known & (u["sum"] >= CUT) & (u.wrap >= 3), known & (u["sum"] <= -CUT), known & (u["sum"] >= CUT)], ["muscular vein", "muscular artery", "other vein", "other artery"], "not typed")
    return c, u


def one(job):
    b, k, w, own, d = job
    _, u = typed(b, k, w, own, d)
    out = []
    for i, v in u[u.kind == "muscular vein"].iterrows():
        near = u[(u.sid == v.sid) & (np.hypot(u.x - v.x, u.y - v.y) < 400)].kind
        if (near == "other vein").sum() >= 3 and max(v.width, v.length) < 500:
            out.append((b, k, i, v.cdh23 / v.n))
    return out


def main():
    with ProcessPoolExecutor(6) as ex:
        d, w, own = reference(ex)
        r = sum(ex.map(one, [(*j, w, own, d) for j in sorted(regions("atlas"), key=lambda j: -table_size("atlas", *j))]), [])
    r = sorted(r, key=lambda q: (q[3], q[2]))
    b, k, unit, rate = r[len(r) // 2]
    c, u = typed(b, k, w, own, d)
    v = u.loc[unit]
    x0, y0 = v.x - HALF, v.y - HALF
    c = c[(c.x > x0) & (c.x < x0 + 2 * HALF) & (c.y > y0) & (c.y < y0 + 2 * HALF) & (c.n >= 30)]
    x = matrix(b, c.row.to_numpy())[:, d.index.get_indexer(SHOW)].toarray()
    with np.load(VB / "maps" / f"{b}.{k}.npz") as z:
        i0, j0 = max(int(y0 / UM), 0), max(int(x0 / UM), 0)
        inst = z["instance"][i0:i0 + int(2 * HALF / UM), j0:j0 + int(2 * HALF / UM)]
    outlines = []
    ids = u.assign(name=u.index).set_index("vessel")
    for q in np.unique(inst[inst > 0]):
        if q in ids.index:
            for p in cv2.findContours((inst == q).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                p = cv2.approxPolyDP(p, 1.5, True)[:, 0] * UM
                if len(p) > 2:
                    g = ids.loc[q]
                    outlines.append(dict(kind=g.kind, xy=np.round(p + [j0 * UM - x0, i0 * UM - y0], 1).tolist(), cdh23=int(g.cdh23), rate=None if not g.n > 0 else round(1e4 * g.cdh23 / g.n, 2), width=round(float(g.width))))
    t = lineage(c.type.astype(str))
    out = dict(donor=str(c.donor.iloc[0]), region=b, unit=unit, candidates=len(r), rate=1e4 * rate, size=2 * HALF, outlines=outlines, genes=SHOW,
               cells=dict(x=(c.x - x0).round(1).tolist(), y=(c.y - y0).round(1).tolist(), type=t.tolist(), n=c.n.astype(int).tolist(), counts=x.astype(int).T.tolist()))
    (OUT / "atlas/window.json").write_text(json.dumps(out, separators=(",", ":")))
    print(out["donor"], unit, "candidates", len(r), "cells", len(c), "outlines", pd.Series([q["kind"] for q in outlines]).value_counts().to_dict(), "rate", round(out["rate"], 1), t.value_counts().to_dict())


if __name__ == "__main__":
    main()
