"""Is the T cell share beside wider vessels more than geometry? Added after both cohorts were seen: exploratory in both.

python -m vessel_biology.width     writes outputs/vessel_biology/width.json

Slopes: log2 change per doubling of outline width of cells within 15 um per um of wall, within region and depth, as in Q2 (venular outlines in the atlas).
A difference of two slopes is the change in the ratio of the two cell types. Ring geometry cancels in it.
"""
import json

import numpy as np
import pandas as pd

from . import analyze as AN
from .controls import REPEATS, read
from .data import OUT

PLAN = AN.PLAN
FIB = ["F1", "F2", "F2/3", "F3", "Fib_other"]


def slopes(C, V, cohort, venular=True):
    v = AN.with_t(C, V)
    if cohort == "atlas" and venular:
        e = C[(C.type == "BEC") & (C.dist <= 0) & (C.unit != "")]
        v = v[v.unit.map(e.ann.isin(PLAN["venular"]).groupby(e.unit).mean()) > .5]
    o = C[(C.unit != "") & (C.dist > 0) & (C.dist <= PLAN["near_um"]) & (C.n >= PLAN["min_n"])]
    q = {}
    for n, k in (("T", ["T"]), ("Mac", ["Mac"]), ("DC", ["DC"]), ("fibroblasts", FIB), ("pericytes", ["Pericyte", "SMC"]), ("all but T and vessel cells", None)):
        i = ~o.type.isin(["T", "BEC", "low", "Pericyte", "SMC"]) if k is None else o.type.isin(k)
        w = v.assign(T=v.unit.map(o[i].groupby("unit").size()).fillna(0))
        q[n] = pd.Series({d: AN.rate_slope(g) if g["T"].sum() >= PLAN["min_t_cells"] else np.nan for d, g in w.groupby("donor")})
    return q | {f"T - {n}": q["T"] - q[n] for n in list(q) if n != "T"}


out = {}
for cohort in ("atlas", "ssc"):
    C, V, A = read(cohort)
    sets = {"walls": slopes(C, V, cohort), "short vessels left out": slopes(C, V[V.arcs >= PLAN["min_arcs"]], cohort), "compact outlines": slopes(C, V[V.length < 3 * V.width], cohort), "T-rich quarter of vessels left out": None}
    t = AN.with_t(C, V)
    rate = t["T"] / t.contour
    sets["T-rich quarter of vessels left out"] = slopes(C, V[(rate <= rate.groupby(t.region).transform(lambda x: x.quantile(.75))).to_numpy()], cohort)
    m = [read(cohort, f"moved{n}") for n in range(REPEATS)]
    mc, mv = (pd.concat([q[i].assign(unit=lambda d: np.where(d.unit == "", "", f"{n}:" + d.unit), region=lambda d: f"{n}:" + d.region) for n, q in enumerate(m)], ignore_index=True) for i in (0, 1))
    sets["moved outlines"] = slopes(mc, mv, cohort, venular=False)
    out[cohort] = {k: {n: AN.summarize(x) for n, x in q.items()} for k, q in sets.items()}
    for n in ("T - all but T and vessel cells", "T - fibroblasts", "T - Mac"):
        out[cohort].setdefault("walls - moved outlines", {})[n] = AN.summarize(sets["short vessels left out"][n] - sets["moved outlines"][n])
    for k, q in out[cohort].items():
        for n, v in q.items():
            if "T - " in n or n == "T":
                print(cohort.ljust(6), k.ljust(36), n.ljust(32), v.get("donors"), *(f"{v[z]:+.3f}" for z in ("mean", "lo", "hi") if z in v), f"{v.get('positive')} up  p {v.get('p', 1):.4f}", flush=True)
(OUT / "width.json").write_text(json.dumps(out, indent=1))
