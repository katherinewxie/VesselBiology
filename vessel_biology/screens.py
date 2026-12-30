"""Secondary, genome-wide and strictly within vessels.   python -m vessel_biology.screens atlas|ssc

ec_t      endothelial cells inside an outline: next to an arc with a T cell against the rest of the same vessel
t_mac     T cells outside the wall: on arcs with a macrophage against other arcs of the same vessel
mac_t     macrophages outside the wall: on arcs with a T cell against other arcs of the same vessel
Genes whose rate is higher in the neighboring cell type than in the measured one are flagged as possible spill.
"""
import json
import sys

import numpy as np
import pandas as pd

from .analyze import OUT, PLAN, expression, load, on_arcs, screen, within_vessel


def flags(C, V, A):
    a = on_arcs(C, V, A, "Mac")
    key = pd.MultiIndex.from_arrays([C.unit, C.arc])
    has = lambda k: key.isin(pd.MultiIndex.from_frame(a[a[k] > 0][["unit", "arc"]]))
    ok = key.isin(pd.MultiIndex.from_frame(a[["unit", "arc"]]))
    out = (C.dist > 0) & (C.dist <= PLAN["near_um"]) & (C.n >= PLAN["min_n"]) & ok
    return dict(ec_t=((C.type == "BEC") & (C.unit != "") & (C.dist <= 0) & ok, pd.Series(has("T"), index=C.index), "T"),
                t_mac=((C.type == "T") & out, pd.Series(has("partner"), index=C.index), "Mac"),
                mac_t=((C.type == "Mac") & out, pd.Series(has("T"), index=C.index), "T"))


def rates(C, types):
    r = {}
    for k in types:
        i = (C.type == k) & (C.n >= PLAN["min_n"])
        if i.sum() > 20000:
            i = i & C.index.isin(C.index[i][np.random.default_rng(PLAN["seed"]).choice(i.sum(), 20000, replace=False)])
        names, x = expression(C, i)
        r[k] = pd.Series(1e4 * np.asarray(x.sum(0)).ravel() / x.sum(), index=names)
    return r


def main(cohort):
    C, V, A = load(cohort)
    C["dist"] = C.dist.astype(float)
    dst, info = OUT / cohort, {}
    rate = rates(C, ("BEC", "T", "Mac"))
    for k, (keep, near, other) in flags(C, V, A).items():
        m, cells = within_vessel(C, keep, near)
        r = screen(m, 6)
        own = {"ec_t": "BEC", "t_mac": "T", "mac_t": "Mac"}[k]
        r["rate"], r["rate_neighbor"] = r.gene.map(rate[own]), r.gene.map(rate[other])
        r["spill"] = r.rate_neighbor > r.rate
        r.to_csv(dst / f"screen_{k}.tsv", sep="\t", index=False, float_format="%.5g")
        m.to_csv(dst / f"screen_{k}_donors.tsv.gz", sep="\t", float_format="%.4g")
        info[k] = dict(genes=len(r), donors=m.shape[1], cells=cells, below_005=int((r.q < .05).sum()))
        print(k, info[k]["genes"], "genes", info[k]["below_005"], "with q < 0.05")
        print(r[~r.spill].head(12).round(4).to_string(index=False))
    (dst / "screens.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "ssc" and not (OUT / "frozen_discovery.json").exists():
        raise SystemExit("The replication cohort opens only after the discovery results are frozen")
    main(sys.argv[1])
