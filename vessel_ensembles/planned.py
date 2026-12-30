"""The two remaining screens of PLAN.md, atlas only.   python -m vessel_ensembles.planned gaps|lesion [workers]

gaps    Macrophages and T cells on 25 um wall arcs that carry a pericyte, against the arcs of the same vessel that do not (circular shifts), and outlines moved elsewhere
lesion  Immune cells per um beside venous against arterial outlines, and interferon and adhesion genes in their endothelium: lesional minus non-lesional skin of the same donor
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .av import CUT, reference
from .load import matrix, regions, table, table_size
from .private import OUT, PROGRAMS
from .summary import describe

IMMUNE = ["T", "Mac", "DC", "Mast"]
CALM = ["NL", "NL_res", "Never"]


def gaps():
    from vessel_biology import analyze as AN
    from vessel_biology import controls as CO
    out = {}
    for name in (None, "moved0"):
        C, V, A = CO.read("atlas", name)
        for t in ("Mac", "T"):
            r = CO.by_donor(AN.on_arcs(C, V, A, "Pericyte", target=t))
            for k in ("log2_length", "log2_cells"):
                x = r[k].where(r.t_cells >= CO.PLAN["min_t_cells"])
                out[f"{t}|{'moved' if name else 'walls'}|{k}"] = describe(x)
    return out


def one(job):
    b, k, w, own, d = job
    c, o = table("atlas", b, k), table("atlas", b, k, "vessels")
    c = c[(c.unit != "") & (c.n >= 30) & c.donor.notna()].reset_index(drop=True)
    e = c[(c.type == "BEC") & (c.dist <= 3)].reset_index(drop=True)
    x = matrix(b, e.row.to_numpy())
    y = x[:, own]
    llr = pd.Series(y @ w[own] - np.asarray(y.sum(1)).ravel() * np.log((d.art[own].sum() + 1e-9) / (d.ven[own].sum() + 1e-9))).groupby(e.unit).agg(["sum", "size"])
    u = o.drop_duplicates("unit").set_index("unit").join(llr, how="inner")
    u = u[u["size"] >= 2]
    u["side"] = np.where(u["sum"] >= CUT, "artery", np.where(u["sum"] <= -CUT, "vein", "neither"))
    n = c[(c.dist > 0) & (c.dist <= 30) & c.type.isin(IMMUNE)].groupby(["unit", "type"]).size().unstack(fill_value=0)
    u = u.join(n.reindex(columns=IMMUNE, fill_value=0)).fillna({q: 0 for q in IMMUNE})
    for q in ("interferon", "adhesion"):
        u[q] = pd.Series(np.asarray(x[:, d.index.get_indexer(PROGRAMS[q])].sum(1)).ravel()).groupby(e.unit).sum()
    u["n"] = e.groupby("unit").n.sum()
    return u[["donor", "state", "side", "contour", "n", *IMMUNE, "interferon", "adhesion"]] if "donor" in u else u


def lesion(workers):
    with ProcessPoolExecutor(workers) as ex:
        d, w, own = reference(ex)
        u = pd.concat(ex.map(one, [(*j, w, own, d) for j in sorted(regions("atlas"), key=lambda j: -table_size("atlas", *j))]))
    u["skin"] = np.where(u.state == "L", "lesion", np.where(u.state.isin(CALM), "calm", ""))
    out = {}
    g = u[u.skin != ""].groupby(["donor", "skin", "side"])[["contour", "n", *IMMUNE, "interferon", "adhesion"]].sum()
    for q in [*IMMUNE, "interferon", "adhesion"]:
        r = np.log2((g[q] + .5) / g["n" if q in PROGRAMS else "contour"]).unstack(["skin", "side"]).dropna()
        for s in ("vein", "artery"):
            out[f"{q}|{s}|lesion-calm"] = describe(r["lesion"][s] - r["calm"][s])
        out[f"{q}|vein-artery|lesion-calm"] = describe((r["lesion"]["vein"] - r["lesion"]["artery"]) - (r["calm"]["vein"] - r["calm"]["artery"]))
    return out


if __name__ == "__main__":
    how = sys.argv[1]
    S = gaps() if how == "gaps" else lesion(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    (OUT / "atlas" / f"planned_{how}.json").write_text(json.dumps(S, indent=1))
    for k, q in S.items():
        print(f"{k:42s}", f"{q['mean']:+.2f} ({q['lo']:+.2f},{q['hi']:+.2f}) {q['positive']}/{q['donors']} p {q['p']:.2g}" if "mean" in q else q)
