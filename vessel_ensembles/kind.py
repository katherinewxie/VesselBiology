"""What are the outlines that carry the SULF1, CYP1B1, CDH23, NDRG4, ITGA3 module?   python -m vessel_ensembles.kind atlas [workers]"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .load import genes, matrix, regions, table, table_size
from .private import CACHE, OUT

MODULE = ["SULF1", "CYP1B1", "CDH23", "NDRG4", "ITGA3"]


def one(job):
    cohort, b, k = job
    c, v = table(cohort, b, k), table(cohort, b, k, "vessels")
    if c is None:
        return None
    e = c[(c.type == "BEC") & (c.unit != "") & (c.dist <= 3) & (c.n >= 30)].reset_index(drop=True)
    x = matrix(b, e.row.to_numpy())
    m = pd.DataFrame(x[:, genes().get_indexer(MODULE)].todense(), columns=MODULE).assign(unit=e.unit, n=e.n, cells=1, art=e.ann.eq("VE1_Art"), cap=e.ann.eq("VE4_Cap"), ven=e.ann.str.startswith("VE3"))
    u = m.groupby("unit").sum()
    near = c[(c.unit != "") & (c.dist <= 30)].groupby(["unit", "type"]).size().unstack(fill_value=0)
    v = v.set_index("unit")[["donor", "state", "disease", "region", "width", "length", "area", "lumen", "depth"]]
    return u.join(v, how="inner").join(near.reindex(columns=["SMC", "Pericyte", "T", "Mac", "Sweat", "Schwann", "Adipocyte", "KC_adnexal", "Mast", "F3"], fill_value=0))


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as ex:
        u = pd.concat([r for r in ex.map(one, [(sys.argv[1], *j) for j in sorted(regions(sys.argv[1]), key=lambda j: -table_size(sys.argv[1], *j))]) if r is not None])
    u.to_parquet(CACHE / sys.argv[1] / "kind.parquet")
    u = u[u.cells >= 3]
    print(len(u), "outlines with 3 or more endothelial cells")
    for g in ("CDH23", "SULF1", "CYP1B1", "NDRG4", "ITGA3"):
        r = 1e4 * u[g] / u.n
        top = (u[g] >= 5) & (r > 5 * 1e4 * u[g].sum() / u.n.sum())
        t = u[top]
        print(f"\n{g}: {top.sum()} strong outlines, {t.donor.nunique()} donors {t.donor.value_counts().head(6).to_dict()}, share of all its transcripts {t[g].sum() / u[g].sum():.2f}")
        d = lambda q: dict(cells=q.cells.median(), width=round(q.width.median(), 1), length=round(q.length.median(), 1), depth=round(q.depth.median()), art=round((q.art / q.cells).mean(), 2), ven=round((q.ven / q.cells).mean(), 2), cap=round((q.cap / q.cells).mean(), 2), **{k: round((q[k] / q.length).mean() * 100, 1) for k in ("SMC", "Pericyte", "T", "Mac", "Sweat", "Schwann", "Adipocyte", "KC_adnexal", "Mast", "F3")})
        print(pd.DataFrame({"strong": d(t), "other": d(u[~top])}).T.to_string())
        print("  other module genes, ratio strong/other:", {q: round((t[q].sum() / t.n.sum()) / (u[~top][q].sum() / u[~top].n.sum()), 1) for q in MODULE if q != g})
