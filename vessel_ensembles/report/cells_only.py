"""Claims B and C without any drawn outline (atlas).   python -m vessel_ensembles.report.cells_only

Venous endothelial cells by the atlas label. Muscular: three or more smooth muscle centers within 25 um. Bare: none within 50 um.
Same section and depth band. Same genes and random sets as claims.py. Run after the freeze: it can weaken the claims, not change them."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from ..av import ratio, reference
from ..claims import PROGRAM, one_sided, score, sets_like
from ..load import matrix, regions, table, table_size
from ..muscular import BANDS
from ..private import OUT
from ..summary import describe


def one(job):
    b, k = job
    c = table("atlas", b, k)
    c = c[(c.n >= 30) & c.donor.notna()]
    e, m = c[(c.type == "BEC") & c.ann.isin(["VE3_Ven", "VE3_Ven_APLN+"])], c[c.type == "SMC"]
    if not len(e) or not len(m):
        return None
    t, xy = cKDTree(m[["x", "y"]]), e[["x", "y"]].to_numpy()
    near, far = (t.query_ball_point(xy, r, return_length=True) for r in (25, 50))
    side = np.where(near >= 3, 1, np.where(far == 0, -1, 0))
    e = e.assign(side=side, s=f"{b}.{k}|" + e.sid.astype(str) + "|" + pd.cut(e.epidermis.fillna(1e6), BANDS, labels=False).astype(str))
    e = e[e.side != 0]
    return e[["donor", "n", "side", "s"]], matrix(b, e.row.to_numpy())


def main():
    with ProcessPoolExecutor(6) as ex:
        d, _, _ = reference(ex)
        r = [z for z in ex.map(one, sorted(regions("atlas"), key=lambda j: -table_size("atlas", *j))) if z is not None and len(z[0])]
    c, x = pd.concat([z[0] for z in r], ignore_index=True), sparse.vstack([z[1] for z in r]).tocsr()
    me, sets, cd = d.index.get_indexer(PROGRAM), [d.index.get_indexer(s) for s in sets_like(d)], d.index.get_loc("CDH23")
    B, C = {}, {}
    for o, i in c.groupby("donor").indices.items():
        q = c.iloc[i]
        g = q.groupby("s").side.agg(["min", "max"])
        if not ((g["min"] < 0) & (g["max"] > 0)).any():
            continue
        U, I = ratio(x[i], q.n.to_numpy(float), q.side.to_numpy(), pd.factorize(q.s)[0])
        B[o] = score(U, I, me) - float(np.nanmedian([score(U, I, s) for s in sets]))
        if I[cd] > 0:
            C[o] = U[cd] / I[cd]
    S = dict(cells=dict(muscular=int((c.side > 0).sum()), bare=int((c.side < 0).sum())), B=describe(B), C=describe(C), p=dict(B=one_sided(B.values()), C=one_sided(C.values())))
    (OUT / "atlas/cells_only.json").write_text(json.dumps(S, indent=1))
    print(S["cells"], S["p"], *(f"{k} {S[k]['mean']:+.2f} ({S[k]['lo']:+.2f},{S[k]['hi']:+.2f}) {S[k]['positive']}/{S[k]['donors']}" for k in "BC"))


if __name__ == "__main__":
    main()
