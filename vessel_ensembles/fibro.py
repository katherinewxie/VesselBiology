"""Attack on the fibroblast lead: does RNA from vessel cells, distance, or fibroblast labels explain it?   python -m vessel_ensembles.fibro atlas [workers]

Every variant repeats the donor-left-out score of av.py for F3 (and the other subsets) with a stricter gene set or a stricter choice of cells.
strict3   genes at least 3 times higher in fibroblasts than in any endothelial, mural, muscle or Schwann cell
strict10  the same, 10 times
apart     strict3, only cells with no endothelial, mural or muscle cell center within 12 um
outer     strict3, 10 to 30 um from the wall
deep      strict3, over 150 um from the epidermis
inner     strict3, distance to the wall in 5 um steps added to the stratum
swap      strict3, artery and vein labels shuffled among vessels of a stratum (expected 0)
"""
import json
import sys

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree

from .av import auc, load, ratio
from .load import regions, table
from .private import CACHE, FIB, OUT
from .summary import describe, flips


def crowd(job):
    """Distance of every fibroblast to the nearest vessel cell center."""
    cohort, b, k = job
    c = table(cohort, b, k)
    v = c[c.type.isin(["BEC", "Pericyte", "SMC"])][["x", "y"]].to_numpy()
    f = c[c.type.isin(FIB) & (c.unit != "") & (c.dist > 0) & (c.dist <= 30) & (c.n >= 30)]
    return pd.DataFrame(dict(region=f.region, unit=f.unit, dist=f.dist, n=f.n, vessel_cell=cKDTree(v).query(f[["x", "y"]])[0] if len(v) and len(f) else np.nan))


def score(q, y, clean, s):
    n, side, U, I, A = q.n.to_numpy(float), q.side.to_numpy(), {}, {}, {}
    groups = q.reset_index(drop=True).groupby("donor").indices
    for o, i in groups.items():
        if (side[i] > 0).sum() >= 10 and (side[i] < 0).sum() >= 10:
            U[o], I[o] = ratio(y[i], n[i], side[i], pd.factorize(s[i])[0])
    for o in U:
        u, v = sum(U[z] for z in U if z != o), sum(I[z] for z in U if z != o)
        i = groups[o]
        A[o] = auc(np.asarray(y[i] @ (u / (v + 10) * clean)).ravel() / n[i], side[i], s[i]) - .5
    return A, U, I


def main(cohort, workers):
    d, c, x, _ = load(cohort, workers)
    with ProcessPoolExecutor(workers) as ex:
        near = pd.concat(ex.map(crowd, [(cohort, *j) for j in regions(cohort)]), ignore_index=True)
    c = c.reset_index(names="at").merge(near.drop_duplicates(["unit", "dist", "n"]), on=["region", "unit", "dist", "n"], how="left").sort_values("at")
    vessel = d[["BEC", "Pericyte", "SMC", "Schwann"]].max(axis=1)
    g3, g10 = (d.Fib >= 3 * vessel).to_numpy(), (d.Fib >= 10 * vessel).to_numpy()
    rng, S = np.random.default_rng(23917), {}
    for kind in ("F3", "F1", "F2"):
        k = (c.type == kind).to_numpy()
        for name, cl, use, extra in (("strict3", g3, None, None), ("strict10", g10, None, None), ("apart", g3, c.vessel_cell > 12, None), ("outer", g3, c.dist > 10, None),
                                     ("deep", g3, ~(c.epidermis < 150), None), ("inner", g3, None, (c.dist // 5)), ("swap", g3, None, None)):
            m = k & (use.to_numpy() if use is not None else True)
            q, y = c[m].copy(), x[m]
            s = q.s.to_numpy()
            if extra is not None:
                s = pd.factorize(q.s.astype(str) + "|" + extra[m].astype(str))[0]
            if name == "swap":
                v = q.drop_duplicates("unit")[["unit", "s", "side"]]
                v["new"] = v.groupby("s").side.transform(lambda z: rng.permutation(z.to_numpy()))
                q["side"] = q.unit.map(v.set_index("unit").new)
            A, U, I = score(q, y, cl, s)
            S[f"{kind} {name}"] = describe(A) | dict(genes=int(cl.sum()), cells=int(m.sum()))
            h = S[f"{kind} {name}"]
            print(f"{kind} {name:9s} genes {h['genes']:5d} cells {h['cells']:6d} AUC-0.5 {h.get('mean', np.nan):+.3f} ({h.get('lo', np.nan):+.3f},{h.get('hi', np.nan):+.3f}) {h.get('positive')}/{h['donors']} p={h.get('p', np.nan):.2g}", flush=True)
            if name == "strict3":
                g = pd.DataFrame({o: np.where(I[o] >= 1.5, U[o] / np.maximum(I[o], 1e-9), np.nan) for o in U}, index=d.index)
                g = g[cl & (g.notna().sum(1) >= max(5, int(np.ceil(.5 * len(U)))))]
                t = pd.DataFrame(dict(donors=g.notna().sum(1), log_ratio=pd.Series(sum(U.values()) / np.maximum(sum(I.values()), 1e-9), d.index)[g.index], positive=(g > 0).sum(1), p=flips(g))).sort_values("p")
                t["q"] = np.minimum(np.minimum.accumulate((t.p * len(t) / np.arange(1, len(t) + 1)).to_numpy()[::-1])[::-1], 1)
                t.to_csv(OUT / cohort / f"fibro_{kind}.tsv", sep="\t", index_label="gene", float_format="%.5g")
                print("   ", len(t), "genes:", ", ".join(f"{i} {r.log_ratio:+.2f} ({int(r.positive)}/{int(r.donors)}, q {r.q:.2f})" for i, r in t.head(24).iterrows()), flush=True)
    (OUT / cohort / "fibro.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
