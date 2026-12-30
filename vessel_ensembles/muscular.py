"""Endothelium of muscle-wrapped veins against other venous outlines of the same section and depth.   python -m vessel_ensembles.muscular atlas|ssc|scle [workers]

Venous outline: arterial-venous score of its own endothelial cells at -6 or less (av.py), three or more endothelial cells.
Muscular: three or more smooth muscle cells with a center inside the outline or within 10 um. Bare: none within 30 um.
Genes: endothelial rate at least twice that of smooth muscle and pericytes, so that muscle RNA cannot raise them.
Strata: section and depth band 0-400, 400-1000, 1000-2000, over 2000 um."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from .av import CUT, ratio, reference
from .load import genes, matrix, regions, table, table_size
from .private import CACHE, OUT
from .summary import describe, flips

BANDS = [-1, 400, 1000, 2000, 1e9]


def one(job):
    cohort, b, k, w, own, d = job
    c, v = table(cohort, b, k), table(cohort, b, k, "vessels")
    if c is None:
        return None
    c = c[(c.unit != "") & (c.n >= 30) & c.donor.notna()].reset_index(drop=True)
    e = c[(c.type == "BEC") & (c.dist <= 3)].reset_index(drop=True)
    x = matrix(b, e.row.to_numpy())
    y = x[:, own]
    llr = pd.Series(y @ w[own] - np.asarray(y.sum(1)).ravel() * np.log((d.art[own].sum() + 1e-9) / (d.ven[own].sum() + 1e-9))).groupby(e.unit).agg(["sum", "size"])
    u = v.set_index("unit").join(llr, how="inner")
    m = c[c.type == "SMC"]
    u["wrap"], u["any"] = (m[m.dist <= r].groupby("unit").size().reindex(u.index).fillna(0) for r in (10, 30))
    t = c[(c.dist > 0) & (c.dist <= 15)].groupby(["unit", "type"]).size().unstack(fill_value=0).reindex(index=u.index, columns=["T", "Mac", "DC", "Mast", "F3"], fill_value=0)
    u = u.join(t)
    u = u[(u["size"] >= 3) & (u["sum"] <= -CUT) & ((u.wrap >= 3) | (u["any"] == 0))]
    u["side"] = np.where(u.wrap >= 3, 1, -1)
    u["s"] = u.sid.astype(str) + "|" + pd.cut(u.depth.fillna(1e6), BANDS, labels=False).astype(str)
    i = e.unit.isin(u.index).to_numpy()
    q = e.loc[i, ["unit", "donor", "region", "n"]].join(u[["side", "s"]], on="unit")
    return q, x[i], u[["donor", "region", "side", "s", "width", "length", "contour", "area", "depth", "size", "wrap", "T", "Mac", "DC", "Mast", "F3"]]


def main(cohort, workers):
    with ProcessPoolExecutor(workers) as ex:
        d, w, own = reference(ex)
        r = [z for z in ex.map(one, [(cohort, *j, w, own, d) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]) if z is not None]
    q, x, u = pd.concat([z[0] for z in r], ignore_index=True), sparse.vstack([z[1] for z in r]).tocsr(), pd.concat([z[2] for z in r])
    u.to_parquet(CACHE / cohort / "muscular.parquet")
    print(cohort, "muscular", (u.side > 0).sum(), "bare", (u.side < 0).sum(), "| medians", u.groupby("side")[["width", "length", "depth", "size"]].median().round(0).to_dict("index"))
    clean = (d.BEC >= 2 * d[["SMC", "Pericyte"]].max(axis=1)).to_numpy()
    n, side, U, I, M = q.n.to_numpy(float), q.side.to_numpy(), {}, {}, {}
    for o, i in q.groupby("donor").indices.items():
        s = pd.factorize(q.s.to_numpy()[i])[0]
        U[o], I[o] = ratio(x[i], n[i], side[i], s)
        both = pd.DataFrame(dict(s=s, m=side[i] > 0, u=q.unit.to_numpy()[i])).drop_duplicates("u").groupby("s").m.agg(["sum", "size"])
        M[o] = int(both["sum"][(both["sum"] > 0) & (both["sum"] < both["size"])].sum())  # muscular outlines with a matched bare one
    keep = [o for o in U if M[o] >= 2]
    print("matched muscular outlines by donor", M)
    g = pd.DataFrame({o: np.where(I[o] >= 1, U[o] / np.maximum(I[o], 1e-9), np.nan) for o in keep}, index=d.index)
    g = g[clean & (g.notna().sum(1) >= max(5, int(np.ceil(.5 * len(keep)))))]
    U_, I_ = sum(U[o] for o in keep), sum(I[o] for o in keep)
    t = pd.DataFrame(dict(donors=g.notna().sum(1), log_ratio=pd.Series(U_ / np.maximum(I_, 1e-9), d.index)[g.index], positive=(g > 0).sum(1), p=flips(g), bec=1e4 * d.BEC[g.index], smc=1e4 * d.SMC[g.index])).sort_values("p")
    t["q"] = np.minimum(np.minimum.accumulate((t.p * len(t) / np.arange(1, len(t) + 1)).to_numpy()[::-1])[::-1], 1)
    t.to_csv(OUT / cohort / "muscular.tsv", sep="\t", index_label="gene", float_format="%.5g")
    g.to_csv(CACHE / cohort / "muscular_donors.tsv.gz", sep="\t", index_label="gene", float_format="%.5g")
    f = lambda z: ", ".join(f"{i} {r.log_ratio:+.2f} ({int(r.positive)}/{int(r.donors)}, q {r.q:.1g})" for i, r in z.iterrows())
    print(len(t), "genes, q<0.05:", int((t.q < .05).sum()), "\n up:", f(t[t.log_ratio > 0].head(30)), "\n down:", f(t[t.log_ratio < 0].head(30)))
    print(" named:", f(t.reindex([z for z in ("CDH23", "CYP1B1", "SULF1", "SELE", "SELP", "ICAM1", "VCAM1", "CCL14", "PLVAP") if z in t.index])))
    im = {}  # immune cells per 100 um of contour, log2 ratio muscular to bare inside strata
    for k in ("T", "Mac", "DC", "Mast", "F3"):
        z = {}
        for o, h in u.groupby("donor"):
            a, c_ = ((h[k] * (h.side == s_)).groupby(h.s).sum() for s_ in (1, -1))
            L1, L0 = ((h.contour * (h.side == s_)).groupby(h.s).sum() for s_ in (1, -1))
            W = L1 + L0
            top, low = (a * L0 / W).sum(), (c_ * L1 / W).sum()
            if o in keep:
                z[o] = np.log2((top + .5) / (low + .5))
        im[k] = describe(z)
        print("  ", k, "beside muscular against bare veins", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in im[k].items() if a in ("donors", "mean", "lo", "hi", "positive", "p")})
    (OUT / cohort / "muscular.json").write_text(json.dumps(dict(outlines=u.side.value_counts().to_dict(), matched=M, immune=im), indent=1, default=int))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
