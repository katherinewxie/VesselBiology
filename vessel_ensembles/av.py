"""Do cells beside a vessel carry its artery or vein identity? (E4 and the screen of neighbor genes)

python -m vessel_ensembles.av atlas|ssc|scle [workers]

A vessel is arterial or venous by the transcripts of its own endothelial cells alone: log likelihood ratio over endothelial genes learned from the
atlas labels, at least 6 either way, two or more cells. Neighbors lie 0 to 30 um outside. Comparisons are made inside section and depth band.
Genes with a higher rate in endothelial, mural, muscle or (for cells that are not fibroblasts) fibroblast cells are never used.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from vessel_biology.donor_stats import holm

from .load import genes, matrix, regions, table, table_size
from .pairs import strata
from .private import CACHE, FIB, OUT
from .summary import describe, flips

KINDS = {"Mac": ["Mac"], "DC": ["DC"], "T": ["T"], "Mast": ["Mast"], "Fib": FIB, "F1": ["F1"], "F2": ["F2"], "F3": ["F3"], "Mural": ["Pericyte", "SMC"], "Schwann": ["Schwann"]}
BASE = ["BEC", "Pericyte", "SMC", "Fib", "Mac", "DC", "T", "Mast", "Schwann", "KC", "LEC", "Sweat"]
CUT, REACH = 6.0, 30


def lineage(t):
    return t.where(~t.isin(FIB), "Fib")


def base(job):
    """Counts summed by cell type, and by endothelial label."""
    cohort, b, k = job
    c = table(cohort, b, k)
    c = c[(c.n >= 30) & c.donor.notna()]
    x, t = matrix(b, c.row.to_numpy()), lineage(c.type.astype(str)).to_numpy()
    r = {q: np.asarray(x[t == q].sum(0), float).ravel() for q in BASE}
    for q, a in (("art", ["VE1_Art"]), ("ven", ["VE3_Ven", "VE3_Ven_APLN+"])):
        r[q] = np.asarray(x[((t == "BEC") & c.ann.isin(a)).to_numpy()].sum(0), float).ravel()
    return r


def reference(ex):
    """Atlas rates by cell type and the arterial weight of endothelial genes."""
    p = CACHE / "atlas/base.parquet"
    if not p.exists():
        r = list(ex.map(base, [("atlas", *j) for j in regions("atlas")]))
        pd.DataFrame({q: (s := sum(t[q] for t in r)) / s.sum() for q in r[0]}, index=genes()).to_parquet(p)
    d = pd.read_parquet(p)
    own = (d.BEC >= d[[q for q in BASE if q != "BEC"]].max(axis=1)) & (d.BEC > 5e-5)
    return d, np.where(own, np.log((d.art + 1e-6) / (d.ven + 1e-6)), 0.0), own.to_numpy()


def one(job):
    cohort, b, k, w, own, d = job
    c = table(cohort, b, k)
    c = c[(c.unit != "") & (c.n >= 30) & c.donor.notna()].reset_index(drop=True)
    x, t = matrix(b, c.row.to_numpy()), c.type.astype(str)
    e = ((t == "BEC") & (c.dist <= 3)).to_numpy()
    y = x[e][:, own]
    base_ = np.log((d.art[own].sum() + 1e-9) / (d.ven[own].sum() + 1e-9))
    llr = pd.Series(y @ w[own] - np.asarray(y.sum(1)).ravel() * base_).groupby(c.unit[e].to_numpy()).agg(["sum", "size"])
    side = np.where(llr["size"] < 2, 0, np.where(llr["sum"] > CUT, 1, np.where(llr["sum"] < -CUT, -1, 0)))
    c["side"] = c.unit.map(pd.Series(side, llr.index)).fillna(0)
    m = ((c.side != 0) & (c.dist > 0) & (c.dist <= REACH) & (c.type != "BEC")).to_numpy()
    c["s"] = strata(c)
    ann = c[e & (c.side != 0)].groupby(["side", "ann"]).size() if "ann" in c else None
    q = c.loc[m, ["donor", "region", "state", "disease", "type", "side", "s", "dist", "n", "unit", "epidermis"]]
    return q, x[m], ann


def load(cohort, workers):
    with ProcessPoolExecutor(workers) as ex:
        d, w, own = reference(ex)
        jobs = sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))
        r = list(ex.map(one, [(cohort, *j, w, own, d) for j in jobs]))
    c, x = pd.concat([q[0] for q in r], ignore_index=True), sparse.vstack([q[1] for q in r]).tocsr()
    c["s"] = pd.factorize(c.region + "|" + c.s.astype(str))[0]
    return d, c, x, sum((q[2].to_frame("k") for q in r[1:]), r[0][2].to_frame("k")) if False else pd.concat([q[2] for q in r]).groupby(level=[0, 1]).sum()


def ratio(x, n, side, s):
    """Observed and expected counts beside arterial and venous vessels, expected from the stratum rate. One row per side."""
    S = sparse.csr_matrix((np.ones(len(n), np.float32), (s, np.arange(len(n)))), shape=(s.max() + 1, len(n)))
    N = np.bincount(s, n, s.max() + 1)
    na = np.bincount(s, n * (side > 0), s.max() + 1)
    y = np.asarray((S @ x).todense(), float)
    f = na / np.maximum(N, 1)
    Ea = (y * f[:, None]).sum(0)
    info = (y * (f * (1 - f))[:, None]).sum(0)
    Oa = np.asarray(x[side > 0].sum(0), float).ravel()
    return Oa - Ea, info


def auc(score, side, s):
    """Chance that a cell beside an artery scores above a cell beside a vein of the same stratum."""
    win = tot = 0.0
    for g in pd.Series(np.arange(len(s))).groupby(s).indices.values():
        a = side[g] > 0
        if a.any() and (~a).any():
            r = rankdata(score[g])
            win += r[a].sum() - a.sum() * (a.sum() + 1) / 2
            tot += a.sum() * (~a).sum()
    return win / tot if tot else np.nan


def main(cohort, workers):
    d, c, x, ann = load(cohort, workers)
    dst, S, W = OUT / cohort, {}, {}
    dst.mkdir(parents=True, exist_ok=True)
    print(cohort, "endothelial cells on typed vessels by atlas label:", ann.to_dict())
    saved = CACHE / "atlas/av_weights.parquet"
    fixed = pd.read_parquet(saved) if cohort != "atlas" else None  # weights of the atlas, never refitted
    for kind, types in KINDS.items():
        k = c.type.isin(types).to_numpy()
        q, y = c[k], x[k]
        lin = "Fib" if kind in ("Fib", "F1", "F2", "F3") else kind
        rate = d[["Pericyte", "SMC"]].max(axis=1) if kind == "Mural" else d[lin]
        other = [t for t in ("BEC", "Pericyte", "SMC", "Fib") if t != lin and not (kind == "Mural" and t in ("Pericyte", "SMC"))]
        clean = (rate >= d[other].max(axis=1)).to_numpy()
        n, side = q.n.to_numpy(float), q.side.to_numpy()
        U, I = {}, {}
        for o, i in q.reset_index(drop=True).groupby("donor").indices.items():
            if (side[i] > 0).sum() >= 10 and (side[i] < 0).sum() >= 10:
                U[o], I[o] = ratio(y[i], n[i], side[i], pd.factorize(q.s.to_numpy()[i])[0])
        if len(U) < 5:
            print(kind, "too few donors", len(U))
            continue
        A, dn = {}, q.donor.to_numpy()
        shrink = lambda u, i: u / (i + 10) * clean
        for o in U:
            w = fixed[kind].to_numpy() if fixed is not None else shrink(sum(U[z] for z in U if z != o), sum(I[z] for z in U if z != o))
            i = np.flatnonzero(dn == o)
            A[o] = auc(np.asarray(y[i] @ w).ravel() / n[i], side[i], q.s.to_numpy()[i]) - .5
        W[kind] = shrink(sum(U.values()), sum(I.values()))
        S[kind] = describe(A) | dict(arterial=int((side > 0).sum()), venous=int((side < 0).sum()))
        g = pd.DataFrame({o: np.where(I[o] >= 2, U[o] / np.maximum(I[o], 1e-9), np.nan) for o in U}, index=d.index)
        g = g[clean & (g.notna().sum(1) >= max(5, int(np.ceil(.6 * len(U)))))]
        t = pd.DataFrame(dict(donors=g.notna().sum(1), log_ratio=pd.Series(sum(U.values()) / np.maximum(sum(I.values()), 1e-9), d.index)[g.index], mean=g.mean(1), positive=(g > 0).sum(1), p=flips(g)))
        t = t.sort_values("p")
        t["q"] = np.minimum(np.minimum.accumulate((t.p * len(t) / np.arange(1, len(t) + 1)).to_numpy()[::-1])[::-1], 1)
        t.to_csv(dst / f"av_{kind}.tsv", sep="\t", index_label="gene", float_format="%.5g")
        g.to_csv(CACHE / cohort / f"av_{kind}_donors.tsv.gz", sep="\t", index_label="gene", float_format="%.5g")
        h, f = S[kind], t[t.q < .05]
        line = lambda z: ", ".join(f"{i} {r.log_ratio:+.2f}" for i, r in z.head(22).iterrows())
        print(f"{kind}: cells art {h['arterial']} ven {h['venous']} | AUC-0.5 {h['mean']:+.3f} ({h['lo']:+.3f},{h['hi']:+.3f}) {h['positive']}/{h['donors']} p={h['p']:.2g} | genes {len(t)} q<.05 {len(f)}\n   artery: {line(f[f['mean'] > 0])}\n   vein:   {line(f[f['mean'] < 0])}", flush=True)
    if cohort == "atlas":
        pd.DataFrame(W, index=d.index).to_parquet(saved)
    (dst / "av.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
