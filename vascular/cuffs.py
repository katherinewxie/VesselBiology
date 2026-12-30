"""H2 of PLAN.md: are T-cuffed venules more activated than uncuffed venules of the same section, depth and size?

Section effect: Mantel-Haenszel log2 rate ratio over depth x unit-size strata, cuffed (>=1 T cell per EC within
10 um) versus uncuffed (none). Donor effect: mean over that donor's sections. Null: cuff labels permuted between
units inside each section x depth x size stratum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .atlas import OUT, genes, matrix, samples
from .claims import boot, flip
from .expression import assign
from .vessels import GAP

VEN = ["VE3_Ven", "VE3_Ven_APLN+"]
SETS = {"activation": ["SELE", "SELP", "ICAM1", "VCAM1", "NFKB2", "RELB"], "T spill": ["CD3E", "CD3G", "CD2", "TRAC", "IL7R", "CD4", "CD8A"],
        "matrix": ["COL4A1", "COL4A2", "ADAMTS4", "ALPL"], "identity": ["PLVAP", "CDH5", "CLEC14A", "ENG", "MMRN2"]}
GROUPS = {"lesional": ["L"], "treated": ["W12", "W8"], "non-lesional": ["NL", "NL_res"], "remission/never": ["Never", "PastL"]}
NPERM = 1000


def mh(X, N, h, code, k):
    """Log2 Mantel-Haenszel rate ratio for unit x gene counts X with exposure N and labels h (perm x unit)."""
    S = np.zeros((k, len(N)))
    S[code, np.arange(len(N))] = 1
    T = S @ N
    out = []
    for q in h:
        n1 = S @ (N * q)
        a = S @ (X * q[:, None])
        b = S @ X - a
        w1, w0 = ((T - n1) / T)[:, None], (n1 / T)[:, None]
        e = (n1 * (T - n1) / T).sum() / N.sum()
        out.append(np.log2(((a * w1).sum(0) + .5 * e) / ((b * w0).sum(0) + .5 * e)))
    return np.array(out)


def collect(cohort, away):
    s = samples()
    s = s[(s.cohort == cohort) & (s.exclude == "")].set_index("sid")
    a = assign()
    c = a[a.sid.isin(s.index) & a.ann.isin(VEN) & ~a.epi & ~a.adn & (a.depth > 0) & (a.depth <= 400) & (a.n >= 2)].sort_values("row")
    if away:
        from scipy.spatial import cKDTree
        d = np.full(len(c), np.inf)
        t = a[(a.type == "T") & a.sid.isin(s.index)]
        ts = {k: v[["x", "y"]].to_numpy(float) for k, v in t.groupby("sid")}
        for k, ix in c.reset_index(drop=True).groupby("sid").indices.items():
            if k in ts:
                d[ix] = cKDTree(ts[k]).query(c[["x", "y"]].to_numpy(float)[ix])[0]
        c = c[d > 15]
    ix = {g: i for i, g in enumerate(genes())}
    names = [g for v in SETS.values() for g in v if g in ix]
    M = matrix(c.row.to_numpy()).tocsc()[:, [ix[g] for g in names]].toarray()
    d = c[["sid", "vessel", "n", "T_10", "n_counts"]].reset_index(drop=True)
    d["band"] = np.digitize(c.depth, [100, 200])
    U = pd.concat([d, pd.DataFrame(M, columns=names)], axis=1).groupby(["sid", "vessel"]).agg(
        {"n": "first", "T_10": "first", "band": "median", "n_counts": "sum"} | {g: "sum" for g in names}).reset_index()
    r = U.T_10 / U.n
    U["h"] = np.where(r >= 1, 1, np.where(U.T_10 == 0, 0, -1))
    U = U[U.h >= 0].copy()
    U["stratum"] = U.band.round().astype(int) * 3 + np.digitize(U.n, [4, 8])
    return U, s, names


def run(cohort="primary", away=False, seed=5306):
    U, s, names = collect(cohort, away)
    rng = np.random.default_rng(seed)
    res = {}
    for sid, g in U.groupby("sid"):
        code, k = pd.factorize(g.stratum)
        h = g.h.to_numpy()
        ok = np.isin(code, [i for i in range(len(k)) if 0 < h[code == i].mean() < 1])
        g, h = g[ok], h[ok]
        if (h == 1).sum() < 5 or (h == 0).sum() < 5:
            continue
        code, k = pd.factorize(g.stratum)
        H = np.empty((NPERM + 1, len(h)), int)
        H[0] = h
        for i in range(len(k)):
            j = np.flatnonzero(code == i)
            H[1:, j] = rng.permuted(np.tile(h[j], (NPERM, 1)), axis=1)
        X, N = g[names].to_numpy(float), g.n_counts.to_numpy(float)
        # Gene sets are pooled counts, plus single genes.
        cols = {k2: X[:, [names.index(q) for q in v if q in names]].sum(1) for k2, v in SETS.items()} | {q: X[:, i] for i, q in enumerate(names)}
        res[sid] = (list(cols), mh(np.column_stack(list(cols.values())), N, H, code, len(k)), int((h == 1).sum()), int((h == 0).sum()))
    rows = []
    for gname, st in ({"all": None} | GROUPS).items():
        use = [k for k in res if st is None or s.state[k] in st]
        dn = s.donor.reindex(use)
        if dn.nunique() < 3:
            continue
        A = np.stack([res[k][1] for k in use])
        D = np.stack([A[(dn == u).to_numpy()].mean(0) for u in dn.unique()])
        for j, f in enumerate(res[use[0]][0]):
            z = D[:, 0, j]
            null = D[:, 1:, j].mean(0)
            lo, hi = boot(z)
            rows.append(dict(cohort=cohort, cells="EC >15 um from any T" if away else "all venular EC", group=gname, feature=f, donors=len(z),
                             sections=len(use), cuffed_units=sum(res[k][2] for k in use), uncuffed_units=sum(res[k][3] for k in use),
                             log2RR=z.mean(), lo=lo, hi=hi, pos=int((z > 0).sum()), p_flip=flip(z) if len(z) <= 16 else np.nan,
                             null_mean=null.mean(), p_perm=(1 + (abs(null - null.mean()) >= abs(z.mean() - null.mean())).sum()) / (NPERM + 1)))
    return pd.DataFrame(rows)


def job(a):
    return run(*a)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    jobs = [("primary", False), ("primary", True), ("replicate", False), ("validation", False)]
    with ProcessPoolExecutor(4) as ex:
        r = pd.concat(list(ex.map(job, jobs)))
    r.to_csv(OUT / f"claims_cuffs{'' if GAP == 4 else f'_gap{GAP:g}'}.tsv", sep="\t", index=False, float_format="%.5g")
    show = r[r.feature.isin(list(SETS) + ["SELE", "ICAM1", "NFKB2"])]
    print(show.drop(columns="p_flip").round(3).to_string(index=False))
