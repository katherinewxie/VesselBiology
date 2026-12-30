"""Independent cohort: systemic sclerosis skin Xenium (GSE312932, 10 biopsies, 8,453-gene panel).

Cells are typed by maximum likelihood against Steele atlas profiles restricted to shared genes, so the typing
rule is the one used in the primary cohort. There are no controls in this cohort, so only the within-section
contrast of H2 (cuffed versus uncuffed venules) can be tested here, not any disease contrast.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .atlas import CACHE, OUT, genes
from .claims import boot, flip
from .cuffs import SETS, mh
from .evidence import polys, reference_profiles
from .vessels import groups

ROOT = Path("/srv/disk00/xhx/lasot_external/gse312932/unpacked")
GAP, NPERM = 4.0, 1000


def panel(d):
    import h5py
    with h5py.File(d / "cell_feature_matrix.h5") as f:
        g = f["matrix/features"]
        name = np.array([x.decode() for x in g["name"][:]])
        kind = np.array([x.decode() for x in g["feature_type"][:]])
        m = f["matrix"]
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:]).T.tocsr()
        bc = np.array([x.decode() for x in m["barcodes"][:]])
    return X, name, kind == "Gene Expression", bc


def classify(X, name, ok):
    P, _ = reference_profiles()
    types = list(P.columns)
    shared = [i for i, n in enumerate(name) if ok[i] and n in P.index]
    R = P.loc[name[shared]].to_numpy()
    L = np.log((R + 1e-9) / (R + 1e-9).sum(0))
    S = X[:, shared] @ L
    n = np.asarray(X[:, shared].sum(1)).ravel()
    t = np.array(types)[S.argmax(1)]
    margin = np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]
    return np.where((n >= 10) & (margin > 2), t, "unassigned"), n


def one(s):
    """T cells are assigned to units by polygon distance, exactly as in vessels.py. Venules are not separable here."""
    d = ROOT / s
    X, name, ok, bc = panel(d)
    t, n = classify(X, name, ok)
    c = pd.read_parquet(d / "cells.parquet").set_index("cell_id").reindex(bc)
    g = polys(d / "cell_boundaries.parquet").set_index("cell_id").geometry.reindex(bc).to_numpy()
    xy = c[["x_centroid", "y_centroid"]].to_numpy(float)
    bad = pd.isna(g)
    g[bad] = shapely.buffer(shapely.points(xy[bad, 0], xy[bad, 1]), 4)
    b, T = np.flatnonzero(t == "BEC"), np.flatnonzero(t == "T")
    if len(b) < 60 or len(T) < 10:
        return []
    tree = shapely.STRtree(g[b])
    i, j = tree.query(g[b], predicate="dwithin", distance=GAP)
    lab = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(b),) * 2), directed=False)[1]
    q, dist = tree.query_nearest(g[T], return_distance=True, all_matches=False)
    nt = np.bincount(lab[q[1][dist <= 10]], minlength=lab.max() + 1)
    size = np.bincount(lab)
    away = cKDTree(xy[T]).query(xy[b])[0] > 15
    ix = {q: i for i, q in enumerate(name)}
    names = {k: [ix[q] for q in v if q in ix] for k, v in SETS.items()}
    Y = np.column_stack([np.asarray(X[b][:, v].sum(1)).ravel() for v in names.values()])
    out = []
    for cells, m in (("all EC", np.ones(len(b), bool)), ("EC >15 um from any T", away)):
        u = pd.DataFrame(Y[m], columns=list(names)).assign(v=lab[m], N=n[b][m]).groupby("v").sum()
        r, z = nt[u.index] / size[u.index], size[u.index]
        u["h"], u["bin"] = np.where(r >= 1, 1, np.where(nt[u.index] == 0, 0, -1)), np.digitize(z, [4, 8])
        u = u[(z >= 2) & (u.h >= 0)]
        u = u[u.groupby("bin").h.transform("mean").between(1e-9, 1 - 1e-9)]
        h = u.h.to_numpy()
        if min((h == 1).sum(), (h == 0).sum()) < 5:
            continue
        code, k = pd.factorize(u.bin)
        rng = np.random.default_rng(5306)
        H = np.tile(h, (NPERM + 1, 1))
        for q in range(len(k)):
            jj = np.flatnonzero(code == q)
            H[1:, jj] = rng.permuted(H[1:, jj], axis=1)
        M = mh(u[list(names)].to_numpy(float), u.N.to_numpy(float), H, code, len(k))
        out.append(dict(sample=s, cells=cells, cuffed=int((h == 1).sum()), uncuffed=int((h == 0).sum()), M=M))
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        r = [q for v in ex.map(one, sorted(p.name for p in ROOT.glob("SSc*"))) for q in v]
    pd.DataFrame([{k: v for k, v in q.items() if k != "M"} | {f: q["M"][0, i] for i, f in enumerate(SETS)} for q in r]).to_csv(
        OUT / "ssc_samples.tsv", sep="\t", index=False, float_format="%.5g")
    rows = []
    for cells in dict.fromkeys(q["cells"] for q in r):
        v = [q for q in r if q["cells"] == cells]
        A = np.stack([q["M"] for q in v])
        for i, f in enumerate(SETS):
            z, null = A[:, 0, i], A[:, 1:, i].mean(0)
            lo, hi = boot(z)
            rows.append(dict(cells=cells, feature=f, biopsies=len(z), cuffed=sum(q["cuffed"] for q in v), uncuffed=sum(q["uncuffed"] for q in v),
                             log2RR=z.mean(), lo=lo, hi=hi, pos=int((z > 0).sum()), p_flip=flip(z), null_mean=null.mean(),
                             p_perm=(1 + (abs(null - null.mean()) >= abs(z.mean() - null.mean())).sum()) / (NPERM + 1)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "ssc_cuffs.tsv", sep="\t", index=False, float_format="%.5g")
    print(d.round(3).to_string(index=False))
