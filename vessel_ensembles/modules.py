"""Vessel subtypes: genes that vary together between vessels, inside one endothelial label.   python -m vessel_ensembles.modules atlas [workers]

For genes a, b: covariance of a in one cell with b in another cell of the same outline, 20 to 60 um away, minus the same for different outlines."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .load import genes, matrix, regions, table_size
from .pairs import pairs, residual, strata
from .private import CACHE, OUT, cells


def one(job):
    cohort, b, k, idx = job
    c = cells(cohort, b, k, {})
    if c is None:
        return {}
    c = c[c.kind == "BEC"].reset_index(drop=True)
    x, out = matrix(b, c.row.to_numpy())[:, idx], {}
    for d, i in c.groupby("donor").indices.items():
        if len(i) < 50:
            continue
        g = c.iloc[i]
        s = strata(g, ["ann"])
        a, e, _ = residual(x[i], g.n.to_numpy(float), s)
        a, e = a.astype(np.float32), e.astype(np.float32)
        W = pairs(g[["x", "y"]].to_numpy(), pd.factorize(g.unit)[0], s)
        out[d] = np.array([[a.T @ (sum(r[q] for r in W) @ a), e.T @ (sum(r[q] for r in W) @ e)] for q in (0, 1)], np.float64)
    return out


def main(cohort, workers):
    t = pd.read_csv(OUT / "atlas/genes_main_BEC.tsv", sep="\t", index_col=0)
    b = pd.read_parquet(CACHE / "atlas/base.parquet")
    own = b.BEC >= .5 * b.drop(columns=["BEC", "art", "ven"]).max(axis=1)  # not mostly RNA of other cells
    t = t[own.reindex(t.index) & (t["mean"] > 0)]
    t = t[(t.p < .02)].head(140)
    idx = genes().get_indexer(t.index)
    M = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(one, [(cohort, *j, idx) for j in sorted(regions(cohort), key=lambda j: -table_size(cohort, *j))]):
            for d, m in r.items():
                M[d] = M.get(d, 0) + m
    c = {d: m[0, 0] / np.maximum(m[0, 1], 1e-9) - m[1, 0] / np.maximum(m[1, 1], 1e-9) for d, m in M.items()}
    A = np.mean(list(c.values()), 0)
    sd = np.sqrt(np.maximum(np.diag(A), 1e-6))
    R = np.clip(A / np.outer(sd, sd), -1, 1)
    sign = np.mean([np.sign(v) for v in c.values()], 0)
    np.fill_diagonal(R, 1)
    z = linkage(squareform(1 - (R + R.T) / 2, checks=False), "average")
    lab = fcluster(z, .75, "distance")
    q = pd.DataFrame(dict(gene=t.index, private=np.diag(A), module=lab, bec=1e4 * b.BEC[t.index].to_numpy(), art_over_ven=np.log2((b.art + 1e-6) / (b.ven + 1e-6))[t.index].to_numpy()))
    q.to_csv(OUT / cohort / "modules.tsv", sep="\t", index=False, float_format="%.4g")
    np.savez_compressed(CACHE / cohort / "modules.npz", R=R, sign=sign, genes=np.array(t.index, str))
    for m, g in q.groupby("module"):
        if len(g) >= 3:
            i = g.index.to_numpy()
            u = np.triu_indices(len(i), 1)
            print(f"module {m} n={len(g)} mean r {R[np.ix_(i, i)][u].mean():.2f} donor sign {sign[np.ix_(i, i)][u].mean():.2f}:", ", ".join(f"{r.gene}({r.private:.2f},{r.art_over_ven:+.1f})" for r in g.sort_values("bec", ascending=False).head(18).itertuples()))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
