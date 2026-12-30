"""Cache raw count sums by sample, annotation, depth band, cuff class and T cell proximity."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .atlas import CACHE, matrix
from .expression import assign


def build():
    a = assign()
    a = a[~a.epi & ~a.adn].sort_values("row")
    near = np.full(len(a), np.inf)
    xy, ty = a[["x", "y"]].to_numpy(float), a.type.to_numpy()
    for ix in a.reset_index(drop=True).groupby("sid").indices.values():
        t = ix[ty[ix] == "T"]
        if len(t) > 1:
            d, _ = cKDTree(xy[t]).query(xy[ix], k=2)
            near[ix] = np.where(ty[ix] == "T", d[:, 1], d[:, 0])
    a["t_near"] = near
    r = a.T_10 / a.n
    a["cuff"] = np.select([a.n < 2, a.T_10 == 0, r < 1], [-1, 0, 1], 2)
    a["perivascular"] = a.dwall <= 15
    a["band"] = pd.cut(a.depth, [0, 100, 200, 400, 800, 1e9], labels=False).fillna(9).astype(int)
    a["away"] = a.t_near > 15
    key = ["sid", "type", "ann", "band", "cuff", "perivascular", "away"]
    g = a.groupby(key, observed=True, sort=True)
    code, m = g.ngroup().to_numpy(), g.agg(cells=("row", "size"), counts=("n_counts", "sum")).reset_index()
    P, n = 0, len(m)
    for i in range(0, len(a), 200_000):
        s = slice(i, i + 200_000)
        c = code[s]
        P = P + sp.csr_matrix((np.ones(len(c), np.float32), (c, np.arange(len(c)))), shape=(n, len(c))) @ matrix(a.row.to_numpy()[s])
    P = sp.csr_matrix(P)
    sp.save_npz(CACHE / "strata.npz", P, compressed=False)
    m.to_parquet(CACHE / "strata.parquet")
    print(P.shape, P.nnz, int(P.sum()), int(m.counts.sum()), m.cells.sum())


def load():
    return pd.read_parquet(CACHE / "strata.parquet"), sp.load_npz(CACHE / "strata.npz")


if __name__ == "__main__":
    build()
