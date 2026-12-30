"""Similarity of cell pairs on the same and on different vessels. See PLAN.md.

A pair class is a sparse cell-by-cell weight matrix. For residuals R (cell by gene) the sum over pairs of r_i r_j is sum(R * (W @ R)).
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

EDGES = np.arange(20, 61, 10)
DEPTH = [-1, 150, 400, 1e9]


def strata(c, extra=()):
    """Codes of section, depth band and the given columns."""
    k = c.region.astype(str) + "|" + c.sid.astype(str) + "|" + pd.cut(c.epidermis.fillna(1e6), DEPTH, labels=False).astype(str)
    for e in extra:
        k = k + "|" + c[e].astype(str)
    return pd.factorize(k)[0]


def pairs(xy, unit, stratum, xy2=None, unit2=None, stratum2=None, edges=EDGES):
    """[(same, different)] weight matrices, one per distance bin. With a second set of cells, rows are the first set.

    Inside a bin and class every cell has total weight about 1: w = 1 / sqrt(partners of i * partners of j)."""
    cross = xy2 is not None
    a = cKDTree(xy)
    if cross:
        m = a.sparse_distance_matrix(cKDTree(xy2), edges[-1], output_type="coo_matrix")
        i, j, d = m.row, m.col, m.data
    else:
        q = a.query_pairs(edges[-1], output_type="ndarray")
        i, j = q[:, 0], q[:, 1]
        d = np.linalg.norm(xy[i] - xy[j], axis=1)
        unit2, stratum2, xy2 = unit, stratum, xy
    k = (d >= edges[0]) & (stratum[i] == stratum2[j])
    i, j, d = i[k], j[k], d[k]
    same, out = unit[i] == unit2[j], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = []
        for s in (True, False):
            t = (d >= lo) & (d < hi) & (same == s)
            w = sparse.csr_matrix((np.ones(t.sum(), np.float32), (i[t], j[t])), shape=(len(xy), len(xy2)))
            if not cross:
                w = w + w.T
            p, q = np.asarray(w.sum(1)).ravel(), np.asarray(w.sum(0)).ravel()
            f = lambda v: sparse.diags(np.where(v > 0, 1 / np.sqrt(np.maximum(v, 1)), 0).astype(np.float32))
            row.append((f(p) @ w @ f(q)).tocsr())
        out.append(row)
    return out


def residual(x, n, stratum, least=25):
    """x - n p with p from the stratum, and n p. Cells of strata with fewer than `least` cells get zero in both."""
    k = int(stratum.max()) + 1
    S = sparse.csr_matrix((np.ones(len(n), np.float32), (stratum, np.arange(len(n)))), shape=(k, len(n)))
    p = np.asarray((S @ x).todense(), np.float64) / np.maximum(np.bincount(stratum, n, k), 1)[:, None]
    ok = (np.bincount(stratum, minlength=k) >= least)[stratum]
    e = p[stratum] * n[:, None] * ok[:, None]
    return np.asarray(x.todense() if sparse.issparse(x) else x) * ok[:, None] - e, e, ok


def sums(W, a, ea, b=None, eb=None):
    """Per distance bin, for same and different: numerator and denominator of every column. Shape bin x 2 x 2 x column."""
    b, eb = (a, ea) if b is None else (b, eb)
    return np.array([[[(a * (w @ b)).sum(0), (ea * (w @ eb)).sum(0)] for w in row] for row in W])


def excess(s, axis_bins=0):
    """Same minus different from bin x 2 x 2 x column sums. Bins carry the smaller of the two denominators as weight."""
    with np.errstate(all="ignore"):
        r = s[:, :, 0] / s[:, :, 1]
        w = np.minimum(s[:, 0, 1], s[:, 1, 1])
        ok = np.isfinite(r).all(1) & (w > 0)
        w = np.where(ok, w, 0)
        t = w.sum(0)
        same, diff = (np.where(t > 0, np.nansum(np.where(ok, r[:, q], 0) * w, 0) / t, np.nan) for q in (0, 1))
    return same, diff
