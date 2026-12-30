"""Statistics of the vessel study. Donors are the unit everywhere."""
from itertools import product

import numpy as np


def co_position(a):
    """Do T cells sit on the arcs that carry a partner cell? One row per arc: unit (vessel), um, partner, T, other.

    Only vessels with T cells and with both covered and bare arcs carry information. Each vessel is its own control:
    log2_length    observed T cells on covered arcs / expected if T cells were spread evenly along the contour. It equals the mean over all circular shifts.
    log2_cells     the same, if T cells were spread like the other neighboring cells of that vessel, which allows for room and cell density.
    log2_contrast  rate on covered / rate on bare arcs, with vessels as strata (Mantel-Haenszel)."""
    a = a.assign(on=a.partner > 0)
    g = a.groupby("unit")
    T, L, O = (g[k].transform("sum") for k in ("T", "um", "other"))
    on = g.on.transform("mean")
    k = (T > 0) & (on > 0) & (on < 1)
    a, T, L, O = a[k], T[k], L[k], O[k]
    if not len(a):
        return dict(vessels=0, t_cells=0, observed=0, log2_length=np.nan, log2_cells=np.nan, log2_contrast=np.nan)
    c = a.on.to_numpy()
    obs = float(a["T"][c].sum())
    even = float((T * a.um / L)[c].sum())
    # half a cell per arc keeps vessels with few other cells defined
    n = a.groupby("unit").other.transform("size")
    like = float((T * (a.other + .5) / (O + .5 * n))[c].sum())
    u = a.assign(t1=np.where(c, a["T"], 0), t0=np.where(c, 0, a["T"]), l1=np.where(c, a.um, 0), l0=np.where(c, 0, a.um)).groupby("unit")[["t1", "t0", "l1", "l0"]].sum()
    s = u.l1 + u.l0
    mh = ((u.t1 * u.l0 / s).sum() + .5) / ((u.t0 * u.l1 / s).sum() + .5)
    lg = lambda e: float(np.log2((obs + .5) / (e + .5)))
    return dict(vessels=int(a.unit.nunique()), t_cells=int(a["T"].sum()), observed=obs, expected_length=even, expected_cells=like, log2_length=lg(even), log2_cells=lg(like), log2_contrast=float(np.log2(mh)))


def sign_flip(x):
    """Two-sided exact sign-flip test of a zero mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) > 20:
        raise ValueError("Use a sampled test")
    s = np.array(list(product((1, -1), repeat=len(x)))) @ x
    return float((np.abs(s) >= abs(x.sum()) - 1e-9).mean())


def interval(x, draws=20000, seed=23917):
    """Mean and 95% donor bootstrap interval."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = np.random.default_rng(seed).choice(x, (draws, len(x))).mean(1)
    return float(x.mean()), *(float(q) for q in np.percentile(m, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum(np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))), 1)
    return q
