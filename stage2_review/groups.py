"""Within-sample contrasts between T-rich and T-free endothelial cell groups."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from arborst.common import require

from .regions import SCORES, P

POOLED = {
    "activation": P["pooled"],
    "T spill": P["spill"],
    "matrix": P["matrix"],
    "identity": P["identity"],
}
EXTENDED = {**POOLED, "selectins": P["pooled"][:2], "rest": P["pooled"][2:]}
INDIVIDUAL = [*SCORES, "CCL19"]
OUTCOMES = [*EXTENDED, *INDIVIDUAL]


@dataclass(frozen=True)
class Design:
    target: str = "venule"
    gap: int = 4
    away: bool = False
    variant: str = "standard"


def group_rows(c, design, measurements=None):
    g, arm = design.gap, design.variant
    by = f"g{g}"
    n = f"n{g}"
    count = f"t{g}"
    centroids = "tdist"
    ven = c.fine.isin(P["venular"])
    if design.target == "F1":
        use = (c.fine == P["fibroblast"]) & (c.gap_um <= 15)
    elif design.target == "BEC":
        use = c.broad == "BEC"
    else:
        require(design.target == "venule", "Unknown target")
        use = ven.copy()
    if arm == "pure":
        bygroup = ven.groupby(c[by]).transform("sum")
        use &= bygroup == c[n]
    if arm == "markers":
        count = "marker_t"
        centroids = "tdist_core"
        if design.target != "F1":
            use &= c.blood_core
    if arm == "no_ties":
        count = "clear_t"
    # The branch labels entire groups before excluding individual cells from expression.
    use &= (c.depth > 0) & (c.depth <= 400) & (c[n] >= 2)
    if design.away:
        use &= c[centroids] > 15
    if arm == "polygon":
        use &= c.t_gap > 5
    if arm == "farther":
        use &= c[centroids] > 20
    if arm == "within_venule":
        use &= c.fine == "VE3_Ven"
    m = c if measurements is None else measurements
    require(len(m) == len(c) and c.index.equals(m.index), "Unmatched RNA rows")
    a = c.loc[use, [by, n, count, "depth", "x", "y"]].copy()
    a.columns = ["group", "size", "nearby", "depth", "x", "y"]
    a["band"] = np.searchsorted([100, 200], a.depth, side="right")
    a["cells"] = 1
    a["library"] = c.total[use]
    a[["total", *INDIVIDUAL]] = m.loc[use, ["total", *INDIVIDUAL]]
    grp = a.groupby("group", sort=True)
    u = grp.agg(
        {
            "size": "first",
            "nearby": "first",
            "band": "median",
            "depth": "median",
            "x": "mean",
            "y": "mean",
            "cells": "sum",
            "total": "sum",
            "library": "sum",
            **{k: "sum" for k in INDIVIDUAL},
        }
    )
    u = u[(u.total > 0) & ((u.nearby == 0) | (u.nearby >= u["size"]))].copy()
    u["high"] = u.nearby > 0
    size = np.searchsorted([4, 8], u["size"], side="right")
    code = u.band.round().astype(int) * 3 + size
    if arm == "finer":
        code = np.minimum(u["size"], 8) + 10 * np.floor(u.depth / 50).astype(int)
    elif arm in ("local", "local1000") and not u.empty:
        pitch = 500 if arm == "local" else 1000
        code = pd.factorize(
            pd.MultiIndex.from_arrays([code, np.floor(u.x / pitch), np.floor(u.y / pitch)])
        )[0]
    elif arm == "rna_yield":
        yield_per_cell = u.library / u.cells
        code = code * 2 + (yield_per_cell > yield_per_cell.median()).astype(int)
    elif arm == "raw_per_cell":
        u["total"] = u.cells
    u["stratum"] = code
    return u


def overlap(u):
    ok = u.groupby("stratum").high.transform("nunique") == 2
    v = u[ok].copy()
    if min(v.high.sum(), (~v.high).sum()) < 5:
        return None
    return v


def contrasts(x, totals, code, high):
    """Vectorized incidence-density estimator for one row of labels per shuffle.

    For each stratum, weight the high count by the fraction of low exposure,
    and the low count by the high fraction. Add the same exposure-scaled
    half-count as in the pinned code. An identical numerator and denominator
    produces zero even if no event is detected in either arm.
    """
    codes = np.eye(int(np.max(code)) + 1)[code]
    h = np.atleast_2d(high).astype(float)
    mass = totals @ codes
    exposed = (h * totals) @ codes
    frac = exposed / mass
    q = frac[:, code]
    denom = (exposed * (1 - frac)).sum(1, keepdims=True) / mass.sum()
    require((denom > 0).all() and x.shape[0] == len(totals) and (totals > 0).all(), "Invalid strata")
    top = (h * (1 - q)) @ x
    bottom = ((1 - h) * q) @ x
    direct = np.log2((top + 0.5 * denom) / (bottom + 0.5 * denom))
    # Reproduce the original order of operations for tied permutation draws.
    # An equality at machine precision can affect an inclusive tail count.
    # Cross-check both implementations on every draw.
    tr = np.einsum("us,du,uf->dsf", codes, h, x, optimize=True)
    base = codes.T @ x
    low = mass - exposed
    eps = 0.5 * (exposed * low / mass).sum(1, keepdims=True) / mass.sum()
    a = (tr * (low / mass)[:, :, None]).sum(1)
    b = ((base - tr) * (exposed / mass)[:, :, None]).sum(1)
    original = np.log2((a + eps) / (b + eps))
    require(np.allclose(original, direct, rtol=0, atol=1e-11), "Inconsistent rate ratio")
    return original


def evaluate(u, rng=None, perms=1000, features=OUTCOMES):
    v = overlap(u)
    if v is None:
        return None
    x = np.column_stack(
        [v[EXTENDED[f]].sum(axis=1).to_numpy() if f in EXTENDED else v[f].to_numpy() for f in features]
    ).astype(float)
    code, a = pd.factorize(v.stratum, sort=False)
    h = v.high.to_numpy().astype(int)
    labels = np.tile(h, (1 if rng is None else perms + 1, 1))
    if rng is not None:
        for s in range(len(a)):
            j = np.flatnonzero(code == s)
            labels[1:, j] = rng.permuted(labels[1:, j], axis=1)
    effects = contrasts(x, v.total.to_numpy(float), code, labels)
    idx = v.high.to_numpy()
    return {
        "effects": effects,
        "high": int(idx.sum()),
        "low": int((~idx).sum()),
        "cells_high": int(v.cells[idx].sum()),
        "cells_low": int(v.cells[~idx].sum()),
        "counts_high": x[idx].sum(0).astype(int),
        "counts_low": x[~idx].sum(0).astype(int),
        "total_high": int(v.total[idx].sum()),
        "total_low": int(v.total[~idx].sum()),
        "strata": len(a),
    }
