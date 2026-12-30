"""Sensitivity of within-section near-vs-remote RNA in exclusive tumor-like cells."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from arborst.common import require

from ..response.base import MODULES
from .base import DRAW, HERE, SEED, before, div, finish, get_spatial, tab
from .spatial import FOCUS, STATES, blocks, group_reduce, programs


def design(c, g, z):
    """Depth bands exclude the union of all readouts. The cell labels stay fixed."""
    mask = c.region.to_numpy() & c.group.eq("tumor").to_numpy()
    excluded = set(FOCUS).union(*(MODULES[k] for k in STATES))
    col = g.get_indexer(sorted(excluded))
    require((col >= 0).all(), "Background")
    bg = c.depth.to_numpy() - z["Q20"][:, col].sum(axis=1)
    keys, _, hit = programs(z, g)
    state = hit[:, keys.get_indexer(["division", "IFN", "glycolysis_hypoxia"])]
    field = {
        "local": blocks(c, 200),
        "coarse": blocks(c, 400),
        "fine": blocks(c, 100),
        "depth": bg // 150,
        "narrow": bg // 75,
        "area": np.searchsorted([50, 80, 120, 180], c.area_um2),
        "edge": np.searchsorted([100, 250, 500], c.edge),
        "wall": np.searchsorted([10, 25, 50, 100], c.wall_um),
        "state": state @ np.array([1, 2, 4]),
    }
    return mask, field, bg


def alternatives(c, main):
    reg = c.region.to_numpy()
    wall = c.wall_um.to_numpy()
    outer = (wall > 50) & (wall <= 100)
    near = wall <= 25
    same = "local depth area"

    def rule(
        name,
        keep=main,
        distance=wall,
        lo=-1,
        hi=25,
        mode="Q20",
        match=same,
        radius=100,
        width=800,
        shift=0,
    ):
        n = (distance > lo) & (distance <= hi)
        f = (distance > 50) & (distance <= radius)
        return name, mode, keep & n, keep & f, match, width, shift

    yield rule("unweighted", match="")
    yield rule("field", match="local")
    yield rule("main")
    yield rule("fine", match="fine depth area")
    yield rule("coarse", match="coarse depth area")
    yield rule("state", match="local depth area state")
    yield rule("yield", match="local narrow area")
    yield rule("boundary", match="local depth area edge")
    for mode in ["interior", "nuclear", "Q30", "nuclear_interior"]:
        yield rule(mode, mode=mode)
    for k in ["tight", "guard", "panel_b"]:
        yield rule(k, keep=(reg & c[k].eq("tumor").to_numpy()))
    independent = main & ~(c.source | c.ambiguous | c.has_endothelial).to_numpy()
    yield rule("no_vascular", keep=independent)
    yield rule("core", keep=(main & c.inner.to_numpy()))
    yield rule("multi", distance=c.multi_um.to_numpy())
    xy = c[["x_um", "y_um"]].to_numpy()
    for name, sel in [("ec", c.main & c.group.eq("endothelial")), ("blood", c.source)]:
        dist = cKDTree(xy[sel.to_numpy()]).query(xy)[0]
        yield rule(name, distance=dist, keep=independent)
        yield rule(name + "_interior", distance=dist, keep=independent, mode="interior")
    yield rule("guarded_annulus", keep=independent, lo=10)
    yield rule("guarded_interior", keep=independent, lo=10, mode="interior")
    yield rule("closest", hi=10)
    yield rule("adjacent", lo=10, hi=25)
    yield rule("middle", lo=25, hi=50)
    yield rule("farther", radius=np.inf)
    yield rule("400", width=400)
    yield rule("400_shift", width=400, shift=200)
    yield rule("800_shift", shift=400)
    yield rule("1200", width=1200)
    yield rule("1200_shift", width=1200, shift=600)
    require(not np.any(near & outer), "Overlapping rings")


def match(a, b, field, terms):
    use = np.flatnonzero(a | b)
    v = a[use].astype(int)
    if not terms:
        return use, np.ones(len(use)), 1
    _, k = np.unique(
        np.column_stack([field[t][use] for t in terms.split()]), axis=0, return_inverse=True
    )
    k = k.ravel()
    n = np.array([np.bincount(k[v == j], minlength=k.max() + 1) for j in [0, 1]])
    mass = n[0] * n[1] / (n[0] + n[1])
    w = mass[k] / n[v, k]
    require(np.allclose(np.bincount(k, weights=w * (1 - 2 * v)), 0) and (w > 0).any(), "Poor match")
    return use[w > 0], w[w > 0], np.count_nonzero(mass)


def per_section(side):
    c, g, z = get_spatial(side)
    main, field, bg = design(c, g, z)
    payload = {k: programs(z, g, k) for k in ["Q20", "Q30", "interior", "nuclear", "nuclear_interior"]}
    rng = np.random.default_rng(SEED + ord(side))
    records = []
    samples = {}
    ledger = []
    for rule, mode, near, far, terms, width, shift in alternatives(c, main):
        keys, y, _ = payload[mode]
        lib = c[mode].to_numpy()
        idx, w, n = match(near, far, field, terms)
        status = near[idx]
        common = {
            "side": side,
            "rule": rule,
            "mode": mode,
            "terms": terms or "none",
            "width": width,
            "shift": shift,
            "strata": n,
        }
        t = np.column_stack([lib[idx], y[idx]]) * w[:, None]
        key, fields = group_reduce(
            blocks(c, width, shift)[idx], np.hstack([t * status[:, None], t * (~status)[:, None]])
        )
        m = len(fields)
        h = fields.reshape(m, 2, -1)
        require(np.all(h[:, 0, 0] > 0) and np.all(h[:, 1, 0] > 0) or not terms, "Empty half-field")
        if rule in ("main", "unweighted", "nuclear", "interior", "ec", "guarded_annulus"):
            for k, v in zip(key, h, strict=True):
                for j, label in enumerate(["near", "far"]):
                    ledger.append(
                        dict(
                            side=side,
                            rule=rule,
                            block=k,
                            arm=label,
                            total=v[j, 0],
                            **dict(zip(keys, v[j, 1:], strict=True)),
                        )
                    )
        for name, sel in [("near", status), ("far", ~status)]:
            ix = idx[sel]
            weights = w[sel]
            common[name + "_total"] = near.sum() if name == "near" else far.sum()
            common[name + "_used"] = len(ix)
            common[name + "_ess"] = weights.sum() ** 2 / (weights @ weights)
            common[name + "_bg"] = np.average(bg[ix], weights=weights)
            common[name + "_area"] = np.average(c.area_um2.to_numpy()[ix], weights=weights)
        mult = np.vstack(
            [np.ones(m), np.ones((m, m)) - np.eye(m), rng.multinomial(m, np.ones(m) / m, DRAW)]
        )
        vals = (mult @ fields).reshape(len(mult), 2, -1)
        rates = div(vals[:, :, 1:], vals[:, :, :1], 1e4)
        difference = rates[:, 0] - rates[:, 1]
        fold = div(rates[:, 0], rates[:, 1])
        samples[rule] = (
            difference[0],
            difference[1 : 1 + m],
            difference[1 + m :],
            fold[0],
            fold[1 + m :],
        )
        diff_low, diff_hi = np.nanquantile(difference[1 + m :], [0.025, 0.975], axis=0)
        fold_low, fold_hi = np.nanquantile(fold[1 + m :], [0.025, 0.975], axis=0)
        for j, gene in enumerate(keys):
            ratio_valid = np.isfinite(fold[1 + m :, j]).sum()
            records.append(
                common
                | {
                    "gene": gene,
                    "blocks": m,
                    "near": rates[0, 0, j],
                    "far": rates[0, 1, j],
                    "delta": difference[0, j],
                    "low": diff_low[j],
                    "high": diff_hi[j],
                    "omit_min": difference[1 : 1 + m, j].min(),
                    "omit_max": difference[1 : 1 + m, j].max(),
                    "fold": fold[0, j],
                    "fold_low": fold_low[j] if ratio_valid == DRAW else np.nan,
                    "fold_high": fold_hi[j] if ratio_valid == DRAW else np.nan,
                    "finite": ratio_valid,
                }
            )
    return pd.DataFrame(records), samples, ledger, keys


def main():
    deps = [before("native_" + s, True) for s in "SR"] + [before("spatial")]
    s, a, la, keys = per_section("S")
    r, b, lb, k = per_section("R")
    require(keys.equals(k) and a.keys() == b.keys(), "Mismatched rules")
    rows = []
    for rule in a:
        so, sl, sb, sf, sfb = a[rule]
        ro, rl, rb, rf, rfb = b[rule]
        test = rb - sb
        loo = np.vstack([ro - sl, rl - so])
        ci = np.nanquantile(test, [0.025, 0.975], axis=0)
        ratio = div(rfb, sfb)
        valid = np.isfinite(ratio).sum(0)
        x = np.nanquantile(ratio, [0.025, 0.975], axis=0)
        for j, gene in enumerate(keys):
            rows.append(
                {
                    "rule": rule,
                    "gene": gene,
                    "s": so[j],
                    "r": ro[j],
                    "change": ro[j] - so[j],
                    "low": ci[0, j],
                    "high": ci[1, j],
                    "omit_min": loo[:, j].min(),
                    "omit_max": loo[:, j].max(),
                    "s_fold": sf[j],
                    "r_fold": rf[j],
                    "ratio": div(rf[j], sf[j]).item(),
                    "ratio_low": x[0, j] if valid[j] == DRAW else np.nan,
                    "ratio_high": x[1, j] if valid[j] == DRAW else np.nan,
                    "finite": valid[j],
                }
            )
    both = pd.concat([s, r], ignore_index=True)
    d = pd.DataFrame(rows)
    print(d[d.gene == "Rhoj"].round(3).to_string(index=False))
    print(both.query('rule=="main" & gene=="Rhoj"').round(2).to_string(index=False))
    files = [tab("near_sections", both), tab("near_difference", d), tab("near_blocks", la + lb)]
    finish(
        "nearness",
        files,
        [Path(__file__), HERE / "spatial.py", HERE / "followup.json", *deps],
        rules=len(a),
        draws=DRAW,
        units="inside each section only",
    )


if __name__ == "__main__":
    main()
