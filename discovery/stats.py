"""Stratum overlap estimates, equal-donor uncertainty and full-family adjustment."""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np
from scipy.stats import binomtest

from arborst.common import require

SEED = 583492
BOOT = 20000


def codes(*columns):
    """Dense nonnegative index without requiring a Cartesian product of strata."""
    from pandas import MultiIndex

    return MultiIndex.from_arrays(columns).factorize(sort=False)[0]


def match(left, right, outcome, key):
    """Demean within shared strata, using the same overlap weights for both arms."""
    a, b, y, k = map(np.asarray, (left, right, outcome, key))
    require(
        a.ndim == 1
        and a.shape == b.shape == y.shape == k.shape
        and a.dtype == b.dtype == bool
        and not (a & b).any()
        and np.issubdtype(k.dtype, np.integer)
        and (k >= 0).all(),
        "Invalid contrast",
    )
    require(np.isfinite(y[a | b]).all(), "Non-finite response")
    n = int(k.max(initial=-1)) + 1
    aa, bb = (np.bincount(k[z], minlength=n) for z in (a, b))
    ok = (aa > 0) & (bb > 0)
    record = {
        "eligible": int((a | b).sum()),
        "used1": int(aa[ok].sum()),
        "used0": int(bb[ok].sum()),
        "strata": int(ok.sum()),
        "weight": 0.0,
        "left": None,
        "right": None,
        "delta": None,
    }
    if not ok.any():
        return record
    u, v = aa[ok], bb[ok]
    w = (u * v) / (u + v)
    s, t = (np.bincount(k[z], weights=y[z].astype(float), minlength=n)[ok] for z in (a, b))
    mu1, mu0 = float(np.average(s / u, weights=w)), float(np.average(t / v, weights=w))
    return {
        **record,
        "weight": float(w.sum()),
        "y1": float(s.sum()),
        "y0": float(t.sum()),
        "left": mu1,
        "right": mu0,
        "delta": mu1 - mu0,
    }


def donor_stats(values):
    """Bootstrap donors as complete clusters. The sign test is exact for equiprobable signs."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    require(x.ndim == 1 and n <= 16 and np.isfinite(x).all(), "Donor vector")
    pos, neg = int((x > 1e-12).sum()), int((x < -1e-12).sum())
    res = {
        "n": n,
        "pos": pos,
        "neg": neg,
        "ties": n - pos - neg,
        "mean": None,
        "ci": None,
        "range": None,
        "loo": None,
        "sign": None,
        "flip": None,
    }
    if n == 0:
        return res
    res["mean"] = float(x.mean())
    res["range"] = [float(x.min()), float(x.max())]
    if n > 1:
        boot = np.random.default_rng(SEED).choice(x, (BOOT, n)).mean(axis=1)
        res["ci"] = np.quantile(boot, [0.025, 0.975]).tolist()
        removed = (x.sum() - x) / (n - 1)
        res["loo"] = [float(removed.min()), float(removed.max())]
        if pos + neg:
            res["sign"] = float(binomtest(pos, pos + neg).pvalue)
            signs = np.array(list(product((-1, 1), repeat=n)))
            res["flip"] = float((np.abs(signs @ x) >= abs(x.sum()) - 1e-12).mean())
    return res


def adjust(p):
    """BH and Holm with reserved slots. Return missing for untestable comparisons."""
    require(len(p) > 0 and all(v is None or 0 <= v <= 1 for v in p.values()), "Bad p")
    keys = sorted(p, key=lambda x: 1.0 if p[x] is None else p[x])
    ordered = np.array([p[k] if p[k] is not None else 1.0 for k in keys])
    m = len(p)
    bh = np.minimum.accumulate((ordered * m / np.arange(1, m + 1))[::-1])[::-1]
    holm = np.maximum.accumulate(ordered * np.arange(m, 0, -1))
    return {
        k: {
            "bh": min(float(bh[i]), 1.0) if p[k] is not None else None,
            "holm": min(float(holm[i]), 1.0) if p[k] is not None else None,
        }
        for i, k in enumerate(keys)
    }


def summarize(rows, threshold=5.0, full=True):
    """One estimate per eligible section. No cell or profile-level p-values."""
    group = defaultdict(list)
    for r in rows:
        if r["delta"] is not None and r["weight"] >= threshold:
            group[r["donor"]].append(r)
    included = [r for rr in group.values() for r in rr]
    require(len({v["section"] for v in rows}) == len(rows), "Duplicate section")
    summary = {k: sum(r[k] for r in included) for k in ("eligible", "used1", "used0", "strata")}
    summary.update(
        available=sum(r["eligible"] for r in rows),
        sections=len(included),
        total_sections=len(rows),
        left=None,
        right=None,
    )
    pairs = []
    for d, rr in sorted(group.items()):
        require(len({r["scan"] for r in rr}) == 1, "Donor crossed scans")
        p1, p0 = (float(np.mean([r[k] for r in rr])) for k in ("left", "right"))
        pairs.append(
            {
                "donor": d,
                "scan": rr[0]["scan"],
                "sections": len(rr),
                "left": p1,
                "right": p0,
                "delta": p1 - p0,
                "used1": sum(r["used1"] for r in rr),
                "used0": sum(r["used0"] for r in rr),
            }
        )
    if pairs:
        summary.update({k: float(np.mean([r[k] for r in pairs])) for k in ("left", "right")})
    values = np.array([r["delta"] for r in pairs])
    if full:
        scan = sorted({r["scan"] for r in pairs})
        by_scan = [float(np.mean([r["delta"] for r in pairs if r["scan"] == v])) for v in scan]
        return {**summary, **donor_stats(values), "donors": pairs, "scan_means": by_scan}
    return {
        **summary,
        "n": len(values),
        "mean": float(values.mean()) if pairs else None,
        "pos": int((values > 1e-12).sum()),
        "neg": int((values < -1e-12).sum()),
    }
