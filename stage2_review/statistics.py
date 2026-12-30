"""Shared estimators. Independent observations in every sign test are people."""

from functools import lru_cache
from math import comb

import numpy as np

from arborst.common import require


def adjust(p, method="holm"):
    """Step-down Holm or Benjamini–Hochberg adjustment with missing slots retained."""
    p = np.asarray(p, float)
    require(p.ndim == 1 and np.all(np.isnan(p) | ((p >= 0) & (p <= 1))), "Invalid p-value")
    missing = np.isnan(p)
    v = np.where(missing, 1, p)
    order = np.argsort(v, kind="stable")
    n = len(v)
    if method == "holm":
        values = np.maximum.accumulate(v[order] * np.arange(n, 0, -1))
    elif method == "bh":
        values = np.minimum.accumulate((v[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    else:
        raise ValueError(method)
    out = np.ones(n, float)
    out[order] = np.minimum(1, values)
    out[missing] = np.nan
    return out


def sign_p(pos, neg):
    n = pos + neg
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n) if n else None


@lru_cache(maxsize=64)
def draws(n, size=20000, seed=23917):
    return np.random.default_rng(seed).integers(0, n, (size, n))


def summarize(values):
    z = np.asarray(values, float)
    require(z.ndim == 1 and np.isfinite(z).all(), "Invalid donor contrast")
    n = len(z)
    pos, neg = int((z > 1e-12).sum()), int((z < -1e-12).sum())
    row = {
        "n": n,
        "positive": pos,
        "negative": neg,
        "ties": n - pos - neg,
        "mean": None,
        "lo": None,
        "hi": None,
        "p_sign": sign_p(pos, neg),
        "omit_min": None,
        "omit_max": None,
    }
    if n:
        row["mean"] = float(z.mean())
    if n > 1:
        lo, hi = np.quantile(z[draws(n)].mean(axis=1), [0.025, 0.975])
        leave = (z.sum() - z) / (n - 1)
        row.update(lo=float(lo), hi=float(hi), omit_min=float(leave.min()), omit_max=float(leave.max()))
    return row


@lru_cache(maxsize=16)
def signs(n):
    require(0 < n <= 19, "Unexpected signed sample size")
    return (1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)).astype(np.int8)


def flip(z):
    z = np.asarray(z, float)
    return float((np.abs(signs(len(z)) @ z) >= abs(z.sum()) - 1e-12 * len(z)).mean())


def rounded(actual, reported, digits=5):
    """Compare a number before rounding with a decimal rounded to significant figures."""
    actual, reported = np.broadcast_arrays(np.asarray(actual, float), np.asarray(reported, float))
    scale = np.maximum(1e-12, np.abs(reported))
    unit = 10.0 ** (np.floor(np.log10(scale)) + 1 - digits)
    return (
        (abs(actual - reported) <= 0.501 * unit + 1e-12) | (np.isnan(actual) & np.isnan(reported))
    ).all()
