"""Matched composition contrasts for centroid checks, with donor-level uncertainty."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from arborst.common import require

SEED = 989230
BOOT = 20000


def match(left, right, event, strata):
    """Difference in standardized proportions on common support within one sample.

    The two exposure groups get exactly the same mixture of strata. The
    contribution of a stratum is n1*n0/(n1+n0). An unmatched stratum receives
    zero weight. A zero event count in either exposed group is retained.
    """
    left, right, event = (np.asarray(v) for v in (left, right, event))
    strata = np.asarray(strata)
    require(
        left.shape == right.shape == event.shape == (len(strata),)
        and left.dtype == right.dtype == event.dtype == bool
        and not (left & right).any()
        and strata.ndim == 2
        and np.isfinite(strata).all(),
        "Invalid contrast",
    )
    _, group = np.unique(strata, axis=0, return_inverse=True)
    k = int(group.max(initial=-1)) + 1
    a, b, x, y = (np.bincount(group[z], minlength=k) for z in (left, right, left & event, right & event))
    paired = (a > 0) & (b > 0)
    counts = {
        "eligible": int(left.sum() + right.sum()),
        "matched_left": int(a[paired].sum()),
        "matched_right": int(b[paired].sum()),
        "matched_events_left": int(x[paired].sum()),
        "matched_events_right": int(y[paired].sum()),
        "matched_strata": int(paired.sum()),
    }
    if not paired.any():
        return {**counts, "overlap": 0.0, "left": None, "right": None, "delta": None}
    a, b, x, y = (v[paired] for v in (a, b, x, y))
    w = a * b / (a + b)
    p1 = float(np.average(x / a, weights=w))
    p0 = float(np.average(y / b, weights=w))
    return {**counts, "overlap": float(w.sum()), "left": p1, "right": p0, "delta": p1 - p0}


def average(rows, minimum_overlap):
    """Reduce per-sample matched fractions to a single estimate per donor."""
    grouped = defaultdict(list)
    for row in rows:
        if row["overlap"] >= minimum_overlap and row["delta"] is not None:
            grouped[row["donor"]].append(row)
    paired = []
    for donor in sorted(grouped):
        g = grouped[donor]
        require(len({r["group"] for r in g}) == len({r["run"] for r in g}) == 1, "Crossed donors")
        paired.append(
            {
                "donor": donor,
                "group": g[0]["group"],
                "run": g[0]["run"],
                "samples": len(g),
                "left": float(np.mean([r["left"] for r in g])),
                "right": float(np.mean([r["right"] for r in g])),
                "delta": float(np.mean([r["delta"] for r in g])),
                **{
                    key: sum(r[key] for r in g)
                    for key in (
                        "eligible",
                        "matched_left",
                        "matched_right",
                        "matched_events_left",
                        "matched_events_right",
                        "matched_strata",
                    )
                },
            }
        )
    return paired


def leave_one(values, labels):
    """Range of means after removing all observations with the indicated label."""
    unique = np.unique(labels)
    if len(unique) < 2:
        return None
    changed = [float(np.mean(values[labels != u])) for u in unique]
    return [min(changed), max(changed)]


def summarize(rows, minimum_overlap, uncertainty=False):
    """Always weight contributing donors equally regardless of cell yield."""
    donors = average(rows, minimum_overlap)
    out = {
        "donors_in_scope": len({r["donor"] for r in rows}),
        "samples_in_scope": len(rows),
        "n": len(donors),
        "samples": sum(r["samples"] for r in donors),
        "matched_left": sum(r["matched_left"] for r in donors),
        "matched_right": sum(r["matched_right"] for r in donors),
        "eligible": sum(r["eligible"] for r in donors),
        "eligible_in_scope": sum(r["eligible"] for r in rows),
        "left": None,
        "right": None,
        "delta": None,
        "positive": 0,
        "negative": 0,
        "ties": 0,
    }
    if not donors:
        return out
    value = np.array([r["delta"] for r in donors], dtype=float)
    positive = int((value > 1e-12).sum())
    negative = int((value < -1e-12).sum())
    informative = positive + negative
    out.update(
        left=float(np.mean([r["left"] for r in donors])),
        right=float(np.mean([r["right"] for r in donors])),
        delta=float(value.mean()),
        positive=positive,
        negative=negative,
        ties=len(value) - informative,
    )
    if uncertainty:
        runs = np.array([r["run"] for r in donors])
        out.update(
            sign_p=float(binomtest(positive, informative).pvalue) if informative else None,
            leave_donor=leave_one(value, np.arange(len(value))),
            leave_run=leave_one(value, runs),
            runs=len(np.unique(runs)),
            interval=None,
            values=[{k: r[k] for k in ("donor", "group", "left", "right", "delta")} for r in donors],
        )
        if len(value) >= 2:
            samples = np.random.default_rng(SEED).choice(value, (BOOT, len(value))).mean(axis=1)
            out["interval"] = np.quantile(samples, [0.025, 0.975]).tolist()
    return out


def holm(p):
    """Two-sided sign-test multiplicity, preserving empty slots."""
    require(bool(p), "No hypotheses")
    ordered = sorted((v if v is not None else 1.0, name) for name, v in p.items())
    largest = 0.0
    corrected = {}
    for i, (v, name) in enumerate(ordered):
        require(np.isfinite(v) and 0 <= v <= 1, "Bad p value")
        largest = max(largest, min(1.0, (len(p) - i) * v))
        corrected[name] = largest if p[name] is not None else None
    return corrected
