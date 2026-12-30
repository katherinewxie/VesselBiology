"""Prospective Stage II estimators. This module never opens any biological outcomes."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/biology.yaml"
REAL_GATE = ROOT / "configs/protocol.yaml"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_plan():
    plan = yaml.safe_load(PLAN.read_text())
    require(plan["schema"] == "arborst.stage2.analysis" and plan["version"] == 1, "Unknown plan")
    legacy = yaml.safe_load(REAL_GATE.read_text())["decision"]
    for k, value in legacy.items():
        if k.startswith(("min_", "max_", "smallest_")) or k in (
            "required_reference",
            "status_if_proxy",
            "differential_check",
        ):
            require(value == plan["gates"].get(k), f"Mismatch in frozen Stage I gate {k}")
    require(
        plan["primary"]["minimum_donors"] >= legacy["min_donors"]
        and plan["primary"]["family_size"] == 2
        and plan["direction1"]["permutations"] >= 999,
        "Invalid prospective settings",
    )
    return plan


def rng(seed, *keys):
    """Stable independent streams by section and analysis, independent of task order."""
    digest = hashlib.sha256()
    for item in (seed, *keys):
        val = str(item).encode("utf-8")
        digest.update(len(val).to_bytes(4, "big") + val)
    return np.random.default_rng(int.from_bytes(digest.digest()[:16], "little"))


def check_table(frame, keys, *, numeric=(), labels=(), counts=(), flags=()):
    needed = set(keys) | set(numeric) | set(labels) | set(counts) | set(flags)
    require(not (needed - set(frame)), f"Missing columns {sorted(needed - set(frame))}")
    if keys:
        require(not frame.duplicated(list(keys)).any(), f"Duplicate {keys}")
    for col in set(keys) | set(labels):
        require(
            frame[col].notna().all() and frame[col].astype(str).str.strip().ne("").all(),
            f"Missing {col}",
        )
    for col in set(numeric) | set(counts):
        values = frame[col].to_numpy(float)
        require(np.isfinite(values).all(), f"Nonfinite {col}")
        if col in counts:
            require(np.all((values >= 0) & (np.floor(values) == values)), f"Invalid count {col}")
    for col in flags:
        require(
            pd.api.types.is_bool_dtype(frame[col]) and not frame[col].isna().any(), f"Invalid flag {col}"
        )


def adjust(values, rule):
    """Reserve every planned slot, represent unavailable tests as null on return."""
    require(rule in {"holm", "bh"}, "Unknown multiplicity rule")
    raw = np.array([1.0 if x is None else float(x) for x in values.values()])
    require(len(raw) and np.all((0 <= raw) & (raw <= 1)), "Invalid p-value")
    order = np.argsort(raw, kind="stable")
    n = len(raw)
    if rule == "holm":
        out = np.maximum.accumulate((n - np.arange(n)) * raw[order])
    else:
        out = np.minimum.accumulate((n * raw[order] / np.arange(1, n + 1))[::-1])[::-1]
    corr = np.empty(n)
    corr[order] = np.minimum(out, 1.0)
    return {
        key: {
            "p_raw": raw[i].item() if x is not None else None,
            "adjusted": corr[i].item() if x is not None else None,
            "tested": x is not None,
        }
        for i, (key, x) in enumerate(values.items())
    }


def multiplicity(plan, h20_p, treatment_p, secondary):
    secondary_sets = plan["secondary"]["families"]
    require(not (set(secondary) - set(secondary_sets)), "Unplanned secondary family")
    for name, group in secondary.items():
        require(not (set(group) - set(secondary_sets[name])), "Unplanned secondary test")
    return {
        "holm": adjust({"excess_h20": h20_p, "week12_minus_lesion": treatment_p}, "holm"),
        "benjamini_hochberg": {
            group: adjust({key: secondary.get(group, {}).get(key) for key in members}, "bh")
            for group, members in secondary_sets.items()
        },
    }


def sign_test(values, atol=1e-12):
    x = np.asarray(values, float)
    require(x.ndim == 1 and np.isfinite(x).all() and atol >= 0, "Invalid paired differences")
    higher, lower = int((x > atol).sum()), int((x < -atol).sum())
    n = higher + lower
    # All ties have no direction and carry no evidence against the null.
    p = float(binomtest(higher, n).pvalue) if n else (1.0 if len(x) else None)
    return {"higher": higher, "lower": lower, "ties": int(len(x) - n), "informative": n, "p": p}


def donor_summary(values, plan, key, *, statistic="median", sign=True):
    """Patient-level estimates, intervals and influence; never resample nested rows."""
    names = sorted(values)
    x = np.array([values[name] for name in names], float)
    require(x.ndim == 1 and np.isfinite(x).all(), "Missing donor estimate")
    require(statistic in {"mean", "median"}, "Unknown statistic")
    rule = plan["primary"]
    n = len(x)
    testable = n >= rule["minimum_donors"]
    fn = np.mean if statistic == "mean" else np.median
    result = {
        "n": n,
        "statistic": statistic,
        "estimate": float(fn(x)) if n else None,
        "interval": None,
        "sufficient_donors": testable,
        "differences": dict(zip(names, x.tolist(), strict=True)),
        "delete_one": {},
        "p": None,
    }
    if sign:
        detail = sign_test(x, plan["direction2"]["tie_atol"])
        result.update(detail)
        if not testable:
            result["p"] = None
    if n >= 2:
        result["delete_one"] = {name: float(fn(np.delete(x, i))) for i, name in enumerate(names)}
    if testable:
        idx = rng(rule["seed"], key).integers(n, size=(rule["donor_resamples"], n))
        result["interval"] = np.quantile(fn(x[idx], axis=1), [0.025, 0.975]).tolist()
    return result


def paired_delta(before, after, plan, key):
    included = sorted(set(before) & set(after))
    result = donor_summary({d: after[d] - before[d] for d in included}, plan, key)
    result["missing_before"] = sorted(set(after) - set(before))
    result["missing_after"] = sorted(set(before) - set(after))
    return result


def donor_hierarchy(rows, arrays):
    """Average sections within biopsy, then biopsies within donor. Retain draw order."""
    require(len(rows) == len(arrays) and len(rows), "Unaligned or empty summaries")
    check_table(rows, ["section"], labels=["donor", "biopsy"])
    x = np.asarray(arrays, float)
    require(np.isfinite(x).all(), "Missing values in hierarchy")
    result = {}
    for donor, grouped in rows.reset_index(drop=True).groupby("donor", sort=True):
        means = [x[sub.index].mean(axis=0) for _, sub in grouped.groupby("biopsy", sort=True)]
        result[donor] = np.asarray(means).mean(axis=0)
    return result


def clean(value):
    """Convert scalar, vector and pandas summaries to strict JSON; reject infinities."""
    if isinstance(value, pd.DataFrame):
        return clean(value.to_dict("records"))
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, float):
        require(math.isfinite(value), "State missing quantities explicitly as None")
    return value
