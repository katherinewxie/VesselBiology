"""Paired donor uncertainty, nested comparisons and differential error diagnostics."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from .common import require
from .estimates import FOCUS, ID

SCOPE = ["design", "sample", "lineage"]
KEY = [*SCOPE, "method", "variant"]
CONTRASTS = [
    ("B", "A"),
    ("C", "B"),
    ("C", "A"),
    ("A", "union"),
    ("B", "dapi_only"),
    ("B", "masks_only"),
    ("structural", "B"),
    ("rna", "B"),
    ("C", "structural"),
    ("C", "rna"),
    ("policy", "A"),
    ("policy", "B"),
    ("policy", "C"),
]
DIAGNOSTICS = [
    "boundary_f1_5um",
    "instance_f1_50",
    "relative_length_error",
    "band_signed_bias",
    "band_agreement",
    "known_fraction",
    "abstained_fraction",
    "wall_dice",
]


@lru_cache(maxsize=32)
def draws(n, reps, seed):
    """Rows index donors in lexicographic order, never sections, seeds or fields."""
    a = np.random.default_rng(seed).integers(0, n, size=(reps, n))
    a.setflags(write=False)
    return a


def bootstrap(values, metrics, stat="mean"):
    values = np.asarray(values, float)
    require(values.ndim == 1 and not np.isinf(values).any(), "Donor values must be finite or missing")
    require(stat in ("mean", "median"), "Unknown summary")
    x = values[np.isfinite(values)]
    n = len(x)
    agg = np.mean if stat == "mean" else np.median
    est = float(agg(x)) if n else np.nan
    lo = hi = np.nan
    if n > 1:
        a = draws(n, metrics["bootstrap_replicates"], metrics["bootstrap_seed"])
        lo, hi = np.quantile(agg(x[a], axis=1), [0.025, 0.975])
    return dict(
        estimate=est,
        lower=lo,
        upper=hi,
        n_donors=n,
        n_in_scope=len(values),
        statistic=stat,
        n_bootstrap=metrics["bootstrap_replicates"] if n > 1 else 0,
    )


def influence(values, estimate, stat):
    """Deletion influence = estimate without donor minus the full estimate."""
    x = np.asarray(values, float)
    finite = np.isfinite(x)
    remain = np.full(len(x), np.nan)
    if finite.sum() > 1:
        if stat == "mean":
            remain[finite] = (x[finite].sum() - x[finite]) / (finite.sum() - 1)
        else:
            for i in np.flatnonzero(finite):
                remain[i] = np.median(x[finite & (np.arange(len(x)) != i)])
    return remain, remain - estimate


def status(n, decision):
    if n < 2:
        return "no_interval"
    if n < decision["min_donors_per_stratum"]:
        return "below_stratum_floor"
    return "small_sample" if n < decision["min_donors"] else "descriptive"


def contrasts(donors):
    """Pair within design, sample, lineage and donor before computing any interval."""
    require(set(donors.role) == {"test"}, "Resampling can only use held-out donors")
    require(not donors.duplicated([*KEY, "donor"]).any(), "More than one summary per donor")
    values = [c for c in donors if c not in ID]
    pieces = []
    for _, g in donors.groupby(SCOPE):
        models = {
            (m, v): a.set_index("donor").sort_index() for (m, v), a in g.groupby(["method", "variant"])
        }
        for (method, v), a in models.items():
            same = {"kind": "method", "comparator": "", "reference_variant": ""}
            pieces.append(a.reset_index().assign(**same))
            if v != "base":
                if v == "control":
                    continue
                prev = (
                    "control"
                    if method in ("B", "C")
                    and v in ("scale", "call_dropout", "smoothing", "rna_thinning")
                    else "base"
                )
                alternatives = [("sensitivity", method, prev)]
            else:
                alternatives = [("paired", right, "base") for left, right in CONTRASTS if method == left]
            for kind, right, variant in alternatives:
                if (right, variant) not in models:
                    require(kind != "sensitivity", "Missing matched control")
                    continue
                b = models[right, variant]
                require(a.index.equals(b.index) and (a.fold == b.fold).all(), "Unpaired methods")
                z = a[ID[:-1]].copy()
                z["kind"] = kind
                z["comparator"] = right
                z["reference_variant"] = variant
                pieces.append(pd.concat([z, a[values] - b[values]], axis=1).reset_index())
    return pd.concat(pieces, ignore_index=True), values


def summarize(donors, cfg):
    """Give the estimand, its interval, and every donor's paired influence."""
    groups = [*KEY, "kind", "comparator", "reference_variant"]
    all_rows, values = contrasts(donors)
    summary = []
    deletion = []
    for key, g in all_rows.groupby(groups, sort=True):
        common = dict(zip(groups, key, strict=True))
        g = g.sort_values("donor")
        names = g.donor.to_numpy()
        folds = g.fold.to_numpy()
        core = common["variant"] == "base" and common["kind"] == "method"
        full = core or (
            common["kind"] == "paired"
            and (common["method"], common["comparator"]) in [("B", "A"), ("C", "B")]
        )
        for metric in values if full else FOCUS:
            x = g[metric].to_numpy(float)
            stats = (
                ["mean", "median"] if metric == "absolute_relative_length_error" and core else ["mean"]
            )
            for stat in stats:
                r = bootstrap(x, cfg["metrics"], stat)
                flags = status(r["n_donors"], cfg["decision"])
                summary.append({**common, "metric": metric, **r, "precision": flags})
                loo, delta = influence(x, r["estimate"], stat)
                for donor, fold, point, omitted, diff in zip(names, folds, x, loo, delta, strict=True):
                    deletion.append(
                        {
                            **common,
                            "metric": metric,
                            "statistic": stat,
                            "donor": donor,
                            "fold": fold,
                            "value": point,
                            "without_donor": omitted,
                            "change": diff,
                        }
                    )
    return pd.DataFrame(summary), pd.DataFrame(deletion)


def summarize_strata(table, cfg, metrics):
    groups = [*KEY, "factor", "level"]
    rows = []
    for key, g in table.groupby(groups):
        require(g.donor.is_unique, "Repeated donor in stratum")
        group = dict(zip(groups, key, strict=True))
        g = g.sort_values("donor")
        for m in metrics:
            r = bootstrap(g[m], cfg["metrics"])
            rows.append(
                {
                    **group,
                    "metric": m,
                    **r,
                    "n_fields": g.n_fields.sum(),
                    "precision": status(r["n_donors"], cfg["decision"]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            *groups,
            "metric",
            "estimate",
            "lower",
            "upper",
            "n_donors",
            "n_in_scope",
            "statistic",
            "n_bootstrap",
            "n_fields",
            "precision",
        ],
    )


def difference(left, right, cfg, *, paired=False):
    """Preserve donor overlap. A within-donor contrast uses complete pairs only."""
    require(left.index.is_unique and right.index.is_unique, "Unpooled donor in comparison")
    if paired:
        valid = left.index[np.isfinite(left)].intersection(right.index[np.isfinite(right)])
        left, right = left.reindex(valid), right.reindex(valid)
    union = left.index.union(right.index).sort_values()
    x = left.reindex(union).to_numpy(float)
    y = right.reindex(union).to_numpy(float)
    i, j = np.isfinite(x), np.isfinite(y)
    point = x[i].mean() - y[j].mean() if i.any() and j.any() else np.nan
    lower = upper = np.nan
    num = 0
    if min(i.sum(), j.sum()) >= 2:
        b = draws(len(union), cfg["metrics"]["bootstrap_replicates"], cfg["metrics"]["bootstrap_seed"])
        nx, ny = i[b].sum(1), j[b].sum(1)
        valid = (nx > 0) & (ny > 0)
        num = int(valid.sum())
        left_mean = np.nansum(x[b], 1)[valid] / nx[valid]
        right_mean = np.nansum(y[b], 1)[valid] / ny[valid]
        if num:
            lower, upper = np.quantile(left_mean - right_mean, [0.025, 0.975])
    return dict(
        estimate=point,
        lower=lower,
        upper=upper,
        n_left=int(i.sum()),
        n_right=int(j.sum()),
        n_both=int((i & j).sum()),
        n_scope=len(union),
        n_bootstrap=num,
    )


def differential(strata, cfg):
    """Technical signed-error differences only. Small or nonidentifiable contrasts cannot clear a gate."""
    d = cfg["decision"]
    limits = {
        "relative_length_error": d["max_condition_length_bias_difference"],
        "band_signed_bias": d["max_condition_band_bias_difference"],
    }
    rows = []
    groups = ["design", "sample", "lineage", "method", "factor"]
    use = strata[strata["sample"].eq("primary")]
    for key, g in use.groupby(groups):
        group = dict(zip(groups, key, strict=True))
        for (a, left), (b, right) in combinations(g.groupby("level"), 2):
            for m in DIAGNOSTICS:
                paired = group["factor"] == "immune_context" and {a, b} == {
                    "above_median",
                    "at_or_below_median",
                }
                r = difference(
                    left.set_index("donor")[m], right.set_index("donor")[m], cfg, paired=paired
                )
                limit = limits.get(m, np.nan) if group["factor"] == "condition" else np.nan
                state = "descriptive"
                if min(r["n_left"], r["n_right"]) < d["min_donors_per_stratum"] or not np.isfinite(
                    r["lower"]
                ):
                    state = "insufficient"
                elif np.isfinite(limit):
                    state = (
                        "within"
                        if -limit <= r["lower"] and r["upper"] <= limit
                        else "outside_or_uncertain"
                    )
                rows.append(
                    {
                        **group,
                        "left": a,
                        "right": b,
                        "metric": m,
                        "paired_only": paired,
                        **r,
                        "limit": limit,
                        "proxy_check": state,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            *groups,
            "left",
            "right",
            "metric",
            "paired_only",
            "estimate",
            "lower",
            "upper",
            "n_left",
            "n_right",
            "n_both",
            "n_scope",
            "n_bootstrap",
            "limit",
            "proxy_check",
        ],
    )


MEASURE_PAIRS = {
    "length_mm_per_mm2": "length_{}_mm_per_mm2",
    "count_per_mm2": "count_{}_per_mm2",
    "band_fraction": "band_fraction_{}",
    "caliber_um": "caliber_{}_um",
}


def agreement(donors):
    """Empirical donor differences and conventional descriptive agreement limits."""
    rows = []
    use = donors[donors.method.isin(["A", "B", "C", "union", "policy"]) & donors.variant.eq("base")]
    for key, g in use.groupby(KEY):
        require(g.donor.is_unique, "Repeated donor in measurement differences")
        names = dict(zip(KEY, key, strict=True))
        for measure, fmt in MEASURE_PAIRS.items():
            p, r = (g[fmt.format(k)] for k in ("pred", "ref"))
            delta = (p - r).dropna()
            n = len(delta)
            bias = float(delta.mean()) if n else np.nan
            half = 1.96 * float(delta.std(ddof=1)) if n > 1 else np.nan
            rows.append(
                dict(
                    **names,
                    measure=measure,
                    n_donors=n,
                    bias=bias,
                    lower_limit=bias - half,
                    upper_limit=bias + half,
                )
            )
    return pd.DataFrame(rows)
