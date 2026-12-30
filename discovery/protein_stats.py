"""Matched rank contrasts and label agreement for continuous immune stains."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from arborst.common import require

from . import protein, stats

STUDY = ("cd3e", "cd45")
SHIFT_KEYS = [k for k in protein.OFFSETS if k]
AGREEMENT = {
    "atlas_t": ("cd3e", "t_cell"),
    "rna_t": ("cd3e", "rna_t"),
    "atlas_immune": ("cd45", "immune"),
}


def percentile(values):
    """Within-section mid-distribution function. Retain missing support."""
    values = np.asarray(values, dtype=float)
    require(values.ndim == 1 and not np.isinf(values).any(), "Invalid protein values")
    good = np.isfinite(values)
    result = np.full(len(values), np.nan)
    if good.any():
        result[good] = (rankdata(values[good], method="average") - 0.5) / good.sum()
    return result


def protein_auc(values, outcome):
    """AUC by concordant pairs. Count ties by half and retain unavailable strata."""
    values, outcome = np.asarray(values), np.asarray(outcome)
    require(
        outcome.dtype == bool
        and values.ndim == 1
        and outcome.shape == values.shape
        and np.isfinite(values).all(),
        "Missing label or signal in AUC",
    )
    n = outcome.sum()
    if n in (0, len(values)):
        return None
    return float((rankdata(values)[outcome].sum() - n * (n + 1) / 2) / (n * (len(values) - n)))


def conditional_auc(left, right, values, strata):
    """Matched near>far probability using the overlap weights of the primary contrast.

    Within a stratum, the mean-rank difference divided by its combined
    sample size equals the Mann–Whitney probability minus one half.
    """
    left, right, x, strata = map(np.asarray, (left, right, values, strata))
    subset = left | right
    frame = pd.DataFrame({"x": x[subset], "stratum": strata[subset]})
    grouped = frame.groupby("stratum", sort=False)["x"]
    local = np.full(len(x), np.nan)
    local[subset] = (grouped.rank(method="average") - 0.5) / grouped.transform("size")
    res = stats.match(left, right, local, strata)
    if res["delta"] is None:
        return None
    # Round-off near 0 or 1 can occur for perfectly separated strata.
    p = 0.5 + res["delta"]
    require(-1e-12 <= p <= 1 + 1e-12, "Invalid matched concordance")
    return min(max(p, 0.0), 1.0)


def radial_groups(t, dapi_bins=None):
    args = [t.support_component, t.depth, np.floor(t.x_um / 250), np.floor(t.y_um / 250)]
    if dapi_bins is not None:
        args.append(dapi_bins)
    return stats.codes(*args)


def profile_contrast(t, values, adhesion=False):
    """Descriptive only. Match the original RNA contrast support, with all non-inputs."""
    d = t.distance_um.to_numpy()
    eligible = (d > 0) & (d <= 40) & np.isfinite(values) & t.n_src.gt(0).to_numpy()
    columns = [
        t.support_component,
        t.depth,
        np.floor(t.x_um / 500),
        np.floor(t.y_um / 500),
        np.ceil(d / 10),
    ]
    if adhesion:
        positive = t.adhesion.ge(1).to_numpy()
        negative = ~positive
        columns.append(t.n_src)
    else:
        positive = t["type"].eq(3).to_numpy()
        negative = t["type"].eq(4).to_numpy()
    return stats.match(positive & eligible, negative & eligible, values, stats.codes(*columns))


def radial(t, values, key, omit=0):
    d = t.distance_um.to_numpy()
    require((d > 0).all() and np.isfinite(d).all(), "Invalid outer-wall distances")
    a = (d > omit) & (d <= 20) & np.isfinite(values)
    b = (d > 40) & (d <= 80) & np.isfinite(values)
    return stats.match(a, b, values, key), a, b


def section(t):
    """Return matched summaries for a single section. No cell-level inference."""
    require(not t.input_blood.any(), "Vascular inputs cannot contribute outcomes")
    key = radial_groups(t)
    bins = np.digitize(percentile(t.dapi), [0.2, 0.4, 0.6, 0.8])
    dapi_key = radial_groups(t, bins)
    results = {}
    for channel in protein.CHANNELS:
        arr = t[channel].to_numpy(float)
        shifted = t[[f"{channel}_s{k}" for k in SHIFT_KEYS]].to_numpy(float)
        common = np.isfinite(arr) & np.isfinite(shifted).all(axis=1)
        score = percentile(arr)
        primary, a, b = radial(t, score, key)
        primary["auc"] = conditional_auc(a, b, arr, key)
        results[channel] = {"primary": primary}
        if channel not in STUDY:
            continue
        # Rank each offset separately on identical tissue support. Match() is
        # linear in the outcome when the contributing rows do not change.
        ref = percentile(np.where(common, arr, np.nan))
        control = np.mean([percentile(np.where(common, z, np.nan)) for z in shifted.T], axis=0)
        results[channel].update(
            {
                "r2": radial(t, percentile(t[channel + "_r2"]), key)[0],
                "r6": radial(t, percentile(t[channel + "_r6"]), key)[0],
                "omit5": radial(t, score, key, omit=5)[0],
                "match_dapi": radial(t, score, dapi_key)[0],
                "shift_common": radial(t, ref, key)[0],
                "shift40": radial(t, control, key)[0],
                "type": profile_contrast(t, score),
                "adhesion": profile_contrast(t, score, adhesion=True),
            }
        )
    return results


def agreement(t):
    result = {}
    for name, (marker, label) in AGREEMENT.items():
        arr = t[marker].to_numpy(float)
        selected = t[label].to_numpy(bool)
        keep = np.isfinite(arr)
        if name.startswith("atlas"):
            keep &= t.matched.to_numpy(bool)
        shifted = t[[f"{marker}_s{i}" for i in SHIFT_KEYS]].to_numpy(float)
        common = keep & np.isfinite(shifted).all(axis=1)
        ref = protein_auc(arr[common], selected[common])
        result[name] = {
            "all": protein_auc(arr[keep], selected[keep]),
            "positive": int(selected[keep].sum()),
            "negative": int((~selected[keep]).sum()),
            "shift_common": ref,
            "shift_positive": int(selected[common].sum()),
            "shift_negative": int((~selected[common]).sum()),
            "shift40": None
            if ref is None
            else float(np.mean([protein_auc(z[common], selected[common]) for z in shifted.T])),
        }
    return result


def by_donor(values):
    """Summarize finite AUC values at equal section and donor weights."""
    groups = {}
    for donor, value in values:
        if value is not None:
            require(0 <= value <= 1, "Invalid probability")
            groups.setdefault(donor, []).append(value)
    means = [float(np.mean(v)) for v in groups.values()]
    return {
        "n": len(means),
        "sections": sum(len(v) for v in groups.values()),
        "mean": float(np.mean(means)) if means else None,
        "range": [min(means), max(means)] if means else None,
        "above_half": sum(x > 0.5 for x in means),
    }


def merge(rows):
    """Keep all tests, donors and controls, with exact signs and two-marker Holm."""

    def blocks(marker, key="primary"):
        return [{**r["unit"], **r["assays"][marker][key]} for r in rows]

    markers = {}
    for marker in STUDY:
        primary = blocks(marker)
        sensitivity = {
            key: stats.summarize(blocks(marker, key), full=False)
            for key in rows[0]["assays"][marker]
            if key != "primary"
        }
        for field, value in (("condition", "AD_Lesional"), ("scan", "S1"), ("scan", "S2")):
            sensitivity[value] = stats.summarize([r for r in primary if r[field] == value], full=False)
        markers[marker] = {
            "primary": stats.summarize(primary),
            "auc": by_donor((r["donor"], r["auc"]) for r in primary if r["weight"] >= 5),
            "sensitivity": sensitivity,
        }
    adjusted = stats.adjust({k: m["primary"]["sign"] for k, m in markers.items()})
    for k, m in markers.items():
        m["primary"]["holm"] = adjusted[k]["holm"]
    qc = {}
    for name in AGREEMENT:
        qc[name] = {
            k: by_donor((r["unit"]["donor"], r["agreement"][name][k]) for r in rows)
            for k in ("all", "shift_common", "shift40")
        }
        for k in ("positive", "negative", "shift_positive", "shift_negative"):
            qc[name][k] = sum(r["agreement"][name][k] for r in rows)
    return {
        "markers": markers,
        "agreement": qc,
        "dapi": stats.summarize(blocks("dapi"), full=False),
    }
