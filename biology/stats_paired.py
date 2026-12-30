"""Donor-paired summaries for previously verified, independently qualified inputs."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import t

from .stats import check_table, donor_summary, require

FLAGS = (
    "therapy_verified",
    "site_verified",
    "time_verified",
    "tissue_ok",
    "batch_separable",
    "fold_verified",
)
MEASURES = ("t_per_mm", "wall_density", "t_density", "ccl19_density")
LOGS = (
    "log_t_per_mm",
    "log_wall_density",
    "log_t_density",
    "log_component_difference",
    "absolute_log_component_difference",
)


def jackknife(beta, deleted):
    """Donor delete-one SE and t-reference interval for a log rate ratio."""
    x = np.array(list(deleted.values()), float)
    require(len(x) >= 2 and np.isfinite(x).all() and np.isfinite(beta), "Invalid refits")
    df = len(x) - 1
    se = float(np.sqrt(df * np.mean((x - x.mean()) ** 2)))
    ci = beta + np.array([-1, 1]) * t.ppf(0.975, df) * se
    require(max(abs(beta), np.max(abs(x)), np.max(abs(ci))) < 700, "Unstable rate ratio")
    return {
        "rate_ratio": float(np.exp(beta)),
        "log_rate_ratio": float(beta),
        "delete_one_rr": {k: float(np.exp(v)) for k, v in deleted.items()},
        "jackknife_se": se,
        "interval": np.exp(ci).tolist() if se > 0 else None,
        "p": float(2 * t.sf(abs(beta) / se, df)) if se > 0 else None,
    }


def pooled_sections(frame, plan, *, synthetic=False, one_level=False):
    """Sum levels in a biopsy and biopsies in a donor-condition. Keep reasons for loss."""
    config = plan["direction2"]
    check_table(
        frame,
        ["section"],
        labels=["biopsy", "donor", "condition", "therapy", "fold"],
        numeric=["area_mm2", "length_mm", "band_area_mm2"],
        counts=["n_t", "n_t80", "level_order"],
        flags=FLAGS,
    )
    if "n_ccl19" in frame:
        check_table(frame[frame.n_ccl19.notna()], [], counts=["n_ccl19"])
    require(
        (frame.area_mm2 >= 0).all()
        and (frame.length_mm >= 0).all()
        and (frame.band_area_mm2 >= 0).all()
        and (frame.band_area_mm2 <= frame.area_mm2 + 1e-12).all()
        and (frame.n_t <= frame.n_t80).all(),
        "Invalid support or nested counts",
    )
    require(
        frame.groupby(["donor", "biopsy"]).condition.nunique().le(1).all(), "Mixed biopsy conditions"
    )
    if synthetic:
        require(frame.donor.astype(str).str.startswith("SYN-").all(), "Synthetic IDs required")
    candidates = sorted(set(frame.donor)) if synthetic else config["candidates"]
    changed = frame.groupby("donor").fold.nunique()
    exclusions = []
    keep = []
    for v in frame.itertuples(index=False):
        reasons = [flag for flag in FLAGS if not getattr(v, flag)]
        if v.donor in config["other_therapy"]:
            reasons.append("other_therapy")
        if v.donor not in candidates:
            reasons.append("outside_candidate_set")
        if v.therapy != "dupilumab":
            reasons.append("therapy_mismatch")
        if v.condition not in config["conditions"]:
            reasons.append("unplanned_condition")
        if changed.loc[v.donor] != 1:
            reasons.append("inconsistent_fold")
        if v.area_mm2 == 0:
            reasons.append("zero_area")
        if v.length_mm == 0 and v.n_t80 > 0:
            reasons.append("positive_counts_without_wall")
        if reasons:
            exclusions.append({"section": v.section, "donor": v.donor, "reasons": reasons})
        else:
            keep.append(v.section)
    group = frame[frame.section.isin(keep)].sort_values(["level_order", "section"]).copy()
    if one_level:
        duplicate = group.duplicated(["donor", "biopsy"])
        exclusions.extend(
            {"section": r.section, "donor": r.donor, "reasons": ["one_level"]}
            for r in group[duplicate].itertuples()
        )
        group = group[~duplicate]
    fields = ["area_mm2", "length_mm", "band_area_mm2", "n_t", "n_t80"]
    biopsies = group.groupby(["donor", "condition", "biopsy"], as_index=False)[fields].sum()
    pooled = []
    for (donor, condition), b in biopsies.groupby(["donor", "condition"]):
        sums = {k: b[k].sum().item() for k in fields}
        levels = group[(group.donor == donor) & (group.condition == condition)]
        a, length, cells = sums["area_mm2"], sums["length_mm"], sums["n_t"]
        area_band = sums["band_area_mm2"]
        c = int(levels.n_ccl19.sum()) if "n_ccl19" in levels and levels.n_ccl19.notna().all() else None
        z = {
            "donor": donor,
            "condition": condition,
            "n_sections": len(levels),
            "n_biopsies": len(b),
            "fold": levels.fold.iloc[0],
            **sums,
            "n_ccl19": c,
            "zero_length_sections": levels.loc[levels.length_mm.eq(0), "section"].tolist(),
            "wall_density": length / a,
            "t_density": cells / a,
            "t_per_mm": cells / length if length > 0 else None,
            "ccl19_density": c / area_band if c is not None and area_band > 0 else None,
            "identity_error": None,
        }
        if length > 0:
            err = abs(z["t_density"] - z["wall_density"] * z["t_per_mm"])
            require(err <= 1e-10 * max(1, z["t_density"]), "Pooled factorization failed")
            z["identity_error"] = float(err)
        pooled.append(z)
    return {
        "candidates": list(candidates),
        "pooled": pooled,
        "n_input_sections": len(frame),
        "n_selected_sections": len(group),
        "excluded_sections": exclusions,
    }


def pairs(table, after, before):
    index = {(r["donor"], r["condition"]): r for r in table["pooled"]}
    eligible = {}
    exclusions = {}
    for donor in table["candidates"]:
        missing = [c for c in [after, before] if (donor, c) not in index]
        if missing:
            exclusions[donor] = missing
        else:
            eligible[donor] = (index[donor, after], index[donor, before])
    return eligible, exclusions


def contrasts(table, after, before, plan):
    kept, missing = pairs(table, after, before)
    label = f"{after}_minus_{before}"
    values = {k: {} for k in (*MEASURES, *LOGS)}
    for donor, (a, b) in kept.items():
        for k in MEASURES:
            if a[k] is not None and b[k] is not None:
                values[k][donor] = a[k] - b[k]
        if min(a["n_t"], b["n_t"], a["length_mm"], b["length_mm"]) <= 0:
            continue
        for k in MEASURES[:3]:
            values[f"log_{k}"][donor] = float(np.log(a[k]) - np.log(b[k]))
        tchange = values["log_t_per_mm"][donor]
        lchange = values["log_wall_density"][donor]
        require(
            np.isclose(values["log_t_density"][donor], tchange + lchange, atol=1e-12, rtol=1e-12),
            "Log factorization failed",
        )
        values["log_component_difference"][donor] = tchange - lchange
        values["absolute_log_component_difference"][donor] = abs(tchange) - abs(lchange)
    details = {
        "after": after,
        "before": before,
        "n_complete": len(kept),
        "missing_conditions": missing,
        "zero_length": [d for d in kept if d not in values["t_per_mm"]],
        "zero_t_count": [d for d, (a, b) in kept.items() if min(a["n_t"], b["n_t"]) == 0],
        "unavailable_ccl19": [d for d in kept if d not in values["ccl19_density"]],
    }
    for k, v in values.items():
        details[k] = donor_summary(v, plan, f"{label}:{k}")
        # Only the planned contrasts are tested. Other intervals are descriptive.
        if (
            label != "week12_minus_lesion"
            and k != "t_per_mm"
            and not (label == "week12_minus_nonlesion" and k == "ccl19_density")
        ) or (
            label == "week12_minus_lesion"
            and k in {"log_t_per_mm", "log_wall_density", "log_t_density", "ccl19_density"}
        ):
            details[k]["p"] = None
    return details


def conditional_poisson(kept, plan):
    """Eliminate donor intercepts by conditioning on the sum of each pair's counts."""
    rows = []
    for name, (a, b) in kept.items():
        if min(a["length_mm"], b["length_mm"]) > 0 and a["n_t"] + b["n_t"] > 0:
            rows.append((name, a["n_t"], b["n_t"], np.log(a["length_mm"]) - np.log(b["length_mm"])))
    n = len(rows)
    result = {
        "n": n,
        "excluded": sorted(set(kept) - {x[0] for x in rows}),
        "rate_ratio": None,
        "interval": None,
        "status": "insufficient_informative_pairs",
    }
    if n < plan["primary"]["minimum_donors"]:
        return result

    def solve(items):
        a, b, offset = np.array([r[1:] for r in items], float).T
        require(a.sum() > 0 and b.sum() > 0, "separated_counts")
        return brentq(lambda beta: (a - (a + b) * expit(beta + offset)).sum(), -700, 700)

    try:
        out = jackknife(solve(rows), {r[0]: solve(rows[:i] + rows[i + 1 :]) for i, r in enumerate(rows)})
        out.pop("p")
        result.update(status="estimated", **out)
    except (ValueError, RuntimeError) as e:
        result["status"] = str(e)
    return result


def bias_sensitivity(kept, plan):
    """Week 12 measurement distortion relative to baseline, retaining true observed zeros."""
    out = []
    cfg = plan["direction2"]
    for eps in cfg["measurement_bias_fractions"]:
        for delta in cfg["band_error_scenarios"]:
            diffs = {}
            clipped = 0
            for d, (a, b) in kept.items():
                if min(a["length_mm"], b["length_mm"]) <= 0:
                    continue
                implied = a["n_t"] - delta * a["n_t80"]
                cells = np.clip(implied, 0, a["n_t80"])
                clipped += int(implied != cells)
                diffs[d] = cells * (1 + eps) / a["length_mm"] - b["t_per_mm"]
            effect = donor_summary(diffs, plan, "paired_bias", sign=False)
            out.append(
                {
                    "length_error": eps,
                    "band_error": delta,
                    "clipped": clipped,
                    "n": effect["n"],
                    "estimate": effect["estimate"],
                    "interval": effect["interval"],
                }
            )
    return out


def paired_analysis(frame, plan, *, synthetic=False):
    table = pooled_sections(frame, plan, synthetic=synthetic)
    cfg = plan["direction2"]
    kept, _ = pairs(table, *cfg["primary"])
    return {
        **table,
        "contrasts": {
            f"{a}_minus_{b}": contrasts(table, a, b, plan)
            for a, b in [cfg["primary"], *cfg["secondary"]]
        },
        "conditional_poisson": conditional_poisson(kept, plan),
        "bias_sensitivity": bias_sensitivity(kept, plan),
    }


def paired_sensitivity(frame, plan, key, *, synthetic=False):
    table = pooled_sections(frame, plan, synthetic=synthetic, one_level=key == "one_level")
    kept, _ = pairs(table, *plan["direction2"]["primary"])
    diffs = {
        d: a["t_per_mm"] - b["t_per_mm"]
        for d, (a, b) in kept.items()
        if a["t_per_mm"] is not None and b["t_per_mm"] is not None
    }
    return donor_summary(diffs, plan, "paired_sensitivity", sign=False)
