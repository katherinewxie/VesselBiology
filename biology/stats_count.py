"""Background matching, exploratory count model, subtype and within-contour contrasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import digamma, expit, gammaln

from .stats import check_table, donor_hierarchy, donor_summary, require, rng
from .stats_h20 import upper_tail
from .stats_paired import jackknife


def background(profiles, shells, plan):
    """Match the 80–150 µm background by section, connected tissue and profile location."""
    keys = ["section", "profile_id"]
    check_table(profiles, keys, numeric=["depth_um", "appendage_um"], labels=["support_component"])
    check_table(shells, [*keys, "shell"], numeric=["area_um2"], counts=["n_t", "n_immune"])
    cfg = plan["direction1"]["strata"]
    df = profiles.copy()
    df["_depth"] = np.floor(df.depth_um / cfg["depth_um"])
    df["_appendage"] = df.appendage_um < cfg["appendage_cut_um"]
    match = ["section", "support_component", "_depth", "_appendage"]
    ring = shells[shells.shell == "80-150"]
    require((ring.area_um2 >= 0).all() and (ring.n_t <= ring.n_immune).all(), "Invalid background")
    use = ["area_um2", "n_t", "n_immune"]
    link = df[[*keys, *match[1:]]].merge(ring[[*keys, *use]], on=keys, validate="1:1")
    totals = link.groupby(match, as_index=False)[use].sum()
    totals["background_area_mm2"] = totals.area_um2 * 1e-6
    a = totals.background_area_mm2.where(totals.background_area_mm2 > 0)
    totals["background_t_mm2"] = totals.n_t / a
    totals["inflammation"] = totals.n_immune / a
    return df.merge(totals.drop(columns=use), on=match, how="left", validate="m:1").drop(
        columns=["_depth", "_appendage"]
    )


def _density_difference(data, high, low, plan, key):
    """Difference of pooled profile rates per section, aggregated within donor."""
    rows = []
    effects = []
    for section, g in data.groupby("section", sort=True):
        a = g.loc[high.loc[g.index]]
        b = g.loc[low.loc[g.index]]
        if a.empty or b.empty:
            continue
        effects.append(1e6 * (a.n_t.sum() / a.area_um2.sum() - b.n_t.sum() / b.area_um2.sum()))
        rows.append({"section": section, "donor": g.donor.iloc[0], "biopsy": g.biopsy.iloc[0]})
    values = donor_hierarchy(pd.DataFrame(rows), effects) if rows else {}
    return {**donor_summary(values, plan, key), "n_sections": len(rows), "units": "T cells/mm2"}


def subtype(data, plan):
    check_table(
        data, ["section", "profile_id"], numeric=["area_um2"], counts=["n_t"], labels=["donor", "biopsy"]
    )
    df = data[data.area_um2 > 0].reset_index(drop=True)
    if "subtype" not in df:
        return {"status": "subtype_unavailable", "p": None, "n": 0}
    return _density_difference(df, df.subtype.eq("venular"), df.subtype.eq("capillary"), plan, "subtype")


def _objective(theta, x, y, offset):
    """Negative NB2 log likelihood with gradient in beta and log(alpha)."""
    eta = offset + x @ theta[:-1]
    logr = -theta[-1]
    r = np.exp(logr)
    norm = np.logaddexp(logr, eta)
    logp = logr - norm
    likelihood = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * logp + y * (eta - norm)
    score = x.T @ (y - (y + r) * expit(eta - logr))
    dlogalpha = -r * np.sum(digamma(y + r) - digamma(r) + logp + 1 - (y + r) * np.exp(-norm))
    return -likelihood.sum(), -np.r_[score, dlogalpha]


def fit_nb2(x, y, offset, initial):
    """Maximum likelihood with a broad numerical guard on dispersion and log rates."""
    bounds = [(-35, 35)] * x.shape[1] + [(-10, 4)]
    fit = minimize(
        _objective,
        np.r_[initial, np.log(0.2)],
        args=(x, y, offset),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 600, "maxls": 50},
    )
    require(fit.success and np.isfinite(fit.fun) and np.isfinite(fit.x).all(), "nb2_nonconvergence")
    beta = fit.x[:-1]
    alpha = float(np.exp(fit.x[-1]))
    eta = offset + x @ beta
    require(abs(beta).max() < 34.99 and np.max(abs(eta)) < 40 and fit.x[-1] < 3.99, "nb2_unstable")
    mu = np.exp(eta)
    resid = (y - mu) / np.sqrt(mu + alpha * mu**2)
    return (
        beta,
        resid,
        {
            "converged": True,
            "iterations": int(fit.nit),
            "alpha": alpha,
            "near_poisson_boundary": bool(fit.x[-1] <= -9.99),
            "log_likelihood": float(-fit.fun),
            "pearson_dispersion": float(resid @ resid / (len(y) - len(beta))),
        },
    )


def _spatial(df, residual, k):
    """Row-standardized nearest-neighbor residual Moran diagnostic within each section."""
    vals = []
    for section, sub in df.reset_index(drop=True).groupby("section"):
        if len(sub) < 3:
            continue
        coords = sub[["x_um", "y_um"]].to_numpy(float)
        q = min(k, len(sub) - 1)
        z = residual[sub.index]
        z = z - z.mean()
        if z @ z <= 1e-20:
            continue
        idx = cKDTree(coords).query(coords, k=q + 1)[1]
        neighbors = np.array([v[v != i][:q] for i, v in enumerate(idx)])
        vals.append(
            {
                "section": section,
                "neighbors": q,
                "moran_i": float(z @ z[neighbors].mean(axis=1) / (z @ z)),
                "random_permutation_mean": float(-1 / (len(sub) - 1)),
            }
        )
    return vals


def _fit(df, cfg, iqr, diagnostics):
    # A fixed intercept for every nested section spans donor and biopsy intercepts.
    section = pd.get_dummies(df.section, dtype=float).to_numpy()
    states = pd.get_dummies(df.subtype, drop_first=True, dtype=float).to_numpy()
    require(states.shape[1] >= 1, "no_subtype_contrast")
    area = df.area_um2.to_numpy(float) * 1e-6
    y = df.n_t.to_numpy(float)
    offset = np.log(area)
    control = np.column_stack(
        [
            np.log1p(df.n_fibroblast.to_numpy() / area),
            df.depth_um,
            np.log(df.caliber_um),
            np.log1p(df.background_t_mm2),
            df.appendage_um,
        ]
    )
    scale = control.std(axis=0)
    require((scale > 1e-10).all(), "constant_covariate")
    control = (control - control.mean(axis=0)) / scale
    x = np.column_stack([(df.fraction - df.fraction.median()) / iqr, control, states, section])
    n, p = x.shape
    diagnostics.update(n_parameters=p, design_rank=int(np.linalg.matrix_rank(x)))
    require(n >= p * cfg["minimum_profiles_per_parameter"], "insufficient_profiles_per_parameter")
    require(diagnostics["design_rank"] == p, "rank_deficient")
    cond = float(np.linalg.cond(x))
    diagnostics.update(condition_number=cond if np.isfinite(cond) else None)
    require(cond <= cfg["maximum_design_condition_number"], "ill_conditioned")
    require((y @ section > 0).all(), "all_zero_section")
    initial = np.zeros(p)
    initial[-section.shape[1] :] = np.log((y @ section) / (area @ section))
    beta, residual, diag = fit_nb2(x, y, offset, initial)
    diagnostics.update(diag)
    require(diag["pearson_dispersion"] <= cfg["max_pearson_dispersion"], "poor_fit_dispersion")
    return float(beta[0]), residual


def count_model(data, plan, *, caliber_qualified, marker_verified):
    """Full adjusted association or the single prespecified unadjusted fallback."""
    cfg = plan["direction1"]["ccl19"]
    result = {
        "method": "unavailable",
        "p": None,
        "rate_ratio": None,
        "interval": None,
        "n_input": len(data),
        "n_complete": 0,
        "n_donors": 0,
        "diagnostics": {},
        "fallback": None,
        "reason": None,
    }
    if not marker_verified or not {"n_fibroblast", "n_ccl19"} <= set(data):
        return dict(result, reason="marker_or_identity_unverified")
    check_table(
        data,
        ["section", "profile_id"],
        numeric=["area_um2", "length_um"],
        labels=["donor", "biopsy", "fold"],
        counts=["n_t", "n_fibroblast", "n_ccl19"],
    )
    require((data.n_ccl19 <= data.n_fibroblast).all(), "Invalid fibroblast counts")
    require(
        data.groupby("section")[["donor", "biopsy", "fold"]].nunique().le(1).all().all()
        and data.groupby("donor").fold.nunique().le(1).all(),
        "Mixed section or fold",
    )
    keep = (data.area_um2 > 0) & (data.length_um > 0) & (data.n_fibroblast > 0)
    df = data[keep].reset_index(drop=True).copy()
    df["fraction"] = df.n_ccl19 / df.n_fibroblast
    result.update(no_fibroblasts=int((data.n_fibroblast == 0).sum()), n_supported=len(df))
    if df.empty:
        return dict(result, reason="no_profiles_with_fibroblasts")
    med = df.groupby("section").fraction.transform("median")
    fallback = _density_difference(df, df.fraction > med, df.fraction <= med, plan, "ccl19_fallback")
    result.update(fallback=fallback)
    cols = ["caliber_um", "subtype", "depth_um", "background_t_mm2", "appendage_um", "x_um", "y_um"]
    diag = result["diagnostics"]
    try:
        require(caliber_qualified, "caliber_unqualified")
        require(set(cols) <= set(df), "covariates_unavailable")
        complete = df.dropna(subset=cols).reset_index(drop=True)
        check_table(complete, [], numeric=[k for k in cols if k != "subtype"], labels=["subtype"])
        require(
            (complete.caliber_um > 0).all() and (complete.background_t_mm2 >= 0).all(),
            "invalid_covariates",
        )
        names = sorted(set(complete.donor))
        result.update(
            n_complete=len(complete), n_donors=len(names), missing_covariates=len(df) - len(complete)
        )
        require(len(names) >= plan["primary"]["minimum_donors"], "insufficient_complete_donors")
        iqr = float(np.diff(np.quantile(complete.fraction, [0.25, 0.75]))[0])
        result["fraction_iqr"] = iqr
        require(iqr > 1e-10, "zero_iqr")
        beta, residual = _fit(complete, cfg, iqr, diag)
        diag["spatial"] = _spatial(complete, residual, cfg["residual_neighbors"])
        deleted = {}
        for d in names:
            deleted[d] = _fit(complete[complete.donor != d], cfg, iqr, {})[0]
        fit = jackknife(beta, deleted)
        require(fit["p"] is not None, "degenerate_jackknife")
        result.update(method="NB2", **fit)
        # Keep the simpler contrast descriptive when the adjusted model is available.
        result["fallback"]["p"] = None
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        result.update(method="within_section_split", reason=str(e), p=fallback["p"])
    return result


def arc_test(data, plan, *, segments_qualified):
    """Circularly rotate stromal density along closed equal-length sectors per profile."""
    result = {
        "p": None,
        "estimate": None,
        "n_donors": 0,
        "n_profiles": 0,
        "n_excluded": 0,
        "status": "unqualified",
    }
    if not segments_qualified:
        return result
    check_table(
        data,
        ["section", "profile_id", "arc"],
        labels=["donor", "biopsy"],
        counts=["n_t", "n_ccl19", "arc"],
        numeric=["area_um2", "length_um"],
        flags=["truncated", "closed"],
    )
    draws = plan["direction1"]["permutations"]
    sections = []
    statistics = []
    for section, sub in data.groupby("section"):
        vectors = []
        for pid, g in sub.groupby("profile_id"):
            g = g.sort_values("arc")
            size = len(g)
            if (
                g.truncated.any()
                or not g.closed.all()
                or size < 3
                or not np.array_equal(g.arc, np.arange(size))
                or (g.area_um2 <= 0).any()
                or (g.length_um <= 0).any()
                or not np.allclose(g.length_um, g.length_um.iloc[0])
            ):
                result["n_excluded"] += 1
                continue
            z = np.stack([g[k].to_numpy() / g.area_um2.to_numpy() for k in ("n_t", "n_ccl19")])
            z -= z.mean(axis=1, keepdims=True)
            scales = np.linalg.norm(z, axis=1)
            if (scales < 1e-14).any():
                result["n_excluded"] += 1
                continue
            a, b = z / scales[:, None]
            correlation = np.array([a @ np.roll(b, shift) for shift in range(size)])
            gen = rng(plan["primary"]["seed"], "arcs", section, pid)
            vectors.append(np.r_[correlation[0], correlation[gen.integers(size, size=draws)]])
        if vectors:
            sections.append(
                {"section": section, "donor": sub.donor.iloc[0], "biopsy": sub.biopsy.iloc[0]}
            )
            statistics.append(np.mean(vectors, axis=0))
            result["n_profiles"] += len(vectors)
    if not sections:
        return dict(result, status="no_informative_arcs")
    by_donor = donor_hierarchy(pd.DataFrame(sections), statistics)
    group = np.mean(list(by_donor.values()), axis=0)
    d = donor_summary({k: v[0] for k, v in by_donor.items()}, plan, "arcs", statistic="mean", sign=False)
    result.update(
        status="insufficient_support",
        estimate=d["estimate"],
        interval=d["interval"],
        n_donors=d["n"],
        n_sections=len(sections),
        draws=draws,
        null_mean=float(group[1:].mean()),
        delete_one=d["delete_one"],
    )
    if d["sufficient_donors"] and draws >= 999 and np.ptp(group[1:]) > 0:
        result.update(status="tested", p=float(upper_tail(group[0], group[1:])))
    return result
