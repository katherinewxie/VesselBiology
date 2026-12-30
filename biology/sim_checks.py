"""Post-validation discrete-null diagnostics. Does not alter any estimator or result."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from . import sim
from .stats import clean, read_plan, require, rng
from .stats_h20 import h20

FILES = (
    *sim.BASE_FILES,
    *sim.VALIDATION_FILES,
    "biology/geometry_arcs.py",
    "biology/sim_checks.py",
    "results/biology/synthetic/validation.json",
)


def attainable(scores, alpha):
    """Exact fraction rejecting when each tied score in turn is treated as observed.

    The plus-one test includes the observation itself. Every item in a tie group
    receives the rank at the group's lower end when ordered high-to-low.
    """
    scores = np.asarray(scores)
    require(scores.ndim == 1 and 0 < alpha < 1 and len(scores) > 1, "Bad rank experiment")
    _, counts = np.unique(scores, return_counts=True)
    ranks = counts[::-1].cumsum()
    passing = ranks[ranks <= alpha * len(scores) + 1e-12]
    return float(passing.max(initial=0) / len(scores))


def rejection_reference(probabilities, observed):
    """Poisson-binomial reference distribution conditional on each null draw bank."""
    p = np.asarray(probabilities, float)
    require(
        p.ndim == 1 and len(p) and np.all((0 <= p) & (p <= 1)) and 0 <= observed <= len(p),
        "Invalid null rejection counts",
    )
    mass = np.array([1.0])
    for x in p:
        mass = np.convolve(mass, [1 - x, x])
    require(np.isclose(mass.sum(), 1, atol=1e-11), "Lost probability mass")
    return {
        "cohorts": len(p),
        "observed": observed,
        "observed_rate": observed / len(p),
        "expected": float(p.sum()),
        "attainable_rate": float(p.mean()),
        "central_95_rejections": np.searchsorted(np.cumsum(mass), [0.025, 0.975]).tolist(),
        "probability_at_or_below_observed": float(mass[: observed + 1].sum()),
        "probability_at_or_above_observed": float(mass[observed:].sum()),
    }


def sign_size(n, alpha):
    return sum(math.comb(n, k) for k in range(n + 1) if binomtest(k, n).pvalue <= alpha) / 2**n


def reference(plan, record):
    """Replay the existing null, replacing the realized rank by all exchangeable ranks."""
    result = record["repeated"]
    seed = plan["simulation"]["independent_validation_seed"]
    n, draws = result["cohorts"], result["conditional_draws"]
    m, t, d = result["profiles"], result["t_cells"], result["h20_donors"]
    alpha, pairs = result["alpha"], result["pairs"]
    observed = result["null"]
    full, half = [], []
    for i in range(n):
        support = rng(seed, "support", i)
        labels = rng(seed, "conditional", i)
        scores = np.zeros(draws + 1, dtype=np.int64)
        for _ in range(d):
            cap = sim.ownership(m, support)
            y = sim.conditional(cap, t, draws + 1, labels)
            # Exact integer numerator for equal n_T across all synthetic donors.
            scores += np.sort(y, axis=1)[:, -((m + 4) // 5) :].sum(axis=1)
        p = float((scores >= scores[0]).mean())
        require(p == observed["p"]["h20"][i], "Replay of recorded null ranks differs")
        full.append(attainable(scores, alpha))
        half.append(attainable(scores, alpha / 2))
    h, h2 = np.array(full), np.array(half)
    s, s2 = sign_size(pairs, alpha), sign_size(pairs, alpha / 2)
    return {
        "matched_null_p_values": n,
        "ranks_per_cohort": draws + 1,
        "alpha": alpha,
        "untied_size": np.floor((draws + 1) * alpha) / (draws + 1),
        "attainable_h20_per_cohort": h,
        "attainable_h20_half_alpha_per_cohort": h2,
        "sign_exact_size": s,
        "sign_half_alpha_size": s2,
        "h20": rejection_reference(h, observed["raw_rejection"]["h20"]["reject"]),
        "paired": rejection_reference(np.full(n, s), observed["raw_rejection"]["paired"]["reject"]),
        "holm_h20": rejection_reference(h2 + (h - h2) * s2, observed["holm_rejection"]["h20"]["reject"]),
        "holm_paired": rejection_reference(
            s2 + (s - s2) * h2, observed["holm_rejection"]["paired"]["reject"]
        ),
        "holm_any": rejection_reference(h2 + s2 - h2 * s2, observed["any_holm_rejection"]["reject"]),
    }


def stress(plan, cutoffs):
    """Independent off-grid sensitivity at the selected minimum T-cell count."""
    cfg = plan["direction1"]["cutoffs"]
    seed = plan["simulation"]["independent_validation_seed"]
    t = cutoffs["min_t"]
    samples = cfg["scenarios_per_cell"]
    draws = cfg["draws_per_scenario"]
    rows = []
    for m in [*range(cutoffs["min_profiles"], 27), 30, 40, 50, 75, 100]:
        stats = []
        for i in range(samples):
            gen = rng(seed, "post_validation_off_grid", m, t, i)
            cap = sim.ownership(m, gen)
            shares = h20(sim.conditional(cap, t, draws, gen))
            q10, q90 = np.quantile(shares, [0.1, 0.9])
            stats.append((shares.mean(), (shares == 1).mean(), q90 - q10))
        means = np.mean(stats, axis=0)
        row = dict(zip(["mean_share", "saturation", "p90_p10_span"], means, strict=True))
        k = (m + 4) // 5
        rows.append(
            {
                "profiles": m,
                "t_cells": t,
                "ranked_profiles": k,
                "profile_fraction": k / m,
                "original_grid_count": m in cfg["profile_grid"],
                "satisfies_original_descriptive_limits": (
                    k >= cfg["minimum_ranked_profiles"]
                    and all(v <= cfg[f"max_{name}"] + 1e-14 for name, v in row.items())
                ),
                **row,
            }
        )
    return {
        "geometries_per_point": samples,
        "draws_per_geometry": draws,
        "total_draws": len(rows) * samples * draws,
        "rows": rows,
    }


def main():
    pins = sim.sources(FILES)
    plan = read_plan()
    record = json.loads((sim.OUT / "validation.json").read_text())
    require(
        record["synthetic_only"]
        and not record["patient_inference"]
        and record["status"] == "verified"
        and record["stage"] == "validate"
        and record["sources"] == sim.sources([*sim.BASE_FILES, *sim.VALIDATION_FILES])
        and record["arc_sources"] == sim.sources(["biology/geometry_arcs.py"]),
        "Stale validation",
    )
    diagnosis = {
        "schema": "arborst.stage2.diagnostics",
        "version": 1,
        "stage": "post_validation",
        "synthetic_only": True,
        "patient_inference": False,
        "changes_thresholds": False,
        "status": "verified",
        "sources": pins,
        "plan_sha256": pins["configs/biology.yaml"],
        "seed": plan["simulation"]["independent_validation_seed"],
        "reference": reference(plan, record),
        "off_grid": stress(plan, record["cutoffs"]),
    }
    require(pins == sim.sources(FILES), "Sources changed during diagnostics")
    out = sim.OUT / "diagnostics.json"
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(json.dumps(clean(diagnosis), indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(out)
    print(out.relative_to(sim.ROOT), diagnosis["reference"]["h20"], flush=True)


if __name__ == "__main__":
    main()
