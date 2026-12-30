"""Simulation-only Stage II CLI. Never reads tissue, clinical labels or measured cell identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest

from .stats import ROOT, adjust, clean, read_plan, require, rng
from .stats_h20 import draw_counts, h20, upper_tail

OUT = ROOT / "results/biology/synthetic"
BASE_FILES = (
    "configs/biology.yaml",
    "configs/protocol.yaml",
    "biology/stats.py",
    "biology/stats_h20.py",
    "biology/sim.py",
)
VALIDATION_FILES = (
    "biology/sim_demo.py",
    "biology/stats_count.py",
    "biology/stats_paired.py",
    "biology/geometry.py",
    "results/biology/synthetic/calibration.json",
)


def ownership(m, gen):
    """Two spatial strata, 120 immune cells each with heterogeneous ownership."""
    weights = gen.lognormal(0, 0.32, size=(2, m))
    return [gen.multinomial(120, w / w.sum()) for w in weights]


def conditional(capacity, n, draws, gen):
    return draw_counts(capacity[0], n // 2, draws, gen) + draw_counts(
        capacity[1], n - n // 2, draws, gen
    )


def select_cutoffs(rows, cfg):
    """Pick the least restrictive point in an all-passing upper-right rectangle."""
    grid = {(r["profiles"], r["t_cells"]): r for r in rows}
    ps, ts = cfg["profile_grid"], cfg["t_grid"]
    require(len(rows) == len(grid) == len(ps) * len(ts), "Incomplete or duplicate grid")
    eligible = []
    for i, m in enumerate(ps):
        for j, n in enumerate(ts):
            row = grid[m, n]
            row["all_larger_pass"] = all(grid[u, v]["passes"] for u in ps[i:] for v in ts[j:])
            if row["all_larger_pass"]:
                eligible.append((i + j, n, m))
    if not eligible:
        return None
    _, n, m = min(eligible)
    return {"min_profiles": m, "min_t": n}


def calibrate(plan):
    cfg = plan["direction1"]["cutoffs"]
    scenarios, draws = cfg["scenarios_per_cell"], cfg["draws_per_scenario"]
    rows = []
    for m in cfg["profile_grid"]:
        # Reuse geometries across T counts; never use an alternative to choose thresholds.
        geometries = [ownership(m, rng(cfg["seed"], "owners", m, i)) for i in range(scenarios)]
        for n in cfg["t_grid"]:
            summary = []
            for i, capacity in enumerate(geometries):
                g = rng(cfg["seed"], "null", m, n, i)
                shares = h20(conditional(capacity, n, draws, g))
                q10, q90 = np.quantile(shares, [0.10, 0.90])
                summary.append([shares.mean(), (shares == 1).mean(), q90 - q10])
            means = np.mean(summary, axis=0)
            row = dict(zip(("mean_share", "saturation", "p90_p10_span"), means, strict=True))
            k = (m + 4) // 5
            rows.append(
                {
                    "profiles": m,
                    "t_cells": n,
                    "ranked_profiles": k,
                    **row,
                    "passes": k >= cfg["minimum_ranked_profiles"]
                    and all(x <= cfg[f"max_{name}"] + 1e-14 for name, x in row.items()),
                }
            )
    return {
        "seed": cfg["seed"],
        "selection": "conditional_null_only",
        "scenarios_per_cell": scenarios,
        "draws_per_scenario": draws,
        "conditions": len(rows),
        "total_draws": len(rows) * draws * scenarios,
        "immune_per_section": 240,
        "strata": 2,
        "grid": rows,
        "cutoffs": select_cutoffs(rows, cfg),
    }


def weighted_counts(capacity, n, weights, gen):
    """Inject concentration with fixed stratum counts via an exponential race."""
    total = np.zeros(len(weights), dtype=np.int64)
    for cap, k in zip(capacity, [n // 2, n - n // 2], strict=True):
        cell_owners = np.repeat(np.arange(len(cap)), cap)
        keys = gen.exponential(size=len(cell_owners)) / weights[cell_owners]
        selected = np.argpartition(keys, k - 1)[:k]
        total += np.bincount(cell_owners[selected], minlength=len(weights))
    return total


def rejection(p, alpha):
    p = np.asarray(p)
    k = int((p <= alpha).sum())
    interval = binomtest(k, len(p)).proportion_ci(method="exact")
    return {"n": len(p), "reject": k, "rate": k / len(p), "interval": list(interval)}


def repeated(plan, cutoffs):
    """Independent negative controls and injected alternatives on the same fixed supports."""
    s = plan["simulation"]
    seed = s["independent_validation_seed"]
    n, donors = s["cohorts"], s["donors_h20"]
    draws, pairs = s["permutations_per_cohort"], s["pairs"]
    m, t = max(20, cutoffs["min_profiles"]), max(45, cutoffs["min_t"])
    require(2 <= t <= 240 and m >= 5, "Unsupported synthetic design")
    x = np.zeros((n, 1 + draws))
    planted = np.zeros(n)
    # Use the efficient conditional sampler also used after spatial stratification.
    # Only the first draw of each row serves as its null observation.
    for i in range(n):
        geo = rng(seed, "support", i)
        gen = rng(seed, "conditional", i)
        inj = rng(seed, "injection", i)
        for _ in range(donors):
            cap = ownership(m, geo)
            x[i] += h20(conditional(cap, t, draws + 1, gen)) / donors
            w = np.ones(m)
            w[inj.choice(m, (m + 4) // 5, replace=False)] = s["focal_odds_weight"]
            planted[i] += float(h20(weighted_counts(cap, t, w, inj))) / donors
    raw = {}
    lookup = np.array([binomtest(k, pairs).pvalue for k in range(pairs + 1)])
    alpha = plan["primary"]["alpha"]
    for scenario, observed, shift in (
        ("null", x[:, 0], 0.0),
        ("planted", planted, s["treatment_shift_sd"]),
    ):
        # Treatment sign test is independent of H20 in this technical benchmark.
        deltas = rng(seed, "paired", scenario).normal(loc=shift, size=(n, pairs))
        p = {"h20": upper_tail(observed, x[:, 1:]), "paired": lookup[(deltas > 0).sum(axis=1)]}
        adjusted = [adjust({k: v[i] for k, v in p.items()}, "holm") for i in range(n)]
        corr = {k: np.array([r[k]["adjusted"] for r in adjusted]) for k in p}
        raw[scenario] = {
            "p": p,
            "adjusted": corr,
            "h20_mean_excess": observed - x[:, 1:].mean(axis=1),
            "paired_median": np.median(deltas, axis=1),
            "raw_rejection": {k: rejection(v, alpha) for k, v in p.items()},
            "holm_rejection": {k: rejection(v, alpha) for k, v in corr.items()},
            "any_holm_rejection": rejection(np.minimum(corr["h20"], corr["paired"]), alpha),
        }
    return {
        "cohorts": n,
        "h20_donors": donors,
        "pairs": pairs,
        "conditional_draws": draws,
        "alpha": alpha,
        "profiles": m,
        "t_cells": t,
        "immune_per_section": 240,
        "plant_weight": s["focal_odds_weight"],
        "plant_shift_sd": s["treatment_shift_sd"],
        "nominal_paired_size": float(
            sum(scipy.stats.binom.pmf(k, pairs, 0.5) for k in np.flatnonzero(lookup <= alpha))
        ),
        **raw,
    }


def sources(names):
    return {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in names}


def validate(plan):
    cpath = ROOT / plan["direction1"]["cutoffs"]["source"]
    require(cpath == OUT / "calibration.json", "Unexpected calibration path")
    result = json.loads(cpath.read_text())
    replay = clean(calibrate(plan))
    require(
        result["synthetic_only"]
        and result["status"] == "verified"
        and result["selection"] == "conditional_null_only"
        and result["sources"] == sources(BASE_FILES)
        and result["cutoffs"] == select_cutoffs(result["grid"], plan["direction1"]["cutoffs"])
        and all(result.get(k) == v for k, v in replay.items()),
        "Calibration missing, modified or stale",
    )
    cutoffs = result["cutoffs"]
    require(cutoffs is not None, "H20 deferred. No calibration grid point passed.")
    from .sim_demo import demonstrate

    return {
        "seed": plan["simulation"]["independent_validation_seed"],
        "demonstration_seed": plan["simulation"]["demonstration_seed"],
        "cutoffs": cutoffs,
        "repeated": repeated(plan, cutoffs),
        **demonstrate(plan, cutoffs),
    }


def main(command):
    require(command in {"calibrate", "validate"}, "Unknown synthetic stage")
    inputs = BASE_FILES if command == "calibrate" else (*BASE_FILES, *VALIDATION_FILES)
    pins = sources(inputs)
    plan = read_plan()
    data = calibrate(plan) if command == "calibrate" else validate(plan)
    output = OUT / ("calibration.json" if command == "calibrate" else "validation.json")
    require(pins == sources(inputs), "Study script, protocol or calibration changed during run")
    record = {
        "schema": "arborst.stage2.synthetic",
        "version": 1,
        "status": "verified",
        "stage": command,
        "synthetic_only": True,
        "patient_inference": False,
        "sources": pins,
        "plan_sha256": pins["configs/biology.yaml"],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        **data,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pending = Path(str(output) + ".tmp")
    pending.write_text(json.dumps(clean(record), indent=2, sort_keys=True, allow_nan=False) + "\n")
    pending.replace(output)
    print(output.relative_to(ROOT), "synthetic-only", record["cutoffs"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["calibrate", "validate"])
    main(parser.parse_args().command)
