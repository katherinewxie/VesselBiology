"""Check whether an additive F3 contrast also appears on a relative scale.

Uses the two paired sets of donor means already in the context reports. Unmatched
density diagnostics additionally use the four area/count cells from each paired
wall section. No pseudocounts, inferential tests, or pooling of two landmarks.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from arborst.common import digest, hash_files, require, sha, verify
from refinement import records

from . import context, core, ordering, stats

OUT = core.RESULT / "context_scale.json"
EXTRA = core.RESULT / "atlas_context.json"


def scales(v):
    """Each last axis holds adjacent near/far, then remote near/far."""
    a, b, c, d = np.moveaxis(np.asarray(v, dtype=float), -1, 0)
    result = {"points": (c - d) - (a - b)}
    for key, numerator, denominator in (
        ("adjacent", a, b),
        ("remote", c, d),
        ("ratio", c * b, d * a),
    ):
        # A relative comparison requires both reference fractions to be positive.
        valid = denominator > 0
        if key == "ratio":
            valid &= b > 0
        result[key] = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid)
    return result


def scale_check(measurement, seed, draws):
    """Ratio of donor-averaged fractions, resampling paired donor vectors first."""
    rows = measurement["values"]
    x = np.array([[v[s][b] for s in context.SIDES for b in context.BANDS] for v in rows])
    require(x.shape == (measurement["n"], 4) and len(rows) >= 2, "Missing donor")
    require(((x >= 0) & (x <= 1)).all(), "Invalid share")
    require(
        np.allclose(scales(x)["points"], [v["delta"] for v in rows], rtol=0, atol=1e-12), "Pair mismatch"
    )
    n = len(x)
    indices = np.random.default_rng(seed).integers(n, size=(draws, n))
    resamples = scales(x[indices].mean(axis=1))
    jackknife = scales((x.sum(axis=0) - x) / (n - 1))
    out = {}
    for key, point in scales(x.mean(axis=0)).items():
        values = resamples[key]
        good = np.isfinite(values)
        require(
            np.isfinite(point) and np.isfinite(jackknife[key]).all() and good.any(), "Undefined effect"
        )
        out[key] = {
            "estimate": float(point),
            "ci": np.quantile(values[good], [0.025, 0.975]).tolist(),
            "loo": [float(jackknife[key].min()), float(jackknife[key].max())],
            "undefined_draws": int((~good).sum()),
        }
    require(
        abs(measurement["delta"] - out["points"]["estimate"]) < 1e-12
        and np.allclose(measurement["interval"], out["points"]["ci"], rtol=0, atol=1e-12),
        "Bootstrap mismatch",
    )
    return out


def density_check(wall, marker):
    partitions = defaultdict(list)
    paths = []
    for i, section in enumerate(core.roster()):
        file = context.CACHE / f"{i:02d}.json"
        rec = records.receipt(file)
        paths.append(sha(file))
        require(rec["index"] == i and rec["code"] == wall["sources"], "Stale section")
        v = rec["estimates"]["base"][marker]
        if all(v[s]["weight"] >= 5 and v[s]["delta"] is not None for s in context.SIDES):
            partitions[section["donor"]].append(rec["counts"])
    require(wall["private_receipts"] == digest(paths), "Stale counts")
    target = wall["checks"][marker]["base"]
    require(
        {k: len(v) for k, v in partitions.items()}
        == {r["donor"]: r["sections"] for r in target["values"]},
        "Different paired areas",
    )
    out = {}
    for label in ["frc", "other"] if marker == "frc" else ["ccl", "negative"]:
        vals = []
        for donor in sorted(partitions):
            means = [
                float(
                    np.mean([rec[s][b][label] * 1.0e6 / rec[s][b]["area"] for rec in partitions[donor]])
                )
                for s in context.SIDES
                for b in context.BANDS
            ]
            vals.append({"donor": donor, "rates": means})
        x = np.array([v["rates"] for v in vals])
        require(
            np.allclose(
                x.mean(axis=0),
                [target["density"][s][b][label]["mean"] for s in context.SIDES for b in context.BANDS],
                rtol=0,
                atol=1e-10,
            ),
            "Area mean mismatch",
        )
        out[label] = {
            "values": vals,
            "near": ordering.describe(x[:, 2] - x[:, 0]),
            "far": ordering.describe(x[:, 3] - x[:, 1]),
            "interaction": ordering.describe(scales(x)["points"]),
        }
    return out


def run():
    code = hash_files(
        [
            Path(__file__),
            context.OUT,
            EXTRA,
            *[Path("discovery") / f"{k}.py" for k in ("core", "context", "ordering", "stats")],
        ]
    )
    wall = records.receipt(context.OUT)
    centers = records.receipt(EXTRA)
    for rec in (wall, centers):
        verify(rec["sources"])
    extra = centers["bootstrap"]
    require(extra["draws"] == stats.BOOT == wall["plan"]["bootstrap"], "Draw count changed")
    results = {}
    for k, base, seed in (
        ("frc", wall["checks"]["frc"]["base"], stats.SEED),
        ("ccl", wall["checks"]["ccl"]["base"], stats.SEED),
        ("centers", centers["checks"]["base"], extra["seed"]),
    ):
        results[k] = scale_check(base, seed, stats.BOOT)
        print(k, results[k])
    density = {m: density_check(wall, m) for m in context.MARKERS}
    for m, rates in density.items():
        for label, row in rates.items():
            print(m, label, row["near"], row["interaction"])
    verify(code)
    records.seal(
        OUT,
        {
            "sources": code,
            "status": "verified",
            "scope": "post_hoc_scale_sensitivity",
            "definition": "Ratio of near and far donor-averaged fractions within each context, then remote divided by adjacent. Unmatched densities are paired within the same sections.",
            "rate_order": ["adjacent_near", "adjacent_far", "remote_near", "remote_far"],
            "effects": results,
            "density": density,
        },
    )


if __name__ == "__main__":
    run()
