"""Post hoc F3 radial contrast by proximity to epithelial centroids.

Use only paired contexts in the same additional skin sample. Epithelial
proximity is a two-dimensional distance distinct from anatomical skin depth.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from arborst.common import digest, hash_files, require, verify
from refinement import records

from . import atlas, atlas_data, atlas_position, atlas_stats

OUT = Path("results/discovery/atlas_context.json")
SETTINGS = {"base": (150, 5), "cut100": (100, 5), "cut200": (200, 5), "mass1": (150, 1)}
ARMS = ("adjacent", "remote")
SUPPORT = ("both", "adjacent_only", "remote_only", "neither")


def sample(d, cut):
    """Preserve the original 250 µm grid and epithelial-distance strata in both contexts."""
    name, near, far, bins = next(atlas.contrasts(d, "base"))
    require(name == "radial" and cut in (100, 150, 200), "Invalid context comparison")
    e = d["epithelial_distance"]
    keep = d["fibroblast"] & (near | far)
    require(
        (np.isfinite(e[keep]) & (e[keep] > 20)).all() and not (d["frc"] & ~d["fibroblast"]).any(),
        "Invalid epithelial distance or F3 denominator",
    )
    result = {}
    for arm, use in (("adjacent", keep & (e < cut)), ("remote", keep & (e >= cut))):
        result[arm] = atlas_stats.match(near[use], far[use], d["frc"][use], bins[use])
    require(sum(x["eligible"] for x in result.values()) == keep.sum(), "Unpaired cell allocation")
    return result


def supported(row, minimum):
    active = [r for r in ARMS if row[r]["overlap"] >= minimum and row[r]["delta"] is not None]
    if len(active) == 1:
        return active[0] + "_only"
    return "both" if active else "neither"


def means(rows, arm):
    """One donor's means across the same paired samples for both contexts."""
    return {
        name: float(np.mean([r[arm][k] for r in rows])) if rows else None
        for name, k in (("near", "left"), ("far", "right"), ("delta", "delta"))
    }


def contributor(donor, rows, minimum):
    require(rows and len({r["group"] for r in rows}) == 1, "Donor contexts cross cohorts")
    cases = Counter(supported(r, minimum) for r in rows)
    paired = [r for r in rows if supported(r, minimum) == "both"]
    return {
        "donor": donor,
        "group": rows[0]["group"],
        "samples": len(paired),
        "samples_in_scope": len(rows),
        "support": {k: cases[k] for k in SUPPORT},
        **{k: means(paired, k) for k in ARMS},
        "delta": (
            float(np.mean([r["remote"]["delta"] - r["adjacent"]["delta"] for r in paired]))
            if paired
            else None
        ),
    }


def summary(values):
    """Resample paired donor vectors. No cell or sample resampling and no hypothesis test."""
    use = [r for r in values if r["delta"] is not None]
    n = len(use)
    draws = (
        np.random.default_rng(atlas_stats.SEED).integers(0, n, size=(atlas_stats.BOOT, n))
        if n >= 2
        else None
    )

    def estimate(items):
        if not items:
            return None, None
        x = np.asarray(items, dtype=float)
        require(np.isfinite(x).all(), "Invalid donor contrast")
        mean = float(np.mean(x))
        ci = None if draws is None else np.quantile(x[draws].mean(axis=1), [0.025, 0.975]).tolist()
        return mean, ci

    deltas = [r["delta"] for r in use]
    delta, interval = estimate(deltas)
    out = {
        "n": n,
        "donors_in_scope": len(values),
        "samples": sum(r["samples"] for r in values),
        "samples_in_scope": sum(r["samples_in_scope"] for r in values),
        "support": {s: sum(r["support"][s] for r in values) for s in SUPPORT},
        "positive": sum(d > 1e-12 for d in deltas),
        "negative": sum(d < -1e-12 for d in deltas),
        "ties": sum(abs(d) <= 1e-12 for d in deltas),
        "delta": delta,
        "interval": interval,
    }
    for arm in ARMS:
        out[arm] = {}
        for k in ("near", "far", "delta"):
            mean, ci = estimate([r[arm][k] for r in use])
            out[arm][k] = mean
            out[arm]["interval" if k == "delta" else k + "_interval"] = ci
    if n:
        require(
            abs(out["remote"]["delta"] - out["adjacent"]["delta"] - delta) < 1e-12,
            "Unpaired means",
        )
    return out


def aggregate(rows, cut, minimum):
    values = [
        contributor(d, [r for r in rows if r["donor"] == d], minimum)
        for d in sorted({r["donor"] for r in rows})
    ]
    out = summary(values)
    paired = [r for r in rows if supported(r, minimum) == "both"]
    require(out["samples"] == len(paired) == out["support"]["both"], "Paired support mismatch")
    for arm in ARMS:
        out[arm].update(
            eligible_in_scope=sum(r[arm]["eligible"] for r in rows),
            eligible=sum(r[arm]["eligible"] for r in paired),
            matched_near=sum(r[arm]["matched_left"] for r in paired),
            matched_far=sum(r[arm]["matched_right"] for r in paired),
            matched_strata=sum(r[arm]["matched_strata"] for r in paired),
        )
    out.update(
        threshold_um=cut,
        minimum_overlap=minimum,
        values=values,
        groups={k: summary([r for r in values if r["group"] == k]) for k in atlas_data.NEW},
    )
    return out


def collect():
    prior = records.receipt(atlas.OUT)
    replay = Path("results/discovery/atlas_verify.json")
    verify(records.receipt(replay)["sources"])
    verify(prior["sources"])
    sources = hash_files([Path(__file__), atlas.OUT, replay])
    require(
        prior["plan_sha256"] == digest(atlas.PLAN)
        and atlas.DEFAULT["block"] == 250
        and atlas.PLAN["epithelial_bins_um"] == [50, 100, 200],
        "Changed reference study",
    )
    selection, frames, qc = atlas_data.samples()
    require(qc == prior["linkage"], "Changed atlas linkage")
    ordered = sorted(
        {r["donor"] for r in selection.values()},
        key=lambda donor: digest(["atlas-centroid-check-v1", donor]),
    )
    codes = {name: f"X{i + 1:02d}" for i, name in enumerate(ordered)}
    retain = {s: r for s, r in selection.items() if r["group"] in atlas_data.NEW}
    data, _ = atlas_position.layout({s: frames[s] for s in retain})
    require(
        len(retain) == 22
        and sum(int(d["fibroblast"].sum()) for d in data.values())
        == prior["labels"]["new"]["counts"]["fibroblast"]
        and sum(int(d["frc"].sum()) for d in data.values()) == prior["labels"]["new"]["counts"]["frc"],
        "Different F3 labels or roster",
    )
    cases = {}
    for cut in (100, 150, 200):
        cases[cut] = [
            {**sample(data[s], cut), "donor": codes[retain[s]["donor"]], "group": retain[s]["group"]}
            for s in sorted(retain)
        ]
    checks = {k: aggregate(cases[cut], cut, minimum) for k, (cut, minimum) in SETTINGS.items()}
    parent = prior["tests"]["radial_frc_fibro"]["primary"]
    for q in checks.values():
        require(
            [r["donor"] for r in q["values"]] == [r["donor"] for r in parent["values"]]
            and sum(q[arm]["eligible_in_scope"] for arm in ARMS) == parent["eligible_in_scope"],
            "Different donor or fibroblast support",
        )
    verify(sources)
    verify(prior["sources"])
    return {
        "status": "verified",
        "post_hoc": True,
        "scope": "F3 share among fibroblasts by epithelial proximity, descriptive sensitivity only",
        "epithelial_proxy": "Distance to nearest keratinocyte or sweat gland centroid, distinct from anatomical depth",
        "contrast": "Remote minus adjacent for within-sample near-minus-far F3 shares",
        "sources": sources,
        "bootstrap": {
            "seed": atlas_stats.SEED,
            "draws": atlas_stats.BOOT,
            "unit": "paired donor",
            "percentiles": [2.5, 97.5],
        },
        "checks": checks,
    }


if __name__ == "__main__":
    result = collect()
    records.seal(OUT, result)
    require(records.receipt(OUT) == result, "Changed context record")
    for name, q in result["checks"].items():
        print(
            name,
            q["n"],
            q["support"],
            q["adjacent"]["delta"],
            q["remote"]["delta"],
            q["delta"],
            q["interval"],
        )
