"""Eight exploratory composition contrasts around atlas blood endothelial centroids.

This is a separate, same-study sensitivity analysis. No classification of
patients, response or true vessel identity is made. All outputs aggregate
the observed cells, never the raw linkage or patient identifiers.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from arborst.common import digest, hash_files, require, verify
from refinement import records

from . import atlas_data, atlas_position, atlas_stats

OUT = Path("results/discovery/atlas.json")
OUTCOMES = {
    "t_immune": ("t_cell", "immune"),
    "immune_pool": ("immune", "pool"),
    "frc_fibro": ("frc", "fibroblast"),
    "t_pool": ("t_cell", "pool"),
}
TESTS = {f"{k}_{o}": (k, o) for k in ("radial", "subtype") for o in OUTCOMES}
OVERLAP = 5.0
DEFAULT = {
    "block": 250,
    "shift": 0,
    "min_epi": 20,
    "min_dist": 0,
    "near": 25,
    "middle": 45,
    "far": 85,
    "radial_bin": 15,
    "agree": False,
}
SCENARIOS = {
    "base": {},
    "block125": {"block": 125},
    "block500": {"block": 500},
    "shift125": {"shift": 125},
    "epi40": {"min_epi": 40},
    "exclude5": {"min_dist": 5},
    "alternative": {"near": 20, "middle": 40, "far": 80, "radial_bin": 10},
    "concordant_subtype": {"agree": True},
}
LABELS = (
    "t_cell",
    "immune",
    "fibroblast",
    "frc",
    "ve",
    "venous",
    "capillary",
)
PLAN = {
    "outcomes": OUTCOMES,
    "tests": list(TESTS),
    "default_um": DEFAULT,
    "epithelial_bins_um": [50, 100, 200],
    "scenarios": SCENARIOS,
    "link_um": atlas_position.LINK_UM,
    "minimum_overlap_mass_per_sample": OVERLAP,
    "aggregation": "overlap strata within sample, equal eligible samples per donor, equal donors",
    "family": "two-sided exact sign tests on disjoint donors, Holm across eight",
    "bootstrap_replicates": atlas_stats.BOOT,
    "bootstrap_seed": atlas_stats.SEED,
    "sensitivity": "descriptive only, including single-sample regions and separate cohort strata",
}


def contrasts(d, setting):
    """Construct trial arms without inspecting outcome labels or fitted associations."""
    config = DEFAULT | SCENARIOS[setting]
    e = d["epithelial_distance"]
    r = d["distance"]
    keep = (
        d["nonve"] & d["connected"] & np.isfinite(e) & (e > config["min_epi"]) & (r > config["min_dist"])
    )
    grid = np.floor((d["xy"] + config["shift"]) / config["block"]).astype(int)
    depth = np.searchsorted(PLAN["epithelial_bins_um"], e)
    strata = np.column_stack((d["island"], grid, depth))
    mid = config["middle"]
    if not config["agree"]:
        yield (
            "radial",
            keep & (r <= config["near"]),
            keep & (r > mid) & (r <= config["far"]),
            strata,
        )
    eligible = keep & (r <= mid)
    if config["agree"]:
        eligible &= d["same_type"] & d["connected_second"] & (d["second"] <= mid)
    bins = np.ceil(r / config["radial_bin"]).astype(int)
    yield (
        "subtype",
        eligible & (d["subtype"] == 3),
        eligible & (d["subtype"] == 4),
        np.column_stack((strata, bins)),
    )


def sample_counts(d, setting):
    """Each denominator cell participates at most once in each contrast."""
    d = {**d, "pool": d["immune"] | d["fibroblast"]}
    require(not (d["immune"] & d["fibroblast"]).any(), "Overlapping lineages")
    estimates = {}
    for comparison, left, right, strata in contrasts(d, setting):
        for outcome, (numerator, denominator) in OUTCOMES.items():
            take = d[denominator] & (left | right)
            require(not (d[numerator] & ~d[denominator]).any(), "Non-nested labels")
            estimates[f"{comparison}_{outcome}"] = atlas_stats.match(
                left[take], right[take], d[numerator][take], strata[take]
            )
    return estimates


def label_table(data, selection):
    """Availability checks include whole-sample zeros. Missing label space is explicit."""
    rows = {}
    for s, d in data.items():
        # VE annotations are evaluated on the VE anchor itself.
        rows[s] = {k: int(d[k].sum()) for k in LABELS if k in d}
        rows[s]["venous"] = int((d["ve"] & (d["subtype"] == 3)).sum())
        rows[s]["capillary"] = int((d["ve"] & (d["subtype"] == 4)).sum())
    out = {}
    for group in ("new", *atlas_data.GROUPS):
        names = [s for s in selection if included(selection[s], group)]
        out[group] = {
            "samples": len(names),
            "donors": len({selection[s]["donor"] for s in names}),
            "runs": len({selection[s]["run"] for s in names}),
            "shared_samples": sum(selection[s]["shared"] for s in names),
            "cells": sum(len(data[s]["distance"]) for s in names),
            "counts": {k: sum(rows[s][k] for s in names) for k in LABELS},
            "samples_present": {k: sum(rows[s][k] > 0 for s in names) for k in LABELS},
            "donors_present": {
                k: len({selection[s]["donor"] for s in names if rows[s][k] > 0}) for k in LABELS
            },
        }
    return out


def included(row, group):
    if group == "new":
        return row["group"] in atlas_data.NEW
    return row["group"] == group


def summarize(selection, data):
    # Random codes hide source identifiers. Their order is unrelated to outcomes.
    donor_order = sorted(
        {r["donor"] for r in selection.values()},
        key=lambda donor: digest(["atlas-centroid-check-v1", donor]),
    )
    codes = {donor: f"X{j + 1:02d}" for j, donor in enumerate(donor_order)}
    results = {}
    for scenario in SCENARIOS:
        records_by_test = {name: [] for name in TESTS}
        for sample in sorted(selection):
            meta = selection[sample]
            for test, obs in sample_counts(data[sample], scenario).items():
                records_by_test[test].append(
                    {
                        **obs,
                        "donor": codes[meta["donor"]],
                        "run": meta["run"],
                        "shared": meta["shared"],
                        "group": meta["group"],
                    }
                )
        for test, rows in records_by_test.items():
            if not rows:
                require(scenario == "concordant_subtype" and test.startswith("radial"), "Missing test")
                continue
            new = [r for r in rows if included(r, "new")]
            if scenario == "base":
                primary = atlas_stats.summarize(new, OVERLAP, uncertainty=True)
                results[test] = {
                    "primary": primary,
                    "strata": {
                        k: atlas_stats.summarize([r for r in rows if included(r, k)], OVERLAP)
                        for k in atlas_data.GROUPS
                    },
                    "sensitivity": {
                        "single": atlas_stats.summarize([r for r in new if not r["shared"]], OVERLAP)
                    },
                }
            else:
                results[test]["sensitivity"][scenario] = atlas_stats.summarize(new, OVERLAP)
    adjusted = atlas_stats.holm({k: v["primary"].get("sign_p") for k, v in results.items()})
    for k, p in adjusted.items():
        results[k]["primary"]["holm_p"] = p
    require(set(results) == set(TESTS), "Incomplete screening family")
    return results


def collect():
    paths = [
        "discovery/atlas.py",
        "discovery/atlas_data.py",
        "discovery/atlas_position.py",
        "discovery/atlas_stats.py",
        "discovery/labels.py",
        "biology/extension.py",
        "biology/cohort.py",
        "biology/separation.py",
        "refinement/records.py",
        "visual_review/extract.py",
        "src/arborst/crosswalk.py",
        "src/arborst/common.py",
        "results/biology/extension.json",
    ]
    sources = hash_files([Path(k) for k in paths])
    print("Plan digest", digest(PLAN), flush=True)
    selection, frames, qc = atlas_data.samples()
    data, audits = atlas_position.layout(frames)
    totals = Counter()
    for audit in audits.values():
        totals.update(audit)
    labels = label_table(data, selection)
    require(
        sum(len(v["ve"]) for v in data.values()) == qc["matched"] == totals["matched"]
        and labels["new"]["donors"] == 9
        and labels["seen_ad"]["donors"] == 3,
        "Incomplete atlas denominator",
    )
    print("Available annotations", labels["new"], flush=True)
    estimates = summarize(selection, data)
    verify(sources)
    return {
        "status": "verified",
        "scope": "exploratory spatial composition near annotated blood endothelial centroids",
        "independent_clinical_evidence": False,
        "deployment_allowed": False,
        "source": "https://cellatlas.io/spatial-skin-atlas",
        "sources": sources,
        "plan": PLAN,
        "plan_sha256": digest(PLAN),
        "linkage": qc,
        "geometry": dict(totals),
        "labels": labels,
        "tests": estimates,
    }


def main():
    payload = collect()
    records.seal(OUT, payload)
    saved = records.receipt(OUT)
    require(digest(payload) == digest(saved), "Centroid report changed on disk")
    for key, row in saved["tests"].items():
        x = row["primary"]
        print(key, x["n"], x["positive"], x["delta"], x["holm_p"])


if __name__ == "__main__":
    main()
