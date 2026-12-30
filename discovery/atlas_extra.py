"""Post hoc description of macrophage composition and F3–T-cell proximity.

Reuse only the nine disjoint donors from the signed centroid study. This
module never changes its eight-test family or computes significance tests.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from arborst.common import digest, hash_files, require, verify
from refinement import records

from . import atlas, atlas_data, atlas_position, atlas_stats

OUT = Path("results/discovery/atlas_extra.json")
RADIAL = ("radial_mac_immune", "radial_t_tmac")
STROMA = ("same_band", "same_only", "local_band")
PLAN = {
    "radial": "Identical to the original centroid check, including matched overlap mass >= 5",
    "macrophage": "Atlas annotation starts with Mac",
    "stromal": "F3: FRC-like minus other fibroblasts, fraction with one or more nearby T cells",
    "distance_um": 45,
    "neighbor_um": 30,
    "band_um": 15,
    "same_anchor_minimum_overlap": 1,
    "local_minimum_overlap": 5,
    "same_band": "Same nearest blood VE centroid and fibroblast distance bin",
    "same_only": "Same nearest blood VE centroid without distance matching",
    "local_band": "Same 250 µm block, island, epithelial stratum and fibroblast distance bin",
    "response": "T cell and fibroblast each within 45 µm of the same nearest VE centroid",
    "scan_sensitivity": "No paired protein scan. Delete a Xenium run, slide, donor or sample at a time.",
    "support_check": "Added after seeing attenuation. Repeat same VE only on the fibroblasts with joint support.",
}


def radial(d, setting="base"):
    """The two fractions use different denominators but identical spatial eligibility."""
    comparison, left, right, bins = next(atlas.contrasts(d, setting))
    require(comparison == "radial", "Missing original radial contrast")
    mac, t, immune = d["macrophage"], d["t_cell"], d["immune"]
    require(not ((mac & t) | ((mac | t) & ~immune)).any(), "Nonexclusive immune labels")
    return {
        RADIAL[0]: atlas_stats.match(left & immune, right & immune, mac, bins),
        RADIAL[1]: atlas_stats.match(left & (t | mac), right & (t | mac), t, bins),
    }


def neighbors(d):
    """Measure all fibroblast responses once, sharing anchors only within a sample."""
    xy, r = d["xy"], d["distance"]
    distance, owner = cKDTree(xy[d["ve"]]).query(xy)
    require(np.allclose(distance, r, atol=1e-9, rtol=0), "VE distance mismatch")
    epi = d["epithelial_distance"]
    keep = (
        d["nonve"]
        & ~d["tied"]
        & d["connected"]
        & (r > 0)
        & (r <= PLAN["distance_um"])
        & np.isfinite(epi)
        & (epi > atlas.DEFAULT["min_epi"])
    )
    f = np.flatnonzero(keep & d["fibroblast"])
    t = np.flatnonzero(keep & d["t_cell"])
    require(not np.intersect1d(f, t).size, "Shared T and fibroblast identities")
    closest = np.full(len(f), np.inf)
    any_anchor = np.full(len(f), np.inf)
    # Different nearby fibroblasts can share a T cell. Each fibroblast
    # contributes one binary response to its sample, irrespective of counts.
    if len(f) and len(t):
        pairs = cKDTree(xy[f]).sparse_distance_matrix(cKDTree(xy[t]), 40, output_type="coo_matrix")
        i, j, dist = pairs.row, pairs.col, pairs.data
        common = owner[f[i]] == owner[t[j]]
        require((d["island"][f[i]] == d["island"][t[j]]).all(), "Disconnected local pair")
        np.minimum.at(closest, i[common], dist[common])
        np.minimum.at(any_anchor, i, dist)
        # Check every event by independent direct distance computation.
        for start in range(0, len(f), 128):
            group = slice(start, start + 128)
            check = cdist(xy[f[group]], xy[t])
            local = check.min(axis=1, initial=np.inf)
            check[owner[f[group], None] != owner[t][None, :]] = np.inf
            shared = check.min(axis=1, initial=np.inf)
            for found, replay in ((closest[group], shared), (any_anchor[group], local)):
                replay[replay > 40] = np.inf
                require(np.allclose(found, replay, atol=1e-10, rtol=0), "T-cell neighbor mismatch")
    return (
        f,
        owner[f],
        closest,
        any_anchor,
        {
            "eligible_t": len(t),
            "eligible_fibroblasts": len(f),
            "eligible_f3": int(d["frc"][f].sum()),
            "eligible_anchors": len(np.unique(owner[f])),
            "direct_neighbor_replays": len(f),
            "shared_event": int((closest <= PLAN["neighbor_um"]).sum()),
            "any_event": int((any_anchor <= PLAN["neighbor_um"]).sum()),
        },
    )


def support(exposed, response, strata, observed):
    """Describe common support and strata with varying T-neighbor presence."""
    _, group = np.unique(strata, axis=0, return_inverse=True)
    n = np.bincount(group)
    a = np.bincount(group[exposed], minlength=len(n))
    y = np.bincount(group[response], minlength=len(n))
    paired = (a > 0) & (a < n)
    varied = paired & (y > 0) & (y < n)
    weight = a * (n - a) / n
    require(
        int(paired.sum()) == observed["matched_strata"]
        and int(n[paired].sum()) == observed["matched_left"] + observed["matched_right"]
        and abs(weight.sum() - observed["overlap"]) < 1e-9,
        "Common support replay mismatch",
    )
    return paired[group], {
        "varying_strata": int(varied.sum()),
        "varying_weight": float(weight[varied].sum()),
        "total_weight": float(weight.sum()),
    }


def stromal(d):
    f, owner, distance, any_distance, audit = neighbors(d)
    exposed = d["frc"][f]
    _, _, _, local = next(atlas.contrasts(d, "base"))
    band = np.ceil(d["distance"][f] / PLAN["band_um"]).astype(int)
    exact = np.column_stack((owner, band))
    grouping = {
        "same_band": exact,
        "same_only": owner[:, None],
        "local_band": np.column_stack((local[f], band)),
    }
    output = {}
    for name, strata in grouping.items():
        for event, dist in (("shared", distance), ("any", any_distance)):
            output[name, event] = atlas_stats.match(
                exposed, ~exposed, dist <= PLAN["neighbor_um"], strata
            )
        observed = output[name, "shared"]
        paired, counts = support(exposed, distance <= PLAN["neighbor_um"], strata, observed)
        observed.update(counts)
        if name == "same_band":
            if observed["overlap"] < PLAN["same_anchor_minimum_overlap"]:
                paired[:] = False
            # Same contrast as same_only restricted to the cells and samples that
            # contribute to the tighter match. No filtering by T-cell presence.
            output[name, "same_only_restricted"] = atlas_stats.match(
                exposed & paired, ~exposed & paired, distance <= PLAN["neighbor_um"], owner[:, None]
            )
    for radius in (20, 40):
        output["same_band", f"r{radius}"] = atlas_stats.match(
            exposed, ~exposed, distance <= radius, exact
        )
    exact10 = np.column_stack((owner, np.ceil(d["distance"][f] / 10)))
    output["same_band", "bin10"] = atlas_stats.match(exposed, ~exposed, distance <= 30, exact10)
    return output, audit


def omission(rows, key, threshold):
    """Re-pool after each deletion, including when a donor has samples on two slides."""
    estimates = []
    for label in sorted({r[key] for r in rows}):
        retained = [r for r in rows if r[key] != label]
        val = atlas_stats.summarize(retained, threshold)["delta"]
        if val is not None:
            estimates.append(val)
    return [min(estimates), max(estimates)] if estimates else None


def describe(rows, threshold):
    """Means of samples then donors. Return only coded donor differences and aggregates."""
    require(len({r["sample"] for r in rows}) == len(rows), "Repeated sample")
    summary = atlas_stats.summarize(rows, threshold)
    eligible = [r for r in rows if r["overlap"] >= threshold and r["delta"] is not None]
    averages = atlas_stats.average(rows, threshold)
    require(len(eligible) == summary["samples"], "Inconsistent overlap")
    out = {
        **summary,
        "overlap_floor": threshold,
        "matched_strata": sum(r["matched_strata"] for r in eligible),
        "runs": len({r["run"] for r in eligible}),
        "slides": len({r["slide"] for r in eligible}),
        "values": [{k: q[k] for k in ("donor", "group", "left", "right", "delta")} for q in averages],
        "strata": {
            k: atlas_stats.summarize([r for r in rows if r["group"] == k], threshold)
            for k in atlas_data.NEW
        },
        "single": atlas_stats.summarize([r for r in rows if not r["shared"]], threshold),
    }
    for key in ("donor", "sample", "run", "slide"):
        out[f"leave_{key}"] = omission(eligible, key, threshold)
    if eligible and "varying_strata" in eligible[0]:
        for k in ("varying_strata", "varying_weight", "total_weight"):
            out[k] = sum(r[k] for r in eligible)
    return out


def collect():
    paths = [Path(__file__), atlas.OUT, Path("results/discovery/atlas_verify.json")]
    sources = hash_files(paths)
    original = records.receipt(atlas.OUT)
    verified = records.receipt(paths[-1])
    verify(original["sources"])
    verify(verified["sources"])
    selection, frames, qc = atlas_data.samples()
    require(
        qc == original["linkage"] and verified["status"] == "verified",
        "Prior linkage or calculations differ",
    )
    ordered = sorted(
        {r["donor"] for r in selection.values()},
        key=lambda donor: digest(["atlas-centroid-check-v1", donor]),
    )
    codes = {donor: f"X{j + 1:02d}" for j, donor in enumerate(ordered)}
    selection = {s: r for s, r in selection.items() if r["group"] in atlas_data.NEW}
    data, _ = atlas_position.layout({s: frames[s] for s in selection})
    counts = Counter()
    mac_labels = Counter()
    rows = defaultdict(list)
    for s, d in sorted(data.items()):
        meta = selection[s]
        identity = {
            "sample": s,
            "donor": codes[meta["donor"]],
            "run": meta["run"],
            "slide": (meta["run"], meta["slide"]),
            "shared": meta["shared"],
            "group": meta["group"],
        }
        mac_labels.update(frames[s].annotation[d["macrophage"]].astype(str))
        counts.update(
            {
                "samples": 1,
                "cells": len(d["xy"]),
                "macrophages": int(d["macrophage"].sum()),
                "samples_with_mac": int(d["macrophage"].any()),
            }
        )
        for setting in atlas.SCENARIOS:
            if setting == "concordant_subtype":
                continue
            for comparison, result in radial(d, setting).items():
                rows[comparison, setting].append({**result, **identity})
        results, audit = stromal(d)
        counts.update(audit)
        for key, result in results.items():
            rows[key].append({**result, **identity})
    require(
        counts["cells"] == original["labels"]["new"]["cells"]
        and counts["samples"] == original["labels"]["new"]["samples"]
        and sum(mac_labels.values()) == counts["macrophages"]
        and all(x.startswith("Mac") for x in mac_labels),
        "Unexpected sample or macrophage counts",
    )
    summaries = {}
    for name in (*RADIAL, *STROMA):
        threshold = (
            atlas.OVERLAP
            if name in RADIAL
            else PLAN["local_minimum_overlap"]
            if name == "local_band"
            else PLAN["same_anchor_minimum_overlap"]
        )
        reference = "base" if name in RADIAL else "shared"
        base = rows[name, reference]
        summary = describe(base, threshold)
        sensitivity = {
            variant: atlas_stats.summarize(group, threshold)
            for (comp, variant), group in rows.items()
            if comp == name and variant != reference
        }
        if threshold == 1:
            sensitivity["overlap5"] = atlas_stats.summarize(base, 5)
        if name == "same_band":
            restricted = sensitivity["same_only_restricted"]
            require(
                all(
                    summary[k] == restricted[k]
                    for k in ("matched_left", "matched_right", "samples", "n")
                ),
                "Different coverage in restricted comparison",
            )
        summaries[name] = {"primary": summary, "sensitivity": sensitivity}
    parent = original["tests"]["radial_t_immune"]["primary"]
    new = summaries[RADIAL[0]]["primary"]
    require(
        all(parent[k] == new[k] for k in ("matched_left", "matched_right", "eligible", "samples", "n"))
        and [r["donor"] for r in parent["values"]] == [r["donor"] for r in new["values"]],
        "Immune denominator or donor roster changed",
    )
    verify(sources)
    verify(original["sources"])
    return {
        "status": "verified",
        "scope": "post hoc descriptive checks in the nine additional atlas donors",
        "post_hoc": True,
        "new_inference": False,
        "sources": sources,
        "parent_plan_sha256": original["plan_sha256"],
        "plan": PLAN,
        "audit": dict(counts),
        "mac_labels": dict(mac_labels),
        "checks": summaries,
    }


if __name__ == "__main__":
    result = collect()
    records.seal(OUT, result)
    require(records.receipt(OUT) == result, "Saved extra atlas check differs")
    print(result["audit"])
    for name, item in result["checks"].items():
        print(name, {k: item["primary"][k] for k in ("n", "samples", "positive", "delta")})
