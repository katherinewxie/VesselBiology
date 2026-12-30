"""Replay the eight centroid contrasts using brute-force distances and fixed effects."""

from __future__ import annotations

from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from arborst.common import digest, hash_files, require, verify
from refinement import records

from . import atlas, atlas_data, atlas_position

OUT = Path("results/discovery/atlas_verify.json")


def replay_centroids(frame, d):
    """Check every immune and fibroblast observation against all eligible centroids."""
    names = frame.annotation.astype("string").fillna("")
    xy = frame[["x_um", "y_um"]].to_numpy(float)
    keep = np.flatnonzero(d["immune"] | d["fibroblast"])
    anchors = np.flatnonzero(names.str.startswith("VE").to_numpy())
    epithelial = np.flatnonzero(names.str.startswith(("KC", "Sweat gland")).to_numpy())
    kind = np.array([3 if s.startswith("VE3_") else 4 if s == "VE4_Cap" else 0 for s in names])
    worst = 0.0
    for start in range(0, len(keep), 128):
        ii = keep[start : start + 128]
        dist = cdist(xy[ii], xy[anchors])
        nearest = anchors[dist.argmin(axis=1)]
        e = cdist(xy[ii], xy[epithelial]).min(axis=1)
        first = dist.min(axis=1)
        second = np.partition(dist, 1, axis=1)[:, 1]
        worst = max(
            worst,
            float(abs(first - d["distance"][ii]).max()),
            float(abs(second - d["second"][ii]).max()),
            float(abs(e - d["epithelial_distance"][ii]).max()),
        )
        require(
            np.array_equal(np.where(second - first <= 1e-9, 0, kind[nearest]), d["subtype"][ii])
            and np.array_equal(d["island"][ii] == d["island"][nearest], d["connected"][ii]),
            "Nearest-center assignment mismatch",
        )
    require(worst < 1e-9, "Coordinate replay mismatch")
    return len(keep), worst


def fixed_effects(d, name):
    """Recover overlap-weighted proportions by demeaning exposure in each stratum."""
    r, e = d["distance"], d["epithelial_distance"]
    use = d["connected"] & (e > 20) & np.isfinite(e) & (r > 0)
    bins = [d["island"], *(d["xy"] // 250).T, np.digitize(e, [50, 100, 200], right=True)]
    if name.startswith("subtype_"):
        use &= (r <= 45) & np.isin(d["subtype"], (3, 4))
        bins.append(np.digitize(r, [15, 30], right=True))
        left = d["subtype"] == 3
    else:
        use &= (r <= 25) | ((r > 45) & (r <= 85))
        left = r <= 25
    if name.endswith("_pool"):
        use &= d["immune"] | d["fibroblast"]
    elif name.endswith("_fibro"):
        use &= d["fibroblast"]
    else:
        use &= d["immune"]
    event = d[{"immune": "immune", "frc": "frc", "t": "t_cell"}[name.split("_")[1]]]
    x, y = left[use].astype(float), event[use].astype(float)
    block = pd.DataFrame(np.column_stack(bins)[use])
    exposure = block.assign(z=x).groupby(list(block.columns)).z.transform("mean").to_numpy()
    residual = x - exposure
    w = float(residual @ residual)
    if not w:
        return None
    p = float((residual * x) @ y / w)
    q = float((residual * (x - 1)) @ y / w)
    delta = float(residual @ y / w)
    require(abs(p - q - delta) < 1e-12, "Fixed-effect identity")
    return p, q, delta, w


def check():
    record = records.receipt(atlas.OUT)
    verify(record["sources"])
    sources = hash_files([Path(__file__), atlas.OUT])
    selection, frames, qc = atlas_data.samples()
    require(qc == record["linkage"], "Selection or linkage changed")
    data, _ = atlas_position.layout(frames)
    codes = {
        donor: f"X{i + 1:02d}"
        for i, donor in enumerate(
            sorted(
                {s["donor"] for s in selection.values()},
                key=lambda d: digest(["atlas-centroid-check-v1", d]),
            )
        )
    }
    comparisons = defaultdict(lambda: defaultdict(list))
    total = checks = 0
    maximum = discrepancy = 0.0
    for sample, d in data.items():
        n, error = replay_centroids(frames[sample], d)
        total += n
        maximum = max(maximum, error)
        base = atlas.sample_counts(d, "base")
        meta = selection[sample]
        for name in record["tests"]:
            alt, standard = fixed_effects(d, name), base[name]
            checks += 1
            if alt is None:
                require(standard["delta"] is None, "Unmatched sample discrepancy")
                continue
            discrepancy = max(discrepancy, abs(alt[2] - standard["delta"]))
            require(
                np.allclose(
                    alt,
                    [standard[k] for k in ("left", "right", "delta", "overlap")],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "Matched proportion discrepancy",
            )
            if alt[3] >= 5 and meta["group"] != "seen_ad":
                comparisons[name][codes[meta["donor"]]].append(alt[:3])
    pvalues = {}
    for name, test in record["tests"].items():
        summary = test["primary"]
        means = {k: np.mean(v, axis=0) for k, v in comparisons[name].items()}
        require(
            len(means) == summary["n"] == len(summary["values"])
            and sum(map(len, comparisons[name].values())) == summary["samples"],
            "Donor roster mismatch",
        )
        for value in [summary, *summary["values"]]:
            x = means[value["donor"]] if "donor" in value else np.mean(list(means.values()), axis=0)
            require(
                np.allclose(x, [value[k] for k in ("left", "right", "delta")], rtol=0, atol=1e-12),
                "Donor average discrepancy",
            )
        v = np.array([means[k][2] for k in sorted(means)])
        high, low = [int(np.sum(x > 1e-12)) for x in (v, -v)]
        trials = high + low
        p = min(1, 2 * sum(comb(trials, k) for k in range(1 + min(high, low))) / 2**trials)
        require(p == summary["sign_p"], "Sign test discrepancy")
        pvalues[name] = p
        index = np.random.default_rng(989230).integers(len(v), size=(20000, len(v)))
        interval = np.percentile(v[index].mean(axis=1), [2.5, 97.5])
        require(np.allclose(interval, summary["interval"], atol=1e-12, rtol=0), "Bootstrap discrepancy")
    for name, p in pvalues.items():
        adjusted = max(x * sum(y >= x for y in pvalues.values()) for x in pvalues.values() if x <= p)
        require(min(1, adjusted) == record["tests"][name]["primary"]["holm_p"], "Holm discrepancy")
    verify(sources)
    return {
        "status": "verified",
        "sources": sources,
        "samples": len(data),
        "immune_and_fibroblast_centroids": total,
        "max_distance_difference_um": maximum,
        "fixed_effect_checks": checks,
        "max_proportion_difference": discrepancy,
        "aggregate_and_uncertainty_checks": len(pvalues),
    }


if __name__ == "__main__":
    result = check()
    records.seal(OUT, result)
    print(result)
