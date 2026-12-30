"""Does an F3 or CCL19-positive neighborhood change immune balance, or occupancy?"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from arborst.common import digest, hash_files, readj, require, sha, verify
from refinement import records

from . import atlas, atlas_data, atlas_position, core, ordering, stats

PLAN = Path("discovery/neighbors_plan.json")
CACHE = core.CACHE / "neighbors"
OUT = core.RESULT / "neighbors.json"
MODES = {
    "base": (30, 10),
    "r20": (20, 10),
    "r40": (40, 10),
    "thin": (30, 5),
    "whole": (30, None),
    "capture": (30, 10),
}
TARGETS = ("either", "t", "mac", "t_mix", "t_immune", "t_given", "mac_given")


def sources():
    return hash_files(
        [
            Path(__file__),
            PLAN,
            *(
                Path("discovery") / f"{k}.py"
                for k in ("core", "labels", "ordering", "stats", "atlas", "atlas_position", "atlas_data")
            ),
            core.RESULT / "posthoc.json",
            ordering.OUT,
            atlas.OUT,
        ]
    )


def counts(xy, owner, flags, radius, audit=False):
    """For each cell, count other cells with each annotation in the same disk and landmark."""
    require(
        len(owner) == len(xy) == len(flags) and flags.shape[1] == 3 and flags.dtype == bool,
        "Count shape",
    )
    require(np.isfinite(xy).all() and radius > 0, "Non-finite location")
    out = np.zeros(flags.shape, dtype=np.int64)
    i, j = cKDTree(xy).query_pairs(radius, output_type="ndarray").T
    take = owner[i] == owner[j]
    a, b = i[take], j[take]
    np.add.at(out, a, flags[b])
    np.add.at(out, b, flags[a])
    if audit:
        # Grouping first and checking every within-landmark distance is independent of the tree.
        order = np.argsort(owner)
        ends = np.r_[0, 1 + np.flatnonzero(owner[order][1:] != owner[order][:-1]), len(order)]
        ref = np.zeros_like(out)
        for lo, hi in pairwise(ends):
            indices = order[lo:hi]
            if len(indices) > 1:
                adjacency = cdist(xy[indices], xy[indices]) <= radius
                np.fill_diagonal(adjacency, False)
                ref[indices] = adjacency.astype(np.int64) @ flags[indices].astype(np.int64)
        require(np.array_equal(ref, out), "Different immune neighbor counts")
    return out


def endpoints(neighbors):
    """A disk without eligible neighbors has no composition observation."""
    t, mac, imm = neighbors.T
    both = t + mac
    require(((t >= 0) & (mac >= 0) & (imm >= both)).all(), "Overlapping immune classes")
    any_side = both > 0
    all_disks = np.ones(len(t), dtype=bool)
    return {
        "either": (all_disks, any_side),
        "t": (all_disks, t > 0),
        "mac": (all_disks, mac > 0),
        "t_mix": (any_side, t / np.maximum(1, both)),
        "t_immune": (imm > 0, t / np.maximum(1, imm)),
        "t_given": (any_side, t > 0),
        "mac_given": (any_side, mac > 0),
    }


def comparison(xy, owner, d, flags, groups, capture=None):
    require((d > 0).all() and np.isfinite(d).all(), "Non-exterior cell")
    require(
        not (flags[:, 0] & flags[:, 1]).any() and not ((flags[:, 0] | flags[:, 1]) & ~flags[:, 2]).any(),
        "Invalid cell annotations",
    )
    by_radius = {r: endpoints(counts(xy, owner, flags, r, r == 30)) for r in (20, 30, 40)}
    output = {}
    for name, (pool, exposed) in groups.items():
        require(not (pool & flags[:, 2]).any(), "Immune cell included as a fibroblast")
        output[name] = {}
        for mode, (radius, width) in MODES.items():
            ids = [owner]
            if width is not None:
                ids.append(np.ceil(d / width))
            if mode == "capture":
                if capture is None:
                    continue
                ids.append(capture)
            key = stats.codes(*ids)
            rows = {}
            for endpoint, (use, value) in by_radius[radius].items():
                left = pool & use & exposed
                right = pool & use & ~exposed
                rows[endpoint] = stats.match(left, right, value, key)
            output[name][mode] = rows
    return {"counts_audited": len(d), "results": output}


def wall(i):
    code = sources()
    row = core.roster()[i]
    t, _, _, _, files = core.load(row, False)
    t = t[t.distance_um <= 40].reset_index(drop=True)
    groups = {
        "wall_frc": (t.fibroblast.to_numpy(bool), t.frc.to_numpy(bool)),
        "wall_ccl": ((t.rna_fibroblast & ~t.immune).to_numpy(bool), t.ccl.to_numpy(bool)),
    }
    obs = comparison(
        t[["x_um", "y_um"]].to_numpy(),
        t.profile_id.to_numpy(),
        t.distance_um.to_numpy(),
        t[["t_cell", "macrophage", "immune"]].to_numpy(bool),
        groups,
        t.nonccl.to_numpy(),
    )
    verify(code)
    verify(files)
    records.seal(
        CACHE / f"{i:02d}.json",
        {"code": code, "files": files, "section": i, "donor": row["donor"], **obs},
    )
    print("Wall", i, obs["counts_audited"])


def extra():
    code = sources()
    parent = records.receipt(atlas.OUT)
    verify(parent["sources"])
    selection, frames, qc = atlas_data.samples()
    require(qc == parent["linkage"], "Changed linked data")
    names = sorted(
        {r["donor"] for r in selection.values()}, key=lambda d: digest(["atlas-centroid-check-v1", d])
    )
    keep = {s: r for s, r in selection.items() if r["group"] in atlas_data.NEW}
    data, _ = atlas_position.layout({s: frames[s] for s in keep})
    rows = []
    for i, (sample, z) in enumerate(sorted(data.items())):
        xy = z["xy"]
        d, owner = cKDTree(xy[z["ve"]]).query(xy)
        require(np.allclose(d, z["distance"], rtol=0, atol=1.0e-9), "Landmark change")
        e = z["epithelial_distance"]
        take = z["connected"] & ~z["tied"] & z["nonve"] & np.isfinite(e) & (e > 20) & (d > 0) & (d <= 45)
        groups = {"atlas_frc": (z["fibroblast"][take], z["frc"][take])}
        flags = np.column_stack([z[k][take] for k in ("t_cell", "macrophage", "immune")])
        obs = comparison(xy[take], owner[take], d[take], flags, groups)
        donor = f"X{names.index(keep[sample]['donor']) + 1:02d}"
        rows.append({"section": i, "donor": donor, **obs})
        print("Centroid", i, obs["counts_audited"])
    require(len(rows) == 22 and len({v["donor"] for v in rows}) == 9, "Unexpected donors")
    verify(code)
    records.seal(CACHE / "extra.json", {"code": code, "rows": rows})


def reduce_sections(rows):
    require(len(rows) == len({v["section"] for v in rows}), "Duplicate section")
    groups = defaultdict(list)
    kept = []
    for v in rows:
        if v["weight"] >= 1 and v["delta"] is not None:
            kept.append(v)
            groups[v["donor"]].append(v)
    individuals = []
    for donor, sample in sorted(groups.items()):
        left, right = [float(np.mean([r[k] for r in sample])) for k in ("left", "right")]
        require(
            abs(left - right - np.mean([r["delta"] for r in sample])) < 1e-12, "Mismatched difference"
        )
        individuals.append(
            {"donor": donor, "samples": len(sample), "left": left, "right": right, "delta": left - right}
        )
    return {
        "n": len(individuals),
        "samples": len(kept),
        **{k: sum(v[k] for v in kept) for k in ("used1", "used0", "strata")},
        **{
            k: float(np.mean([r[k] for r in individuals])) if individuals else None
            for k in ("left", "right")
        },
        "values": individuals,
        **ordering.describe([r["delta"] for r in individuals]),
    }


def summary():
    plan = readj(PLAN)
    require(plan["seed"] == stats.SEED and plan["bootstrap"] == stats.BOOT, "Different bootstrap")
    code = sources()
    traces = []
    walls = []
    for i, meta in enumerate(core.roster()):
        f = CACHE / f"{i:02d}.json"
        part = records.receipt(f)
        require(
            part["code"] == code and part["section"] == i and part["donor"] == meta["donor"],
            "Stale wall samples",
        )
        verify(part["files"])
        walls.append(part)
        traces.append(sha(f))
    extra_samples = records.receipt(CACHE / "extra.json")
    traces.append(sha(CACHE / "extra.json"))
    require(extra_samples["code"] == code, "Stale additional samples")
    centers = extra_samples["rows"]
    checks = {}
    for k, block in (("wall_frc", walls), ("wall_ccl", walls), ("atlas_frc", centers)):
        checks[k] = {}
        for mode in block[0]["results"][k]:
            estimates = {}
            for endpoint in TARGETS:
                estimates[endpoint] = reduce_sections(
                    [
                        {"section": v["section"], "donor": v["donor"], **v["results"][k][mode][endpoint]}
                        for v in block
                    ]
                )
                if mode == "base":
                    point = estimates[endpoint]
                    print(
                        k,
                        endpoint,
                        *(
                            point[field]
                            for field in ("n", "samples", "pos", "used1", "used0", "mean", "ci")
                        ),
                    )
            require(
                all(
                    estimates[ep][field] == estimates["t_mix"][field]
                    for ep in ("t_given", "mac_given")
                    for field in ("used1", "used0", "strata", "n", "samples")
                ),
                "Conditional support changed",
            )
            checks[k][mode] = estimates
    previous = records.receipt(core.RESULT / "posthoc.json")["tests"]["stroma"]
    for endpoint, old in [("t", "frc_same_r"), ("mac", "frc_mac")]:
        current = checks["wall_frc"]["base"][endpoint]
        require(
            all(
                current[k] == previous[old][k]
                for k in ("n", "mean", "ci", "pos", "used1", "used0", "strata")
            ),
            "Existing occupancy failed to reproduce",
        )
    verify(code)
    records.seal(
        OUT,
        {
            "status": "verified",
            "scope": "post_hoc_fibroblast_neighborhood",
            "sources": code,
            "private_receipts": digest(traces),
            "plan": plan,
            "counts_audited": {
                "walls": sum(v["counts_audited"] for v in walls),
                "centers": sum(v["counts_audited"] for v in centers),
            },
            "checks": checks,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.summary:
        summary()
    elif args.extra:
        extra()
    else:
        wall(records.job_index(args.index, 20))
