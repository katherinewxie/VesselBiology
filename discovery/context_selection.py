"""Replay the original epithelial contrasts on exactly the joint-tile samples.

This descriptive comparison changes sample selection first, then spatial
weighting. It introduces no additional outcome, cutoff or significance test.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from arborst.common import digest, hash_files, require, sha, verify
from refinement import records

from . import atlas, atlas_context, atlas_data, atlas_position, atlas_stats, context, core, stats
from . import context_local as local

OUT = Path("results/discovery/context_selection.json")
MODES = ("base", "mass1")


def wall_sample(task):
    i, row, path, pin = task
    parent = records.receipt(path)
    require(sha(path) == pin and parent["index"] == i, "Unverified wall sample")
    t, _, _, _, files = core.load(row)
    require(all(parent["files"][k] == v for k, v in files.items()), "Changed wall input")
    estimates = context.contrast(t, "base")
    require(
        estimates == parent["estimates"]["base"] == parent["estimates"]["mass1"],
        "Original section-specific estimates changed",
    )
    masks = context.selection(t.distance_um, t.epi_um, 150)
    xy = np.floor(t[["x_um", "y_um"]].to_numpy() / 250).astype(int)
    keys = np.column_stack((t.support_component, xy))
    out = {}
    for marker, y, den in (("frc", t.frc, t.fibroblast), ("ccl", t.ccl, t.rna_fibroblast)):
        original = estimates[marker]
        joint = local.local(keys, t.depth, t.epi_um, masks["near"], masks["far"], y, den, 150, original)
        out[marker] = (
            {"donor": row["donor"], "section": i, **original},
            {"donor": row["donor"], **joint},
        )
    verify(files)
    return out


def wall_inputs(parent):
    roster = core.roster()
    paths = [context.CACHE / f"{i:02d}.json" for i in range(len(roster))]
    pins = [sha(path) for path in paths]
    require(len(paths) == 20 and digest(pins) == parent["private_receipts"], "Changed wall receipts")
    tasks = [(i, row, paths[i], pins[i]) for i, row in enumerate(roster)]
    workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        samples = list(executor.map(wall_sample, tasks))
    return {f"wall_{marker}": [s[marker] for s in samples] for marker in ("frc", "ccl")}


def atlas_inputs():
    source = records.receipt(atlas.OUT)
    verify(source["sources"])
    selection, frames, qc = atlas_data.samples()
    require(qc == source["linkage"], "Changed atlas linkage")
    names = sorted(
        {r["donor"] for r in selection.values()},
        key=lambda d: digest(["atlas-centroid-check-v1", d]),
    )
    retain = {s: r for s, r in selection.items() if r["group"] in atlas_data.NEW}
    data, _ = atlas_position.layout({s: frames[s] for s in retain})
    rows = []
    for sample, d in sorted(data.items()):
        donor = f"X{names.index(retain[sample]['donor']) + 1:02d}"
        original = atlas_context.sample(d, 150)
        _, near, far, bins = next(atlas.contrasts(d, "base"))
        joint = local.local(
            bins[:, :3],
            bins[:, 3],
            d["epithelial_distance"],
            near,
            far,
            d["frc"],
            d["fibroblast"],
            150,
            original,
        )
        rows.append(
            (
                {"donor": donor, "group": retain[sample]["group"], **original},
                {"donor": donor, **joint},
            )
        )
    require(len(rows) == 22, "Changed atlas sample count")
    return rows


def select(pairs, floor):
    """Use each section's own support, never a donor-level inclusion flag."""
    selected = []
    for original, joint in pairs:
        require(original["donor"] == joint["donor"], "Mismatched donor")
        if local.status(joint, floor) == "included":
            for s in local.SIDES:
                side = original[s]
                w = side["weight"] if "weight" in side else side["overlap"]
                require(w >= floor and side["delta"] is not None, "Joint support exceeds original")
            selected.append(original)
    return selected


def compare(pairs, mode, is_atlas, original, joint):
    """Validate both parent analyses before standardizing their sample sets."""
    _, floor, _ = local.SETTINGS[mode]
    count = "samples" if is_atlas else "sections"
    seed = atlas_stats.SEED if is_atlas else stats.SEED

    def native(rows):
        if is_atlas:
            return atlas_context.aggregate(rows, 150, floor)
        return context.paired(rows, floor)[0]

    earlier = native([r for r, _ in pairs])
    reference = {k: v for k, v in original.items() if k != "density"}
    require(earlier == reference, "Original context results changed")
    repeated = local.summarize([r for _, r in pairs], mode, seed)
    require(repeated == joint, "Joint-tile analysis changed")
    rows = select(pairs, floor)
    matched = native(rows)
    require(
        matched[count] == len(rows) == joint["samples"] and matched["n"] == joint["n"],
        "Inconsistent paired denominators",
    )
    donors = {v["donor"]: v for v in matched["values"]}
    values = []
    for ref in joint["values"]:
        v = donors.get(ref["donor"])
        require((v[count] if v else 0) == ref["samples"], "Different donor coverage")
        values.append(
            {
                "donor": ref["donor"],
                "samples": ref["samples"],
                "delta": v["delta"] if v else None,
                **{
                    side: {key: v[side][key] if v else None for key in ("near", "far", "delta")}
                    for side in local.SIDES
                },
            }
        )
    return {
        "minimum_joint_weight": floor,
        "n": matched["n"],
        "samples": matched[count],
        "donors_in_scope": joint["donors_in_scope"],
        "samples_in_scope": joint["samples_in_scope"],
        "values": values,
        **{k: matched[k] for k in ("delta", "interval", "positive", "negative")},
        **{
            side: {k: matched[side][k] for k in ("near", "far", "delta", "interval")}
            for side in local.SIDES
        },
        "original_all": {
            "samples": earlier[count],
            **{k: earlier[k] for k in ("n", "delta", "interval")},
        },
        "joint_tile": {k: joint[k] for k in ("n", "samples", "delta", "interval")},
    }


def collect():
    sources = hash_files(
        [
            Path(__file__),
            context.OUT,
            atlas_context.OUT,
            local.OUT,
            atlas.OUT,
            Path("discovery/ordering.py"),
        ]
    )
    wall, extra, joint = (records.receipt(p) for p in (context.OUT, atlas_context.OUT, local.OUT))
    for r in (wall, extra, joint):
        verify(r["sources"])
    inputs = wall_inputs(wall)
    inputs["atlas_frc"] = atlas_inputs()
    checks = {}
    for key, pairs in inputs.items():
        is_atlas = key == "atlas_frc"
        prior = extra["checks"] if is_atlas else wall["checks"][key.removeprefix("wall_")]
        checks[key] = {
            mode: compare(pairs, mode, is_atlas, prior[mode], joint["checks"][key][mode])
            for mode in MODES
        }
    verify(sources)
    verify(joint["sources"])
    return {
        "status": "verified",
        "post_hoc": True,
        "scope": "Original context weights restricted to the exact joint-tile sample set",
        "threshold_um": 150,
        "bootstrap": joint["bootstrap"],
        "sources": sources,
        "checks": checks,
    }


if __name__ == "__main__":
    r = collect()
    records.seal(OUT, r)
    require(records.receipt(OUT) == r, "Changed sample-selection results")
    for key, modes in r["checks"].items():
        for name, q in modes.items():
            print(key, name, q["n"], q["samples"], q["delta"], q["interval"])
