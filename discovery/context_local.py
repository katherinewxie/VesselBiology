"""Post hoc epithelial-context sensitivity with all four groups inside each tile.

Each sample is analyzed on its own coordinate grid. Both epithelial sides
receive the same mixture of matched tiles within a connected tissue island.
"""

from __future__ import annotations

import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from arborst.common import digest, hash_files, require, sha, verify
from refinement import records

from . import atlas, atlas_context, atlas_data, atlas_position, atlas_stats, context, core, stats

OUT = Path("results/discovery/context_local.json")
SIDES = ("adjacent", "remote")
SETTINGS = {
    "base": (150, 5, 0),
    "mass1": (150, 1, 0),
    "cut100": (100, 5, 0),
    "cut200": (200, 5, 0),
    "shift125": (150, 5, 125),
}
SUPPORT = ("included", "no_joint_tile", "below_floor")


def side_estimates(tile, depth, near, event, active, size):
    """Within a side, match on the original epithelial stratum before averaging."""
    key, g = np.unique(np.column_stack((tile[active], depth[active])), axis=0, return_inverse=True)
    i, y = near[active], event[active]
    a, b, u, v = (np.bincount(g[k], minlength=len(key)) for k in (i, ~i, i & y, ~i & y))
    paired = (a > 0) & (b > 0)
    t = key[paired, 0].astype(int)
    a, b, u, v = (z[paired] for z in (a, b, u, v))
    w = a * b / (a + b)

    def total(values):
        return np.bincount(t, weights=values, minlength=size).astype(float)

    # Near and far terms are weighted numerators until both sides have support.
    return {
        "mass": total(w),
        "near": total(w * u / a),
        "far": total(w * v / b),
        "matched_near": total(a),
        "matched_far": total(b),
        "strata": np.bincount(t, minlength=size),
    }


def check_side(side, original):
    """Recover the earlier single-context estimate before imposing joint support."""
    w = side["mass"].sum()
    reference = original["weight"] if "weight" in original else original["overlap"]
    require(abs(w - reference) < 1e-9, "Original side mass changed")
    for name, field in (("near", "left"), ("far", "right")):
        if w > 0:
            require(abs(side[name].sum() / w - original[field]) < 1e-12, "Original fractions changed")
        else:
            require(original[field] is None, "Missing support treated as zero")


def local(tile_keys, depth, epi, near, far, event, denominator, cut, original=None):
    """Pair the two epithelial contexts at a fixed tile and connected component."""
    depth, epi, near, far, event, denominator = map(
        np.asarray, (depth, epi, near, far, event, denominator)
    )
    require(
        tile_keys.shape == (len(epi), 3)
        and depth.shape == epi.shape == near.shape == far.shape == event.shape == denominator.shape
        and near.dtype == far.dtype == event.dtype == denominator.dtype == bool
        and not (near & far).any(),
        "Invalid local inputs",
    )
    keep = denominator & (near | far) & np.isfinite(epi) & (epi > 20)
    keys, tile = np.unique(tile_keys[keep], axis=0, return_inverse=True)
    remote = epi[keep] >= cut
    sides = {}
    for side in SIDES:
        use = remote if side == "remote" else ~remote
        s = side_estimates(tile, depth[keep], near[keep], event[keep], use, len(keys))
        if original is not None:
            check_side(s, original[side])
        sides[side] = s
    a, b = (sides[k]["mass"] for k in SIDES)
    ok = (a > 0) & (b > 0)
    joint = (a[ok] * b[ok]) / (a[ok] + b[ok])
    out = {
        "tiles": int(ok.sum()),
        "weight": float(joint.sum()),
        "eligible": int(keep.sum()),
        "delta": None,
    }
    for name, s in sides.items():
        result = {
            "supported_tiles": int((s["mass"] > 0).sum()),
            "matched_near": int(s["matched_near"][ok].sum()),
            "matched_far": int(s["matched_far"][ok].sum()),
            "strata": int(s["strata"][ok].sum()),
            "near": None,
            "far": None,
            "delta": None,
        }
        if len(joint):
            for k in ("near", "far"):
                result[k] = float(np.average(s[k][ok] / s["mass"][ok], weights=joint))
            result["delta"] = result["near"] - result["far"]
        out[name] = result
    if len(joint):
        out["delta"] = out["remote"]["delta"] - out["adjacent"]["delta"]
        require(
            all(out[s][k] >= out["tiles"] for s in SIDES for k in ("matched_near", "matched_far")),
            "A tile lacks common support",
        )
    return out


def status(row, floor):
    if row["tiles"] == 0:
        return "no_joint_tile"
    # Avoid dropping a sample whose exact overlap equals the integer threshold.
    return "included" if row["weight"] >= floor - 1e-12 else "below_floor"


def donor_value(name, rows, floor):
    states = Counter(status(r, floor) for r in rows)
    valid = [r for r in rows if status(r, floor) == "included"]
    out = {
        "donor": name,
        "samples_in_scope": len(rows),
        "samples": len(valid),
        "support": {k: states[k] for k in SUPPORT},
        "tiles": sum(r["tiles"] for r in valid),
        "delta": float(np.mean([r["delta"] for r in valid])) if valid else None,
    }
    for s in SIDES:
        out[s] = {
            k: float(np.mean([r[s][k] for r in valid])) if valid else None
            for k in ("near", "far", "delta")
        }
    return out


def summarize(rows, setting, seed):
    """Keep samples and tiles nested inside a single paired donor vector."""
    cut, floor, offset = SETTINGS[setting]
    values = [
        donor_value(d, [r for r in rows if r["donor"] == d], floor)
        for d in sorted({r["donor"] for r in rows})
    ]
    available = [r for r in values if r["delta"] is not None]
    valid = [r for r in rows if status(r, floor) == "included"]
    n = len(available)
    ix = np.random.default_rng(seed).integers(n, size=(20000, n)) if n >= 2 else None

    def estimate(x):
        if not x:
            return None, None
        v = np.array(x, dtype=float)
        require(np.isfinite(v).all(), "Missing value in a paired mean")
        ci = np.quantile(v[ix].mean(axis=1), [0.025, 0.975]).tolist() if n >= 2 else None
        return float(v.mean()), ci

    differences = [r["delta"] for r in available]
    mean, interval = estimate(differences)
    out = {
        "threshold_um": cut,
        "minimum_joint_weight": floor,
        "shift_um": offset,
        "n": n,
        "donors_in_scope": len(values),
        "samples": len(valid),
        "samples_in_scope": len(rows),
        "support": {k: sum(q["support"][k] for q in values) for k in SUPPORT},
        "tiles": sum(r["tiles"] for r in valid),
        "tiles_before_floor": sum(r["tiles"] for r in rows),
        "positive": sum(d > 1e-12 for d in differences),
        "negative": sum(d < -1e-12 for d in differences),
        "ties": sum(abs(d) <= 1e-12 for d in differences),
        "delta": mean,
        "interval": interval,
        "values": values,
    }
    for s in SIDES:
        out[s] = {k: sum(r[s][k] for r in valid) for k in ("matched_near", "matched_far", "strata")}
        for k in ("near", "far", "delta"):
            value, ci = estimate([r[s][k] for r in available])
            out[s][k] = value
            out[s]["interval" if k == "delta" else k + "_interval"] = ci
    require(out["samples"] == out["support"]["included"], "Inconsistent sample eligibility")
    if n:
        require(
            abs(mean - out["remote"]["delta"] + out["adjacent"]["delta"]) < 1e-12,
            "Mismatched paired donors",
        )
    return out


def wall_sample(task):
    index, row, path, expected_hash = task
    prior = records.receipt(path)
    require(sha(path) == expected_hash and prior["index"] == index, "Changed parent sample")
    t, _, _, _, files = core.load(row)
    require(all(prior["files"][k] == v for k, v in files.items()), "Changed wall input")
    out = {}
    for mode, (cut, _, shift) in SETTINGS.items():
        if mode == "mass1":
            continue
        mask = context.selection(t.distance_um, t.epi_um, cut)
        xy = np.floor((t[["x_um", "y_um"]].to_numpy() + shift) / 250).astype(int)
        keys = np.column_stack((t.support_component, xy))
        for marker, y, den in (("frc", t.frc, t.fibroblast), ("ccl", t.ccl, t.rna_fibroblast)):
            ref = prior["estimates"][mode][marker] if not shift else None
            out[marker, mode] = {
                "donor": row["donor"],
                **local(keys, t.depth, t.epi_um, mask["near"], mask["far"], y, den, cut, ref),
            }
    verify(files)
    return out


def wall_checks(wall):
    roster = core.roster()
    paths = [context.CACHE / f"{i:02d}.json" for i in range(len(roster))]
    pins = [sha(path) for path in paths]
    require(len(paths) == 20 and digest(pins) == wall["private_receipts"], "Wrong wall receipts")
    tasks = [(i, row, paths[i], pins[i]) for i, row in enumerate(roster)]
    workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(wall_sample, tasks))
    return {
        f"wall_{marker}": {
            key: summarize([r[marker, "base" if key == "mass1" else key] for r in rows], key, stats.SEED)
            for key in SETTINGS
        }
        for marker in ("frc", "ccl")
    }


def atlas_checks(prior):
    original = records.receipt(atlas.OUT)
    verify(original["sources"])
    selection, frames, qc = atlas_data.samples()
    require(qc == original["linkage"], "Different atlas linkage")
    names = sorted(
        {v["donor"] for v in selection.values()},
        key=lambda d: digest(["atlas-centroid-check-v1", d]),
    )
    retain = {s: r for s, r in selection.items() if r["group"] in atlas_data.NEW}
    data, _ = atlas_position.layout({s: frames[s] for s in retain})
    results = {}
    for mode, (cut, _, shift) in SETTINGS.items():
        if mode == "mass1":
            continue
        rows = []
        for sample, d in sorted(data.items()):
            _, near, far, bins = next(atlas.contrasts(d, "shift125" if shift else "base"))
            donor = f"X{names.index(retain[sample]['donor']) + 1:02d}"
            ref = atlas_context.sample(d, cut) if not shift else None
            measured = local(
                bins[:, :3],
                bins[:, 3],
                d["epithelial_distance"],
                near,
                far,
                d["frc"],
                d["fibroblast"],
                cut,
                ref,
            )
            rows.append({"donor": donor, **measured})
        require(len(rows) == 22, "Unexpected atlas size")
        results[mode] = summarize(rows, mode, atlas_stats.SEED)
        if mode == "base":
            results["mass1"] = summarize(rows, "mass1", atlas_stats.SEED)
    require(
        [r["donor"] for r in results["base"]["values"]]
        == [r["donor"] for r in prior["checks"]["base"]["values"]],
        "Changed atlas donors",
    )
    return results


def collect():
    sources = hash_files(
        [
            Path(__file__),
            context.OUT,
            atlas_context.OUT,
            *(
                Path("discovery") / f"{k}.py"
                for k in (
                    "context",
                    "core",
                    "atlas_context",
                    "atlas",
                    "atlas_data",
                    "atlas_position",
                    "atlas_stats",
                    "stats",
                )
            ),
        ]
    )
    wall = records.receipt(context.OUT)
    prior = records.receipt(atlas_context.OUT)
    verify(wall["sources"])
    verify(prior["sources"])
    require(
        stats.SEED == wall["plan"]["seed"]
        and atlas_stats.SEED == prior["bootstrap"]["seed"]
        and stats.BOOT == atlas_stats.BOOT == 20000,
        "Changed resampling policy",
    )
    checks = wall_checks(wall)
    print("Matched all wall inputs", flush=True)
    checks["atlas_frc"] = atlas_checks(prior)
    verify(sources)
    return {
        "status": "verified",
        "scope": "post hoc joint-tile sensitivity, descriptive only",
        "post_hoc": True,
        "sources": sources,
        "grid_um": 250,
        "contrast": "Remote minus adjacent difference in near-minus-far fractions, paired within tiles",
        "weights": "a*b/(a+b) within each epithelial bin; same formula for paired side totals per tile",
        "bootstrap": {"wall_seed": stats.SEED, "atlas_seed": atlas_stats.SEED, "donor_draws": 20000},
        "checks": checks,
    }


if __name__ == "__main__":
    record = collect()
    records.seal(OUT, record)
    require(records.receipt(OUT) == record, "Saved diagnostic differs")
    for key, options in record["checks"].items():
        for name, q in options.items():
            print(key, name, q["n"], q["samples"], q["tiles"], q["delta"], q["interval"])
