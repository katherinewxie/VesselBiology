"""Paired epithelial-context sensitivity on the two stromal measurements."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from arborst.common import digest, hash_files, readj, require, sha, verify
from biology import allocation, geometry
from refinement import records

from . import contrasts, core, ordering, stats

PLAN = Path("discovery/context_plan.json")
CACHE = core.CACHE / "context"
OUT = core.RESULT / "context.json"
MODES = ("base", "cut100", "cut200", "mass1", "capture", "B", "C")
MARKERS = ("frc", "ccl")
SIDES = ("adjacent", "remote")
BANDS = ("near", "far")


def sources():
    return hash_files(
        [
            Path(__file__),
            PLAN,
            *(
                Path("discovery") / f"{k}.py"
                for k in ("contrasts", "space", "stats", "core", "ordering", "labels")
            ),
            Path("discovery/ordering_plan.json"),
            Path("biology/allocation.py"),
            Path("biology/geometry.py"),
            core.RESULT / "summary.json",
        ]
    )


def selection(d, epi, cut):
    """Keep position cutoffs identical between cell and area computations."""
    return {
        "adjacent": (epi > 20) & (epi < cut),
        "remote": np.isfinite(epi) & (epi >= cut),
        "near": (d > 0) & (d <= 20),
        "far": (d > 40) & (d <= 80),
    }


def contrast(t, mode):
    require(mode in MODES, "Unknown context check")
    masks = selection(t.distance_um, t.epi_um, {"cut100": 100, "cut200": 200}.get(mode, 150))
    strata = contrasts.spatial(t, 250, 0, *([t.nonccl] if mode == "capture" else []))
    data = {}
    for k, den, y in (("frc", t.fibroblast, t.frc), ("ccl", t.rna_fibroblast, t.ccl)):
        data[k] = {}
        for side in SIDES:
            use = den & masks[side]
            data[k][side] = stats.match(use & masks["near"], use & masks["far"], y, strata)
    return data


def regions(mask, epi, part, sh):
    require(mask.shape == epi.shape and part.pitch == 1.0, "Mismatched tissue")
    depth = (
        cv2.distanceTransform(np.uint8(~epi), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        if epi.any()
        else np.full(mask.shape, np.inf, dtype=np.float32)
    )
    result = {side: {band: 0 for band in BANDS} for side in SIDES}
    counts = np.zeros(len(geometry.SHELLS), dtype=np.int64)
    for start in range(0, len(mask), 64):
        y, x = np.nonzero(mask[start : start + 64])
        if not len(x):
            continue
        y += start
        q = part.query(part.coords(y, x))
        ok = q.owner >= 0
        d = q.distance[ok]
        m = selection(d, depth[y[ok], x[ok]], 150.0)
        counts += np.bincount(np.searchsorted(geometry.CUTS, d, side="left"), minlength=len(counts))
        for side in SIDES:
            for band in BANDS:
                result[side][band] += int((m[side] & m[band]).sum())
    reference = sh.groupby("shell", observed=True).area_um2.sum()
    require(
        all(reference[k] == n for k, n in zip(geometry.SHELLS, counts, strict=True)),
        "Area replay failed",
    )
    return result


def densities(t, areas):
    m = selection(t.distance_um, t.epi_um, 150.0)
    out = {}
    for side in SIDES:
        out[side] = {}
        for band in BANDS:
            take = m[side] & m[band]
            out[side][band] = {
                "area": areas[side][band],
                "frc": int((take & t.frc).sum()),
                "other": int((take & t.fibroblast & ~t.frc).sum()),
                "ccl": int((take & t.rna_fibroblast & t.ccl).sum()),
                "negative": int((take & t.rna_fibroblast & ~t.ccl).sum()),
            }
    return out


def run(i):
    code = sources()
    source, roster, _ = allocation.setup()
    row = core.roster()[i]
    name = row["section"]
    require(name == roster[i]["section"], "Wrong region")
    t, _, sh, variants, files = core.load(row, True)
    results = {mode: contrast(variants.get(mode, t), mode) for mode in MODES}
    print("Common support", i, {k: [r["weight"] for r in results["base"][k].values()] for k in MARKERS})
    p, _, mask, origin = allocation.load(source, roster[i])
    part = geometry.Partition(p, mask, section=name, origin_um=origin)
    with np.load(source.source(f"data/derived/inputs/{name}/support.npz")) as f:
        epi = f["epithelial"]
    areas = regions(mask, epi, part, sh)
    verify(files)
    verify(code)
    records.seal(
        CACHE / f"{i:02d}.json",
        {
            "index": i,
            "code": code,
            "files": files,
            "raw_digest": digest(source.inputs),
            "estimates": results,
            "counts": densities(t, areas),
        },
    )
    print("Area checked", i, areas)


def paired(rows, threshold):
    """Both strata must be estimable in the same section before donor aggregation."""
    require(len({r["section"] for r in rows}) == len(rows), "Duplicate section")
    groups = defaultdict(list)
    used = []
    for row in rows:
        if all(row[s]["weight"] >= threshold and row[s]["delta"] is not None for s in SIDES):
            groups[row["donor"]].append(row)
            used.append(row)
    donor_rows = []
    for name, block in sorted(groups.items()):
        estimate = {
            s: {
                k: float(np.mean([r[s][field] for r in block]))
                for k, field in (("near", "left"), ("far", "right"), ("delta", "delta"))
            }
            for s in SIDES
        }
        gap = estimate["remote"]["delta"] - estimate["adjacent"]["delta"]
        require(
            abs(gap - np.mean([r["remote"]["delta"] - r["adjacent"]["delta"] for r in block])) < 1.0e-12,
            "Section pairing failed",
        )
        donor_rows.append({"donor": name, "sections": len(block), "delta": gap, **estimate})
    effect = ordering.describe([v["delta"] for v in donor_rows])
    summary = {
        "n": len(groups),
        "sections": len(used),
        "values": donor_rows,
        "delta": effect["mean"],
        "interval": effect["ci"],
        "positive": effect["pos"],
        "negative": effect["neg"],
        "loo": effect["loo"],
    }
    for side in SIDES:
        summary[side] = {k: sum(v[side][k] for v in used) for k in ("used0", "used1", "strata")}
        for field in ("near", "far", "delta"):
            stats_here = ordering.describe([v[side][field] for v in donor_rows])
            summary[side][field] = stats_here["mean"]
            if field == "delta":
                summary[side]["interval"] = stats_here["ci"]
    return summary, groups


def density_summary(groups, marker):
    keys = ["frc", "other"] if marker == "frc" else ["ccl", "negative"]
    data = {}
    for s in SIDES:
        data[s] = {}
        for band in BANDS:
            rows = [r["counts"][s][band] for values in groups.values() for r in values]
            require(all(v["area"] > 0 for v in rows), "Missing tissue area for paired cells")
            summary = {"area_um2": sum(v["area"] for v in rows)}
            for key in keys:
                donor_values = []
                for values in groups.values():
                    cells = [r["counts"][s][band] for r in values]
                    donor_values.append(float(np.mean([v[key] * 1.0e6 / v["area"] for v in cells])))
                summary[key] = {"count": sum(v[key] for v in rows), **ordering.describe(donor_values)}
            data[s][band] = summary
    return data


def summarize():
    code = sources()
    plan = readj(PLAN)
    require(stats.SEED == plan["seed"] and stats.BOOT == plan["bootstrap"], "Bootstrap changed")
    primary = records.receipt(core.RESULT / "summary.json")
    verify(primary["sources"])
    meta = core.roster()
    records_here = []
    paths = []
    for i in range(len(meta)):
        path = CACHE / f"{i:02d}.json"
        row = records.receipt(path)
        require(row["index"] == i and row["code"] == code, "Stale context file")
        verify(row["files"])
        records_here.append(row)
        paths.append(sha(path))
    measurements = {}
    for marker in MARKERS:
        measurements[marker] = {}
        for mode in MODES:
            rows = [
                {
                    "section": i,
                    "donor": meta[i]["donor"],
                    "counts": rec["counts"],
                    **rec["estimates"][mode][marker],
                }
                for i, rec in enumerate(records_here)
            ]
            summary, groups = paired(rows, 1.0 if mode == "mass1" else 5.0)
            if mode == "base":
                summary["density"] = density_summary(groups, marker)
            measurements[marker][mode] = summary
            print(
                marker,
                mode,
                summary["n"],
                summary["sections"],
                summary["positive"],
                [summary[s]["delta"] for s in SIDES],
                summary["delta"],
                summary["interval"],
            )
    verify(code)
    records.seal(
        OUT,
        {
            "status": "verified",
            "scope": "post_hoc_epithelial_context",
            "sources": code,
            "private_receipts": digest(paths),
            "plan": plan,
            "checks": measurements,
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--index", type=int)
    arg.add_argument("--summary", action="store_true")
    args = arg.parse_args()
    if args.summary:
        summarize()
    else:
        run(records.job_index(args.index, 20))
