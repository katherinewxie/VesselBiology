"""Verify immune-protein measurements, then release donor summaries only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import DER, digest, hash_files, require, sha, verify
from refinement import records

from . import core, protein, protein_checked, protein_ranges, protein_stats, protein_tiles, stats

PUBLIC = Path("results/discovery/protein.json")
LOCAL = protein_ranges.CACHE
AUDIT_SAMPLE = 128


def sources():
    return {
        **protein.sources(),
        **hash_files(
            [
                Path(__file__),
                Path(protein_stats.__file__),
                Path(core.__file__),
                Path(core.space.__file__),
                Path(stats.__file__),
                Path(core.labels.__file__),
                Path("discovery/plan.json"),
                core.space.LOCK,
            ]
        ),
    }


def check_table(frame, length):
    suffixes = ["", "_r2", "_r6", *(f"_s{k}" for k in protein_stats.SHIFT_KEYS)]
    fields = [*protein.CHANNELS, "support"]
    require(
        frame.columns.is_unique
        and np.array_equal(frame.cell_id, np.arange(length))
        and set(frame) == {"cell_id", *(s + m for s in fields for m in suffixes)},
        "Incomplete protein table or incorrect cell order",
    )
    for suffix in suffixes:
        quality = frame["support" + suffix]
        require(quality.between(0, 1).all(), "Unbounded disk coverage")
        for key in protein.CHANNELS:
            means = frame[key + suffix]
            require(
                means.notna().equals(quality.ge(protein.MIN_SUPPORTED))
                and means.dropna().between(0, 65535).all(),
                "Missing or unbounded protein signal",
            )


def sample_disks(xy, table, valid, images, seed):
    """Independent brute-force remeasurement on a deterministic sample of true positions."""
    n = min(AUDIT_SAMPLE, len(table))
    rng = np.random.default_rng(seed)
    for j in rng.choice(len(table), n, replace=False):
        x, y = xy[j]
        dx, dy = np.meshgrid(
            np.arange(np.floor(x) - 5, np.floor(x) + 6), np.arange(np.floor(y) - 5, np.floor(y) + 6)
        )
        disk = np.hypot(dx + 0.5 - x, dy + 0.5 - y) <= protein.RADIUS
        X, Y = dx[disk].astype(int), dy[disk].astype(int)
        inside = (X >= 0) & (X < valid.shape[1]) & (Y >= 0) & (Y < valid.shape[0])
        a, b = X[inside], Y[inside]
        good = valid[b, a]
        center = 0 <= x < valid.shape[1] and 0 <= y < valid.shape[0] and valid[int(y), int(x)]
        fraction = float(good.sum() / len(X)) if center else 0.0
        row = table.iloc[j]
        require(row.support == fraction, "Different disk coverage on replay")
        if fraction >= protein.MIN_SUPPORTED:
            for marker, image in images.items():
                require(row[marker] == np.mean(image[b[good], a[good]]), "Disk mean failed replay")
    return n


def check_matching(t, estimates):
    """Independent calculation of the matched means without factorized stratum keys."""
    frame = pd.DataFrame(
        {
            "component": t.support_component,
            "x": t.x_um // 250,
            "y": t.y_um // 250,
            "bin": pd.cut(t.epi_um, [0, 50, 150, 300, 600, np.inf], right=False, labels=False).fillna(4),
        }
    )
    near = t.distance_um.between(0, 20, inclusive="right")
    far = t.distance_um.between(40, 80, inclusive="right")
    columns = ["component", "x", "y", "bin"]
    for marker in protein_stats.STUDY:
        frame["z"] = (t[marker].rank() - 0.5) / t[marker].count()
        a, b = [frame[keep].groupby(columns).z.agg(["size", "count", "mean"]) for keep in (near, far)]
        paired = a.join(b, lsuffix="_a", rsuffix="_b", how="inner").dropna()
        result = estimates[marker]["primary"]
        require(len(paired) == result["strata"], "Matched strata changed")
        if len(paired):
            weights = 1 / (1 / paired.count_a + 1 / paired.count_b)
            require(
                np.allclose(
                    [
                        weights.sum(),
                        np.average(paired.mean_a, weights=weights),
                        np.average(paired.mean_b, weights=weights),
                    ],
                    [result["weight"], result["left"], result["right"]],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "Overlap estimate disagrees on replay",
            )


def load_section(f, i, row, scan, pins, inventories):
    name = row["section"]
    folder = LOCAL / name
    path = folder / "record.json"
    meta = records.receipt(path)
    original = DER / "inputs" / name
    registration = DER / "registration" / name
    expected = {}
    for k in protein_ranges.MARKERS:
        src = protein_ranges.location(scan, k)
        for token in (src, protein_tiles.ROOT / src.name):
            expected[str(token)] = inventories[str(token)]
    require(
        meta["index"] == i
        and meta["section"] == name
        and meta["scan"] == scan
        and meta["qc"]["cd31_replayed"]
        and meta["code"] == protein.sources()
        and meta["inventory"] == expected
        and set(meta["outputs"])
        == {str(folder / leaf) for leaf in ("cd45.npy", "cd3e.npy", "cells.parquet")},
        "Invalid marker input, section order or record",
    )
    pins[str(path)] = sha(path)
    for key, value in meta["registered_inputs"].items():
        if key == "runs/07.json":
            require(f.inputs[key] == value, "Unknown original release")
        else:
            f.source(key, value)
    verify(meta["outputs"])
    raw = pd.read_parquet(f.source(original / "cells.parquet"), columns=["x_um", "y_um", "call"])
    require(len(raw) == meta["centroids"], "Wrong cell count")
    table = pd.read_parquet(folder / "cells.parquet")
    check_table(table, len(raw))
    require(int(table.cd3e.count()) == meta["measured"], "Different missingness")
    images = {
        "cd3e": np.load(folder / "cd3e.npy", mmap_mode="r"),
        "cd45": np.load(folder / "cd45.npy", mmap_mode="r"),
        "dapi": np.load(f.source(registration / "dapi.npy"), mmap_mode="r"),
    }
    with np.load(f.source(original / "support.npz")) as archive:
        tissue = archive["tissue"] & ~archive["forbidden"]
    with np.load(f.source(registration / "support.npz")) as archive:
        valid = tissue & archive["valid"]
    grid = meta["qc"]["grid"]
    xy = raw[["x_um", "y_um"]].to_numpy(float) - [grid["x0"], grid["y0"]]
    checks = sample_disks(xy, table, valid, images, core.PLAN["seed"] + i)
    assigned, _, _, _, files = core.load(row)
    pins.update(files)
    keys = assigned.cell_id.to_numpy()
    require(
        len(keys) == len(set(keys))
        and (keys >= 0).all()
        and (keys < len(raw)).all()
        and np.array_equal(assigned[["x_um", "y_um"]], raw.iloc[keys][["x_um", "y_um"]])
        and not raw.iloc[keys].call.eq("blood").any(),
        "Unexpected tissue join",
    )
    t = assigned.merge(table, on="cell_id", validate="1:1")
    require(np.array_equal(t.cell_id, keys), "Lost or rearranged assigned cells")
    assays = protein_stats.section(t)
    check_matching(t, assays)
    return {
        "unit": {k: row[k] for k in ("donor", "scan", "condition", "section")},
        "qc": meta["qc"],
        "assigned": len(t),
        "valid": int(t.cd3e.count()),
        "audit": checks,
        "total": len(raw),
        "measured": meta["measured"],
        "near": int(t.distance_um.le(20).sum()),
        "near_valid": int(t.loc[t.distance_um.le(20), "cd3e"].count()),
        "far": int(t.distance_um.between(40, 80, inclusive="right").sum()),
        "far_valid": int(t.loc[t.distance_um.between(40, 80, inclusive="right"), "cd3e"].count()),
        "assays": assays,
        "agreement": protein_stats.agreement(t),
    }


def span(values):
    x = np.asarray(list(values), dtype=float)
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


def qc(rows):
    summary = {
        "cd31_replay": sum(r["qc"]["cd31_replayed"] for r in rows),
        "tre_p90_um": span(r["qc"]["tre_p90_um"] for r in rows),
        **{
            key: sum(r[key] for r in rows)
            for key in (
                "total",
                "measured",
                "assigned",
                "valid",
                "near",
                "near_valid",
                "far",
                "far_valid",
                "audit",
            )
        },
        "assigned_coverage": span(r["valid"] / r["assigned"] for r in rows),
        "images": {},
    }
    for marker in protein.CHANNELS:
        items = [r["qc"]["images"][marker] for r in rows]
        summary["images"][marker] = {
            "pixels": sum(y["pixels"] for y in items),
            "saturated": sum(y["saturated"] for y in items),
            "maximum": max(y["maximum"] for y in items),
            "zero_fraction": span(y["zero"] / y["pixels"] for y in items),
            "p50": span(y["quantiles"][1] for y in items),
            "p99": span(y["quantiles"][3] for y in items),
            "constant_sections": sum(y["quantiles"][0] == y["quantiles"][-1] for y in items),
        }
    return summary


def run():
    code = sources()
    f, original = protein_ranges.roster()
    rows = core.roster()
    require(
        [r["section"] for r in rows] == [r["section"] for r in original], "Different section rosters"
    )
    inventories = {}
    checks = []
    plans = []
    for scan, marker in protein_ranges.TASKS:
        strips, receipt, _, counts = protein_checked.validate(scan, marker)
        plans.extend(strips)
        inventories.update(receipt)
        checks.append(counts)
    pins = {}
    sections = []
    for i, (row, raw) in enumerate(zip(rows, original, strict=True)):
        data = load_section(f, i, row, raw["scan"], pins, inventories)
        sections.append(data)
        print("Rechecked", i, "assigned", data["assigned"], "supported", data["valid"], flush=True)
    summary = qc(sections)
    require(
        summary["total"] == 344696 and summary["cd31_replay"] == len(rows), "Unexpected study coverage"
    )
    result = {
        "schema": "arborst.discovery.protein.v1",
        "status": "verified",
        "scope": "Exploratory same-section CD3e and CD45 fluorescence at centroids under geometry A",
        "evidence": "Separate measurements on the same tissue. No cell counts or patient endpoints.",
        "sources": code,
        "private_output_manifest_sha256": digest(pins),
        "registration_manifest_sha256": digest(f.inputs),
        "inventory_manifest_sha256": digest(inventories),
        "sections": len(rows),
        "donors": len({r["donor"] for r in rows}),
        "acquisition": {
            "archive": "S-BIAD3788",
            "level": protein_ranges.LEVEL,
            "scans": len(protein_ranges.SCANS),
            "channels": list(protein_ranges.MARKERS),
            **protein_ranges.counts(plans),
            **{k: sum(r[k] for r in checks) for k in checks[0]},
        },
        "design": {
            "radius_um": protein.RADIUS,
            "min_support": protein.MIN_SUPPORTED,
            "shift_um": protein.SHIFT_UM,
            "shift_directions": len(protein_stats.SHIFT_KEYS),
            "near_um": [0, 20],
            "far_um": [40, 80],
            "block_um": 250,
            "depth_um": core.DEPTH,
            "minimum_weight": 5,
            "seed": stats.SEED,
            "bootstrap": stats.BOOT,
            "family": "Two-sided donor sign tests with two-marker Holm adjustment",
            "units": "Within-section midrank fractions. Multiply by 100 for percentile points.",
        },
        "qc": summary,
        **protein_stats.merge(sections),
    }
    verify({**code, **pins, **inventories})
    records.seal(
        LOCAL / "review.json",
        {
            "sources": code,
            "sections": sections,
            "registration": f.inputs,
            "inputs": pins,
            "inventory": inventories,
            "public": digest(result),
        },
    )
    records.seal(PUBLIC, result)
    for marker, z in result["markers"].items():
        print(marker, z["primary"]["n"], z["primary"]["mean"], z["primary"]["holm"])


if __name__ == "__main__":
    run()
