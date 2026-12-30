"""Lock the data inputs and recompute study summaries from cells, masks and tile ledgers."""

import zlib

import h5py
import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej
from arborst.xenium import Grid

from .core import CACHE, HERE, OUT, ROOT, SAMPLES, check, hashes, private, raw
from .outline import check_features
from .summary import comparison

SOURCE = [
    "configs/protocol.yaml",
    "configs/biology.yaml",
    "results/geometry_lock.json",
    "results/decision.json",
    "runs/biology/status.md",
    "renewal/plan.json",
    "blood_review/predict.py",
    "src/arborst/geometry.py",
    "src/arborst/xenium.py",
    "src/arborst/profiles.py",
    "src/arborst/components.py",
    "uv.lock",
]


def check_transfer():
    sections = readj(ROOT / "results/geometry_lock.json")["tested_sections"]
    rows = []
    for name in sections:
        info = readj(CACHE / "transfer" / (name + ".json"))
        check(ROOT, info["script"])
        require(
            info["section"] == name
            and sha(ROOT / "data/derived/inputs" / name / "cells.parquet") == info["frozen_cells"],
            "Human section key or checksum differs",
        )
        row = {"section": name, "donor": info["donor"], "n": info["cells"]}
        for run in ("full", "reduced"):
            row.update({f"{run}_{key}": v for key, v in info[run].items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    donors = df.groupby("donor").sum(numeric_only=True)
    require(
        len(df) == 20 and df.donor.nunique() == 8 and df.section.is_unique, "Human ablation coverage"
    )
    require((df.full_calls >= df.reduced_calls).all(), "Cannot gain calls on deletion")
    tsv(df, OUT / "transfer.tsv")
    results = {}
    for key in ["calls", "um2", "raw_um2", "profiles", "multi"]:
        b = donors["reduced_" + key]
        a = donors["full_" + key]
        results[key] = {
            "full": int(a.sum()),
            "reduced": int(b.sum()),
            "retained": float(b.sum() / a.sum()),
            "min": (b / a).min(),
            "max": (b / a).max(),
            "mean": (b / a).mean(),
        }
    return results


def weights(d, tile_profiles, entry, side, col):
    """Cross-check per-area rates using raw tile numerators and the saved weight column."""
    w = d[col + "_weight"].to_numpy()
    require((w >= 0).all() and np.isclose(w.sum(), 1), "Weights invalid")
    q = w / d.area.to_numpy()
    for key, num, factor in [
        ("wall_pct", "wall", 100),
        ("direct_pct", "direct", 100),
        ("multi_pct", "multi_wall", 100),
        ("ec_mm2", "ec", 1e6),
        ("cell_mm2", "cells", 1e6),
        ("profile_mm2", "profiles", 1e6),
        ("multi_mm2", "multi", 1e6),
        ("near50_pct", "near50", 100),
        ("contour_mm_mm2", "contour", 1e3),
    ]:
        measured = entry["estimates"][side][key]
        require(
            np.isclose(q @ d[num] * factor, measured, atol=1e-8, rtol=1e-8), f"Replay failed {col}/{key}"
        )
    # For shape summaries, attribute each complete component to its anchor. The primary
    # wall fraction above uses actual local pixels, including parts of crossing profiles.
    profile_weights = q[tile_profiles.tile.to_numpy()]
    require(
        np.isclose(profile_weights.sum() * 1e6, entry["estimates"][side]["profile_mm2"]),
        "Anchor count changed",
    )
    return {
        "mean_area": np.average(tile_profiles.area_um2, weights=profile_weights),
        "mean_cells": np.average(tile_profiles.n_cells, weights=profile_weights),
        "singleton_fraction": np.average(tile_profiles.n_cells == 1, weights=profile_weights),
        "multi_fraction": np.average(tile_profiles.n_cells >= 2, weights=profile_weights),
        "tangential_fraction": np.average(tile_profiles.orientation_q >= 0.60, weights=profile_weights),
        "area_eff": 1 / (w @ q) / 1e6,
    }


def check_gene_median(folder, meta):
    """Count detected gene features per cell directly in the Xenium CSC matrix."""
    with h5py.File(folder / "cell_feature_matrix.h5", "r") as f:
        m = f["matrix"]
        genes = m["features/feature_type"].asstr()[:] == "Gene Expression"
        bounds = m["indptr"][:].astype(np.int64)
        flags = genes[m["indices"][:]] & (m["data"][:] > 0)
        counts = np.add.reduceat(np.r_[flags, False], bounds[:-1], dtype=np.int64)
        counts[np.diff(bounds) == 0] = 0
    median = float(np.median(counts[counts > 0]))
    print(
        "Detected gene medians",
        meta["name"],
        np.median(counts),
        median,
        meta["metadata"]["median_genes_per_cell"],
        flush=True,
    )
    require(
        np.sum(counts == 0) == meta["empty_cells"]
        and median == meta["metadata"]["median_genes_per_cell"],
        "Nonempty gene median differs",
    )


def inspect(sample, part, entries, side):
    p = OUT / sample
    evidence = readj(p / "evidence.json")
    meta = readj(CACHE / sample / "intake.json")
    require(evidence["input_sha256"] == sha(CACHE / sample / "intake.json"), "Intake changed")
    check(ROOT, meta["software"])
    check(ROOT, evidence["code"])
    check(p, evidence["exports"])
    check(p / "base", evidence["measurement"]["files"])
    check(ROOT, evidence["measurement"]["code"])
    check(CACHE / sample, meta["files"])
    # New hashes on original CRSP data verify that no source changed across jobs.
    source, book = raw(sample)
    check(
        source,
        {
            **meta["sources"],
            "cells.zarr.zip": evidence["native"]["segmentation_sha256"],
            "transcripts.parquet": evidence["molecules"]["parquet_sha256"],
        },
    )
    require(sha(book) == meta["workbook_sha256"], "Workbook changed")
    check_gene_median(source, meta)
    views = readj(p / "viewer/views.json")
    check(ROOT, views["code"])
    require(
        views["fields"] == sha(OUT / "fields.tsv")
        and views["prediction"] == sha(p / "base/receipt.json"),
        "Viewer source mismatch",
    )
    codepath = p / "viewer/codes.zlib"
    codes = np.frombuffer(zlib.decompress(codepath.read_bytes()), dtype="<u2").reshape(-1, 200, 200)
    require(len(codes) == len(part), "Tile size")
    with np.load(p / "base/maps.npz") as z:
        ids, poly, unknown = z["ids"], z["raw"], z["unknown"]
    check_features(readj(p / "walls.geojson")["features"], ids, Grid(**meta["grid"]))
    with np.load(CACHE / sample / "support.npz") as z:
        support = z["main"]
    profiles = pd.read_csv(p / "profile_table.tsv", sep="\t")
    require(len(profiles) == ids.max() == len(set(profiles.profile_id)), "Profile identity")
    mapped = profiles.copy()
    grid = meta["grid"]
    keys = pd.Series(part.index.to_numpy(), index=pd.MultiIndex.from_frame(part[["row", "col"]]))
    loc = pd.MultiIndex.from_arrays(
        [
            ((profiles.anchor_y_um - grid["y0"]) // 200).astype(int),
            ((profiles.anchor_x_um - grid["x0"]) // 200).astype(int),
        ]
    )
    mapped["tile"] = keys.loc[loc].to_numpy()
    require(
        np.array_equal(np.bincount(mapped.tile, minlength=len(part)), part.profiles), "Profile anchors"
    )
    for i, t in enumerate(part.itertuples()):
        y, x = t.row * 200, t.col * 200
        sl = np.s_[y : y + 200, x : x + 200]
        im = np.rot90(codes[i], -1) if side else codes[i]
        slab = ids[sl]
        view = im[: len(slab), : slab.shape[1]]
        require((im > 0).sum() == t.area and np.array_equal(view > 0, support[sl]), "Tile support")
        require(np.array_equal((np.maximum(1, view) - 1) // 2, slab), "Native identity mismatch")
        require(np.array_equal((view > 2) & (view % 2 == 1), (slab > 0) & poly[sl]), "Added pixels")
        require(np.array_equal(view == 2, support[sl] & unknown[sl]), "Unknown display")
        require((view > 2).sum() == t.wall and (view == 2).sum() == t.unknown, "Coverage data")
    require(part.area.sum() == support.sum() and part.wall.sum() == (ids > 0).sum(), "Tiling")
    results = {k: weights(part, mapped, e, side, k) for k, e in entries.items() if e is not None}
    valid = part[part.eligible]
    stats = {
        "fields": len(part),
        "eligible": len(valid),
        "zero": int((valid.wall == 0).sum()),
        "wall_quartiles": valid.wall_pct.quantile([0.25, 0.50, 0.75]).to_numpy(),
        "count_quartiles": valid.profile_mm2.quantile([0.25, 0.50, 0.75]).to_numpy(),
        "shape": results,
    }
    return stats


def check_context(df):
    """Audit outcome-free matching support against the sample and distance ledgers."""
    info = readj(OUT / "context_audit.json")
    plan = readj(HERE / "context_plan.json")
    require(info["id"] == plan["id"] and info["genes"] == 4946, "Wrong context study")
    require(
        all(info["inputs"][n] == sha(CACHE / n / "intake.json") for n in SAMPLES),
        "Context intake changed",
    )
    fields = pd.read_csv(OUT / "context_fields.tsv", sep="\t")
    nearest = pd.read_csv(OUT / "context_nearest.tsv", sep="\t")
    links = pd.read_csv(OUT / "context_pairs.tsv", sep="\t")
    checks = pd.read_csv(OUT / "brightness.tsv", sep="\t")
    require(len(checks) == 6 and len(fields) == df.eligible.sum(), "DAPI field crop")
    for prefix, name in zip(("s", "r"), SAMPLES, strict=True):
        s = df[df["sample"] == name].reset_index(drop=True)
        d = fields[fields["sample"] == name]
        require(
            np.array_equal(d.field, np.flatnonzero(s.eligible))
            and np.allclose(d.dapi.rank(pct=True), d.brightness_rank),
            "DAPI rank",
        )
        for screen, lo, hi in [("eligible", 0, 1), ("upper", 0, 0.90), ("center", 0.10, 0.90)]:
            items = d[(d.brightness_rank > lo) & (d.brightness_rank <= hi)]
            row = checks[(checks.screen == screen) & (checks.design == "whole")].iloc[0]
            part = s.iloc[items.field.to_numpy()]
            require(
                len(part) == row[prefix + "_fields"]
                and np.isclose(part.wall.sum() * 100 / part.area.sum(), row[prefix + "_wall_pct"])
                and np.isclose(
                    part.profiles.sum() * 1e6 / part.area.sum(), row[prefix + "_profile_mm2"]
                ),
                "Brightness sensitivity mismatch",
            )
    for key, record in info["methods"].items():
        b = nearest[nearest.method == key]
        pairs = links[links.method == key]
        require(
            len(pairs) == record["pairs"] and pairs.s_field.is_unique and pairs.r_field.is_unique,
            "Pair count or field reuse",
        )
        limits = []
        for name, meta in zip(SAMPLES, record["sections"], strict=True):
            n = b[b["sample"] == name]
            ids = fields[
                (fields["sample"] == name)
                & (fields.other_counts >= (plan["molecules_per_field"] if key == "rarefied" else 1))
            ]
            require(
                np.array_equal(n.field, ids.field)
                and len(n) == meta["fields"]
                and len(n.dropna()) == meta["both_n"]
                and (n.within < n.across).sum() == meta["within_closer"],
                "RNA distance or roster",
            )
            limits.append(n.within.quantile(plan["quantile"]))
            for x in ["across", "within"]:
                require(
                    np.isclose(n[x].median(), meta["nearest_" + x + "_median"]), "Nearest field median"
                )
        require(
            np.isclose(min(limits), record["limit"])
            and np.isclose(b.across.min(), record["sections"][0]["nearest_across_min"])
            and ((not len(pairs)) == (b.across.min() > min(limits))),
            "Molecular support changed",
        )


def run():
    private(OUT)
    for file in ["robust", "circles", "context_audit"]:
        z = readj(OUT / (file + ".json"))
        check(ROOT, z["code"])
        check(OUT, z["files"])
        if "sources" in z:
            check(CACHE, z["sources"])
    entries = readj(OUT / "design.json") | readj(OUT / "balanced.json")
    for method, record in entries.items():
        if record is None:
            continue
        a, b = record["estimates"]
        for key, row in record["effects"].items():
            require(np.isclose(b[key] - a[key], row["delta"]), f"{method} difference")
            if a[key]:
                require(np.isclose(b[key] / a[key], row["ratio"]), f"{method} ratio")
        if "columns" in record:
            for col in record["columns"]:
                x, y = [r[col] for r in record["balance"]]
                require(np.isclose(x, y, atol=1e-7, rtol=1e-7), "Matched means disagree")
    df = pd.read_csv(OUT / "fields.tsv", sep="\t")
    check_context(df)
    human = check_transfer()
    parts = []
    files = [
        "comparison.tsv",
        "context_audit.json",
        "brightness.tsv",
        "context_fields.tsv",
        "context_pairs.tsv",
        "context_nearest.tsv",
        "robust.json",
        "circles.json",
        "circles.tsv",
        "design.json",
        "balanced.json",
        "fields.tsv",
        "sensitivity.tsv",
        "strata.tsv",
        "influence.tsv",
        "deletions.tsv",
        "pairs.tsv",
        "technical.tsv",
        "transfer.tsv",
    ]
    meta = []
    for j, name in enumerate(SAMPLES):
        info = readj(CACHE / name / "intake.json")
        meta.append(info)
        d = df[df["sample"] == name].reset_index(drop=True)
        parts.append(inspect(name, d, entries, j))
        print(name, parts[-1], flush=True)
        files += [name + "/evidence.json", name + "/viewer/views.json"]
        files += [
            name + "/viewer/" + k + ".zlib" for k in readj(OUT / name / "viewer/views.json")["files"]
        ]
    for k in ["panel", "workbook_sha256", "marker_ids"]:
        require(meta[0][k] == meta[1][k], "Specimen inputs differ")
    for key in [
        "slide_id",
        "panel_design_id",
        "experiment_uuid",
        "cassette_uuid",
        "pixel_size",
        "analysis_sw_version",
    ]:
        require(meta[0]["experiment"][key] == meta[1]["experiment"][key], "Different runs")
    require(meta[0]["experiment"]["roi_uuid"] != meta[1]["experiment"]["roi_uuid"], "Repeated region")
    summary = comparison(entries, parts)
    tsv(summary, OUT / "comparison.tsv")
    pd.testing.assert_frame_equal(
        summary, pd.read_csv(OUT / "comparison.tsv", sep="\t"), check_exact=False, rtol=1e-10, atol=1e-10
    )
    scripts = [
        str(path.relative_to(ROOT)) for path in HERE.glob("*.py") if not path.name.startswith("test")
    ]
    writej(
        OUT / "verification.json",
        {
            "status": "verified",
            "study": "mouse-blood-A-1",
            "human": human,
            "parts": parts,
            "files": hashes(OUT, files),
            "scripts": hashes(
                ROOT,
                SOURCE + scripts + ["yummer/plan.json", "yummer/run.sbatch", "yummer/context_plan.json"],
            ),
            "inputs": {n: sha(CACHE / n / "intake.json") for n in SAMPLES},
            "checks": "Two workbook records. Same slide and assay. Full raw hashes. Measured gene counts and native mask labels. Every retained wall pixel, anchor and serialized polygon. Shape summaries, RNA comparison support, brightness restrictions and all 13 weighted comparisons.",
        },
    )
    print("Verified", len(df), "fields", len(entries), "designs", human)


if __name__ == "__main__":
    run()
