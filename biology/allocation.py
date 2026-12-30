"""Technical stress test on frozen A contours and unlabeled centroids only.

This command is deliberately separate from the analysis of qualified outcomes.
It never reads immune identities, treatment data, disease strata or reader packets.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from arborst.common import hash_files, readj, require, verify
from refinement import records
from visual_review.extract import Frozen

from . import geometry as geo

OUT = Path("results/biology/technical")
CACHE = Path("runs/cache/biology/allocation")
SEED = 321936
VARIANTS = ("erosion1", "dilation1", "registration_shift")
SAMPLE = 128
TOLERANCE = 1e-8
FOLDS = "manifests/folds.tsv"
PREDICTIONS = "results/metrics/frozen_predictions.tsv"


def setup():
    frozen = Frozen()
    release = readj(frozen.source("results/stage1_release.json"))
    decision = release["artifacts"]["decision"]
    record = readj(frozen.source(decision["path"], decision["sha256"]))
    require(
        not record["stage_ii_allowed"] and not record["deployment_allowed"] and not release["qualified"],
        "This technical exercise is defined only for the historical unqualified release",
    )
    freeze = readj(frozen.source("results/metrics/freeze.json", record["freeze_sha256"]))
    cols = ["section", "donor", "fold", "role", "design"]
    folds = pd.read_csv(frozen.source(FOLDS), sep="\t", usecols=cols)
    columns = [*cols, "method", "variant", "path", "masks_sha256", "profiles_sha256"]
    maps = pd.read_csv(
        frozen.source(PREDICTIONS, freeze["manifest"][PREDICTIONS]), sep="\t", usecols=columns
    )
    test = folds[folds.design.eq("LODO") & folds.role.eq("test")]
    chosen = maps[
        maps.design.eq("LODO") & maps.role.eq("test") & maps.method.eq("A") & maps.variant.eq("base")
    ]
    require(
        len(chosen) == len(test) == 20
        and test.section.is_unique
        and chosen.section.is_unique
        and test.donor.nunique() == test.fold.nunique() == 8
        and set(map(tuple, chosen[cols].values)) == set(map(tuple, test[cols].values))
        and set(freeze["sections"]) == set(test.section)
        and freeze["epoch"] == "before_outer_scoring",
        "Expected every held-out A map",
    )
    for row in test.itertuples():
        same = folds[folds.fold.eq(row.fold) & folds.donor.eq(row.donor)]
        require(same.role.eq("test").all(), "Fold contains held-out donor in training or validation")
    pins = hash_files(
        [
            Path(x)
            for x in (
                "biology/geometry.py",
                "biology/allocation.py",
                "refinement/records.py",
                "visual_review/extract.py",
            )
        ]
    )
    return frozen, chosen.sort_values("section").to_dict("records"), {**pins, **frozen.inputs}


def load(frozen, row):
    """Load only coordinates and keys from the cells. Replace keys before allocation."""
    section = row["section"]
    src = f"data/derived/inputs/{section}"
    path = row["path"]
    require(path == f"results/predictions/{row['fold']}/A/{section}", "Wrong A map")
    meta = readj(frozen.source(path + "/profiles.json"))
    grid = readj(frozen.source(src + "/grid.json"))["grid"]
    require(
        meta["grid"] == grid
        and grid["pitch"] == 1.0
        and meta["method"] == "A"
        and meta["section"] == section
        and meta["sha256"]["profiles.parquet"] == row["profiles_sha256"]
        and meta["sha256"]["masks.npz"] == row["masks_sha256"],
        "Profile and section coordinate mismatch",
    )
    with np.load(frozen.source(src + "/support.npz"), allow_pickle=False) as z:
        support = z["dermis"] & z["tissue"] & ~z["forbidden"] & ~z["epithelial"]
    with np.load(
        frozen.source(f"data/derived/registration/{section}/support.npz"), allow_pickle=False
    ) as z:
        support &= z["valid"]
    with np.load(frozen.source(path + "/masks.npz", row["masks_sha256"]), allow_pickle=False) as z:
        support &= z["support"]
    require(list(support.shape) == grid["shape"] and support.dtype == bool, "Bad support")
    frame = pd.read_parquet(
        frozen.source(path + "/profiles.parquet", row["profiles_sha256"]),
        columns=[
            "section",
            "method",
            "lineage",
            "profile_id",
            "wall_wkb",
            "outer_wkb",
            "length_um",
            "truncated",
        ],
    )
    require(
        len(frame) == meta["profiles"]
        and frame.section.eq(section).all()
        and frame.method.eq("A").all(),
        "Wrong profile table",
    )
    frame = frame[frame.lineage.eq("blood")].sort_values("profile_id").reset_index(drop=True)
    require(not frame.empty and frame.profile_id.is_unique, "Empty or duplicated profile IDs")
    silhouettes = [geo.filled(p) for p in shapely.from_wkb(frame.wall_wkb.to_numpy())]
    outer = shapely.from_wkb(frame.outer_wkb.to_numpy())
    require(
        shapely.equals(shapely.boundary(silhouettes), outer).all()
        and np.allclose(shapely.length(outer), frame.length_um, atol=1e-9, rtol=1e-12),
        "Changed exterior geometry",
    )
    profiles = pd.DataFrame(
        {
            "profile_id": [f"p{i:06d}" for i in range(len(frame))],
            "geometry": silhouettes,
            "truncated": frame.truncated,
        }
    )
    cells = pd.read_parquet(frozen.source(src + "/cells.parquet"), columns=["cell_id", "x_um", "y_um"])
    require(cells.cell_id.notna().all() and cells.cell_id.is_unique, "Ambiguous centroid keys")
    cells["cell_id"] = np.arange(len(cells), dtype=np.int64)
    return profiles, cells, support, (grid["x0"], grid["y0"])


def perturb(profiles, variant):
    """Simultaneous deterministic contour perturbations in physical units."""
    require(variant in VARIANTS, "Unknown contour perturbation")
    p = profiles.copy()
    g = np.array([geo.filled(row) for row in p.geometry], dtype=object)
    if variant == "registration_shift":
        moved = shapely.transform(g, lambda xy: xy + [2.0, 0.0])
    else:
        moved = shapely.buffer(g, 1.0 if variant == "dilation1" else -1.0, quad_segs=8)
    vanished = shapely.is_empty(moved)
    # If a narrow polygon vanishes under shrinkage, censor its original region
    # of influence instead of assigning its territory to a nearby profile.
    moved[vanished] = g[vanished]
    p["truncated"] = p["truncated"].to_numpy(bool) | vanished if "truncated" in p else vanished
    p["geometry"] = moved
    p["vanished"] = vanished
    return p


def independent(part, xy):
    """Verify nearest distances by exhaustive vector projection, without a spatial search."""
    query = part.query(xy)
    eligible = query.owner >= 0
    count = matched = tied = 0
    maximum = 0.0
    for component in np.unique(query.component[eligible]):
        rows = np.flatnonzero(eligible & (query.component == component))
        starts, ends, ids = [], [], []
        for i in part.trees[component][0]:
            for polygon in shapely.get_parts(part.polys[i]):
                coords = np.asarray(polygon.exterior.coords)
                starts.append(coords[:-1])
                ends.append(coords[1:])
                ids.extend([i] * (len(coords) - 1))
        start = np.concatenate(starts)
        delta = np.concatenate(ends) - start
        denom = np.einsum("ij,ij->i", delta, delta)
        owners = np.asarray(ids)
        for i in rows:
            diff = xy[i] - start
            dot = np.einsum("ij,ij->i", diff, delta)
            scale = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0).clip(0, 1)
            residual = diff - scale[:, None] * delta
            distances = np.hypot(residual[:, 0], residual[:, 1])
            minimum = distances.min()
            possible = np.unique(owners[distances <= minimum + TOLERANCE])
            count += 1
            tied += int(len(possible) > 1)
            matched += int(query.owner[i] in possible)
            maximum = max(maximum, abs(float(minimum) - query.distance[i]))
    require(
        count == int(eligible.sum()) == matched and maximum <= TOLERANCE,
        "Exhaustive point-to-segment check failed",
    )
    return {"checked": count, "agreed": matched, "near_ties": tied, "max_error_um": float(maximum)}


def accuracy(result, index):
    part = result.partition
    rng = np.random.default_rng(SEED + index)
    # Draw from the full viable domain before excluding interiors and censoring.
    valid = np.flatnonzero(part.labels)
    selected = rng.choice(valid, min(len(valid), SAMPLE), replace=False)
    y, x = np.divmod(selected, part.labels.shape[1])
    pixels = independent(part, part.coords(y, x))
    sample = rng.choice(len(result.cells), min(len(result.cells), SAMPLE), replace=False)
    cells = result.cells.iloc[sample]
    xy = cells[["x_um", "y_um"]].to_numpy(float)
    q = part.query(xy)
    require(
        (q.owner >= 0).all()
        and np.array_equal(part.table.profile_id.to_numpy()[q.owner], cells.profile_id)
        and np.allclose(q.distance, cells.distance_um, atol=TOLERANCE, rtol=0),
        "Cell projection replay failed",
    )
    return {"cells": independent(part, xy), "pixels": pixels}


def compare(a, b):
    """Compute paired changes among retained cells, keeping attrition separate."""
    keys = ["cell_id", "profile_id", "within_40", "shell"]
    common = a[keys].merge(b[keys], on="cell_id", how="inner", validate="1:1", suffixes=("_a", "_b"))
    changed = common.profile_id_a != common.profile_id_b
    near = common.within_40_a | common.within_40_b
    moved = common.within_40_a != common.within_40_b
    return {
        "common_cells": len(common),
        "lost_cells": len(a) - len(common),
        "added_cells": len(b) - len(common),
        "changed_owner": int(changed.sum()),
        "changed_shell": int((common.shell_a != common.shell_b).sum()),
        "near_either": int(near.sum()),
        "near_changed_owner": int((near & changed).sum()),
        "changed_band": int(moved.sum()),
        "entered_band": int((moved & common.within_40_b).sum()),
        "left_band": int((moved & common.within_40_a).sum()),
    }


def measure(index=None):
    start = time.monotonic()
    frozen, roster, pins = setup()
    i = records.job_index(index, len(roster))
    profiles, cells, mask, origin = load(frozen, roster[i])
    print("Technical section", i, "verified", flush=True)
    args = {"section": "unlabeled", "origin_um": origin}
    base = geo.allocate(profiles, cells, mask, return_partition=True, **args)
    require(base.audit["assigned_profiles"] > 0 and len(base.cells) > 0, "No retained technical sample")
    checks = accuracy(base, i)
    print("Reference checks", checks, "elapsed seconds", time.monotonic() - start, flush=True)
    shell_rows = {}
    for label in geo.SHELLS:
        block = base.shells[base.shells.shell.eq(label)]
        shell_rows[label] = {
            "area_um2": float(block.area_um2.sum()),
            "n_cells": int(block.n_cells.sum()),
        }
    base.partition = None
    variants = {}
    for variant in VARIANTS:
        shifted = perturb(profiles, variant)
        alt = geo.allocate(shifted, cells, mask, **args)
        variants[variant] = {
            **compare(base.cells, alt.cells),
            "vanished": int(shifted.vanished.sum()),
            **alt.audit,
        }
        print(variant, "elapsed seconds", time.monotonic() - start, flush=True)
    verify(pins)
    records.seal(
        CACHE / f"{i:02d}.json",
        {
            "status": "verified",
            "index": i,
            "sources": pins,
            "inputs": frozen.inputs,
            "totals": base.audit,
            "shells": shell_rows,
            "accuracy": checks,
            "sensitivity": variants,
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "shapely": shapely.__version__,
                "geos": shapely.geos_version_string,
            },
            **records.usage(start),
        },
    )
    print("Completed technical check", i)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    measure(parser.parse_args().index)
