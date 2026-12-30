"""Replay the technical allocation, retaining private ordinal links for exploratory geometry.

No label or gene is needed here. The outer shapes, section roster, support and
exclusions are exactly those used in biology.allocation. Other map geometries
and small perturbations are evaluated with the same membership algorithm.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from arborst.common import hash_files, readj, require, sha, verify
from biology import allocation
from biology import geometry as geo
from refinement import records

ROOT = Path("runs/cache/discovery/space")
LOCK = Path("runs/discovery/plan.json")
VARIANTS = (*allocation.VARIANTS, "B", "C")
XY = ["x_um", "y_um"]


def input_rows(source):
    """Authenticate the old input and prediction manifests before using labels."""
    verify(readj(LOCK)["inputs"])
    roster = [
        r for r in source.rows("manifests/folds.tsv") if r["role"] == "test" and r["design"] == "LODO"
    ]
    require(len(roster) == 20 and len({r["section"] for r in roster}) == 20, "Wrong section roster")
    return sorted(roster, key=lambda r: r["section"])


def source_pairs(cells, original, names):
    """Identify endothelial source rows via Stage I raster overlap, no centroid re-labelling."""
    key = pd.Index(cells.cell_id)
    require(key.is_unique and len(original) == len(names), "Wrong raw input key")
    rows = [
        (name, src) for name, ids in zip(names, original.source_cell_ids, strict=True) for src in ids
    ]
    data = pd.DataFrame(rows, columns=["profile_id", "barcode"])
    indices = key.get_indexer(data.pop("barcode"))
    require(
        (indices >= 0).all() and cells.call.iloc[indices].eq("blood").all(),
        "Source is not a Stage I blood call",
    )
    data["cell_id"] = indices
    require(not data.duplicated().any(), "Duplicate source within a profile")
    return data


def nearby(p, delta=6.0):
    """Bind short-gap groups only for counting sensitivity, without editing a contour."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    polys = p.polys[p.keep]
    comp = p.table.loc[p.keep, "support_component"].to_numpy()
    i, j = shapely.STRtree(polys).query(polys, predicate="dwithin", distance=delta)
    same = comp[i] == comp[j]
    adj = coo_matrix((np.ones(int(same.sum())), (i[same], j[same])), shape=(len(polys), len(polys)))
    return connected_components(adj, directed=False)[1]


def epithelial_distances(mask, coords, origin):
    """Micrometres to nearest epithelial mask centre, sampled at containing pixel."""
    if not mask.any():
        return np.full(len(coords), np.inf)
    field = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    x, y = np.floor(coords - origin).astype(int).T
    require(
        (x >= 0).all() and (y >= 0).all() and (x < mask.shape[1]).all() and (y < mask.shape[0]).all(),
        "Coordinate outside grid",
    )
    return field[y, x].astype(float)


def archive(source, row, inputs, section):
    path = row["path"] + "/profiles.parquet"
    original = pd.read_parquet(
        source.source(path, row["profiles_sha256"]),
        columns=[
            "lineage",
            "profile_id",
            "source_cell_ids",
            "profile_class",
            "filled_area_um2",
            "n_cells",
        ],
    )
    original = original[original.lineage.eq("blood")].sort_values("profile_id").reset_index(drop=True)
    inputs_path = f"data/derived/inputs/{section}"
    raw = pd.read_parquet(
        source.source(inputs_path + "/cells.parquet"), columns=["cell_id", "call", *XY]
    )
    require(np.array_equal(inputs[XY], raw[XY]), "Centroid order changed")
    return raw, original


def alternate(source, row, which, profiles, mask):
    if which in allocation.VARIANTS:
        return allocation.perturb(profiles, which), mask
    (other,) = [
        r
        for r in source.rows(allocation.PREDICTIONS)
        if r["fold"] == row["fold"]
        and r["section"] == row["section"]
        and r["donor"] == row["donor"]
        and r["role"] == "test"
        and r["variant"] == "base"
        and r["method"] == which
    ]
    path = other["path"]
    meta = readj(source.source(path + "/profiles.json"))
    require(
        meta["grid"] == readj(source.source(row["path"] + "/profiles.json"))["grid"]
        and meta["method"] == which
        and meta["section"] == row["section"],
        "Wrong map",
    )
    f = pd.read_parquet(
        source.source(path + "/profiles.parquet", other["profiles_sha256"]),
        columns=["profile_id", "lineage", "wall_wkb", "truncated"],
    )
    f = f[f.lineage.eq("blood")].sort_values("profile_id").reset_index(drop=True)
    f["geometry"] = [geo.filled(p) for p in shapely.from_wkb(f.pop("wall_wkb").to_numpy())]
    f["profile_id"] = [f"{which}{i:06d}" for i in range(len(f))]
    with np.load(source.source(path + "/masks.npz", other["masks_sha256"])) as z:
        mask = mask & z["support"]
    return f, mask


def build(i, variants=False):
    start = time.monotonic()
    source, roster, pins = allocation.setup()
    row = roster[i]
    section = row["section"]
    require(input_rows(source)[i]["section"] == section, "Wrong order")
    dst = ROOT / section
    code = hash_files([Path(__file__), LOCK])
    profiles, inputs, mask, origin = allocation.load(source, row)
    raw, original = archive(source, row, inputs, section)
    with np.load(source.source(f"data/derived/inputs/{section}/support.npz")) as z:
        epi = z["epithelial"]
    print("Verified A roster, support and inputs", i, flush=True)
    source_rows = source_pairs(raw, original, profiles.profile_id)
    meta = inputs.copy()
    meta["input_blood"] = raw.call.eq("blood").to_numpy()
    meta["epi_um"] = epithelial_distances(epi, inputs[XY].to_numpy(), origin)
    tree = cKDTree(inputs.loc[meta.input_blood, XY].to_numpy())
    meta["seed_um"] = tree.query(inputs[XY].to_numpy(), k=1)[0]
    receipts = {}
    outputs = {}

    def save(name, table):
        path = dst / f"{name}.parquet"
        records.parquet(table, path)
        outputs[str(path)] = sha(path)

    if not variants:
        result = geo.allocate(
            profiles, meta, mask, section=section, origin_um=origin, return_partition=True
        )
        require(result.audit["zero_primary_area_profiles"] == 0, "Unexpected empty profile territory")
        prior = allocation.CACHE / f"{i:02d}.json"
        if prior.exists():
            require(result.audit == records.receipt(prior)["totals"], "Changed A geometry")
        pp = result.profiles
        pp["join6"] = nearby(result.partition, 6)
        pp["join12"] = nearby(result.partition, 12)
        pp["profile_class"] = original.profile_class.to_numpy()[result.partition.keep]
        pp["footprint_um2"] = original.filled_area_um2.to_numpy()[result.partition.keep]
        for key, frame in (
            ("profiles", pp),
            ("cells", result.cells),
            ("shells", result.shells),
            ("sources", source_rows),
        ):
            save(key, frame)
        receipts["A"] = result.audit
    else:
        for key in VARIANTS:
            shapes, support = alternate(source, row, key, profiles, mask)
            part = geo.Partition(shapes, support, section=section, origin_um=origin)
            q = part.query(meta[XY].to_numpy())
            take = q.owner >= 0
            df = meta[take].copy()
            df["distance_um"] = q.distance[take]
            df["profile_id"] = part.table.profile_id.to_numpy()[q.owner[take]]
            df["support_component"] = q.component[take]
            if key in allocation.VARIANTS:
                prior = allocation.CACHE / f"{i:02d}.json"
                if prior.exists():
                    old = records.receipt(prior)["sensitivity"][key]
                    require(
                        old["assigned_cells"] == len(df)
                        and old["primary_cells"] == int(df.distance_um.le(40).sum()),
                        "Changed sensitivity",
                    )
            save(key, df)
            receipts[key] = {"assigned": len(df), "profiles": int(part.keep.sum())}
            del part
    verify({**pins, **code})
    records.seal(
        dst / ("variants.json" if variants else "base.json"),
        {
            "index": i,
            "inputs": {**source.inputs, **pins},
            "outputs": outputs,
            "code": code,
            "checks": receipts,
            **records.usage(start),
        },
    )
    print(i, receipts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--variants", action="store_true")
    options = parser.parse_args()
    cv2.setNumThreads(1)
    build(records.job_index(options.index, 20), options.variants)
