"""Blinded centroid-only check of the unpaired candidate regions. No tissue assignments."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree
from shapely import multipoints
from shapely.ops import nearest_points

from arborst.common import RAW, digest, hash_files, label, readj, require, verify
from arborst.crosswalk import OBS
from refinement import records
from visual_review.extract import Frozen

from . import cohort, extension

SUMMARY = extension.OUT / "separation.json"
GUARDS = (20, 40, 80, 150)
BLOCK = 150
TOL = 1e-9
RAW_COLS = ["cell_id", "x_centroid", "y_centroid"]
ATLAS_COLS = ["cell_id", "x_um", "y_um", "sample"]


def match(raw, atlas):
    """Reproduce the global barcode + two rounded coordinates rule on projected columns."""
    keys = ["cell_id", "qx", "qy"]
    raw = raw.reset_index(drop=True).copy()
    raw["row"] = np.arange(len(raw))
    atlas = atlas.copy()
    for frame, suffix in [(raw, "_centroid"), (atlas, "_um")]:
        require(frame.cell_id.notna().all(), "Missing barcode")
        frame["cell_id"] = frame.cell_id.astype(str)
        for axis in "xy":
            a = frame[axis + suffix]
            require(np.isfinite(a).all(), "Invalid coordinate")
            frame["q" + axis] = np.rint(a * 1000).astype(np.int64)
        require(not frame.duplicated(keys).any(), "Ambiguous global key")
    merged = raw.merge(atlas, on=keys, how="inner", validate="1:1")
    err = np.hypot(merged.x_centroid - merged.x_um, merged.y_centroid - merged.y_um)
    return merged.loc[err <= 0.001, ["row", "region", "sample"]].assign(error_um=err)


def counts(mask):
    return int(np.count_nonzero(mask))


def distribution(dist):
    if not len(dist):
        return None
    return dict(
        zip(
            ("min", "p01", "p05", "median", "p95", "max"),
            map(float, np.percentile(dist, [0, 1, 5, 50, 95, 100])),
            strict=True,
        )
    )


def blocked(xy, group):
    """Predict supported anchors from other tiles, withholding each checkerboard color."""
    ix = np.floor(xy / BLOCK).astype(np.int64) % 2
    fold = 2 * ix[:, 0] + ix[:, 1]
    # 0 = fold lacks one label, 1 = tie, 2 = disagreement, 3 = agreement.
    status = np.zeros(len(xy), np.int8)
    for color in np.unique(fold):
        test = fold == color
        train = [xy[(~test) & (group == k)] for k in (1, 2)]
        if not all(map(len, train)):
            continue
        d1, d2 = [cKDTree(z).query(xy[test])[0] for z in train]
        status[test] = np.where(abs(d1 - d2) <= TOL, 1, 2 + (np.where(d1 < d2, 1, 2) == group[test]))
    return {
        name: {
            key: counts(status[take] == n)
            for n, key in enumerate(("unscored", "ties", "wrong", "correct"))
        }
        for name, take in (("A", group == 1), ("B", group == 2), ("total", group > 0))
    }


def linear(xy, group):
    """Exact maximum-margin separating line between disjoint closed convex hulls."""
    a, b = [multipoints(xy[group == k]).convex_hull for k in (1, 2)]
    distance = float(a.distance(b))
    if distance <= TOL:
        return {"hull_gap_um": distance, "disjoint": False, "guards": None}
    p, q = [np.asarray(x.coords[0]) for x in nearest_points(a, b)]
    s = (xy - (p + q) / 2) @ ((q - p) / np.linalg.norm(q - p))
    require(
        max(s[group == 1]) <= -distance / 2 + 1e-6 and min(s[group == 2]) >= distance / 2 - 1e-6,
        "Hull support line failed",
    )
    return {
        "hull_gap_um": distance,
        "disjoint": True,
        "guards": {
            str(g): {
                "inside": counts(abs(s) <= g + TOL),
                "anchor_inside": counts((abs(s) <= g + TOL) & (group > 0)),
            }
            for g in GUARDS
        },
    }


def components(xy, group):
    """Centroid connectivity under a length cut via a Delaunay graph containing a Euclidean MST."""
    points, index = np.unique(xy, axis=0, return_inverse=True)
    index = index.ravel()
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        edge = np.arange(len(points) - 1)
        a, b = edge, edge + 1
    else:
        tri = Delaunay(points)
        require(not len(tri.coplanar), "Triangulation omitted a centroid")
        a, b = tri.simplices.ravel(), np.roll(tri.simplices, 1, axis=1).ravel()
    length = np.linalg.norm(points[a] - points[b], axis=1)
    result = {}
    for g in GUARDS:
        keep = length <= g + TOL
        adj = coo_matrix((np.ones(counts(keep), np.uint8), (a[keep], b[keep])), shape=(len(points),) * 2)
        n, ids = connected_components(adj, directed=False)
        cluster = ids[index]
        bits = np.zeros(n, np.int8)
        np.bitwise_or.at(bits, cluster, np.maximum(group, 0))
        result[str(g)] = {
            "components": int(n),
            "mixed_components": counts(bits == 3),
            "raw_in_mixed": counts(bits[cluster] == 3),
            "raw_without_anchor_component": counts(bits[cluster] == 0),
        }
    return result


def inspect(xy, group):
    """One label per raw row. -1 incidental, 0 no match, 1 or 2 accepted anchor."""
    require(
        xy.shape == (len(group), 2)
        and np.isfinite(xy).all()
        and (group == 1).any()
        and np.isin(group, [-1, 0, 1, 2]).all(),
        "Invalid blinded input",
    )
    known = group > 0
    shared = bool((group == 2).any())
    d1 = cKDTree(xy[group == 1]).query(xy)[0]
    d2 = cKDTree(xy[group == 2]).query(xy)[0] if shared else np.full(len(group), np.inf)
    near = np.minimum(d1, d2)
    require(np.all(near[known] == 0), "Missing anchor")
    margin = abs(d1 - d2) / 2
    result = {
        "raw": len(group),
        "anchors": counts(known),
        "incidental": counts(group < 0),
        "unmatched": counts(group == 0),
        "unanchored": counts(~known),
        "anchor_fraction": float(known.mean()),
        "unanchored_nearest_um": distribution(near[~known]),
        "connectivity": components(xy, group),
        "guards": {},
    }
    if shared:
        opposite = np.where(group == 1, d2, d1)
        result["two_groups"] = {
            "nearest_other_um": distribution(opposite[known]),
            "margin_lower_bound_um": distribution(margin),
            "ties": counts(abs(d1 - d2) <= TOL),
            "blocked": blocked(xy[known], group[known]),
            "linear": linear(xy, group),
        }
    for g in GUARDS:
        far = near > g + TOL
        close = margin <= g + TOL
        held = far | close | (group < 0)
        result["guards"][str(g)] = {
            "far": counts(far),
            "uncertified": counts(close) if shared else None,
            "uncertified_anchors": counts(close & known) if shared else None,
            "uncertified_unanchored": counts(close & ~known) if shared else None,
            "opposite_within": counts(known & (margin * 2 <= g + TOL)) if shared else None,
            "held_union": counts(held),
            "remaining": counts(~held),
        }
    return result


def roster(source, evidence):
    clear = {r["donor"] for r in evidence["donors"] if r["policy"] != "hold"}
    files = extension.inventory(source)
    all_rows, _ = extension.scan(source, files)
    by_bundle = defaultdict(list)
    for row in all_rows:
        if row["state"] == "concordant" and row["donor"] in clear:
            by_bundle[row["bundle"]].append(row["atlas_sample"])
    target = evidence["acquisition_scenarios"]["all_single_and_shared"]
    require(
        Counter(map(len, by_bundle.values())) == {1: 12, 2: 3}
        and len(by_bundle) == target["distinct_regions"]
        and sum(map(len, by_bundle.values())) == target["visit_rows"],
        "Candidate set changed",
    )
    for row in all_rows:
        if row["bundle"] in by_bundle:
            require(int(row["n_reported"]) == len(by_bundle[row["bundle"]]), "Missing tissue group")
    ordered = sorted(by_bundle, key=lambda k: digest(["spatial-v1", k]))
    for bundle in ordered:
        size, cached = files[bundle]["cells.parquet"]
        require(cached == size, "Missing cached centroids")
    return {k: sorted(by_bundle[k], key=lambda s: digest(["blind-v1", s])) for k in ordered}


def summarize(region_rows):
    def total(rows, keys):
        return {name: sum(row[name] for row in rows) for name in keys}

    raw = total(region_rows, ("raw", "anchors", "unanchored", "incidental", "unmatched", "atlas"))
    shared = all("two_groups" in r for r in region_rows)
    raw["regions"] = len(region_rows)
    raw["anchor_fraction"] = raw["anchors"] / raw["raw"]
    raw["atlas_fraction"] = raw["anchors"] / raw["atlas"]
    raw["groups"] = sum(len(r["groups"]) for r in region_rows)
    keys = ["far", "held_union", "remaining"]
    if shared:
        keys += ["uncertified", "uncertified_anchors", "uncertified_unanchored", "opposite_within"]
        raw["linear_separable"] = sum(r["two_groups"]["linear"]["disjoint"] for r in region_rows)
        raw["blocked"] = total(
            [r["two_groups"]["blocked"]["total"] for r in region_rows],
            ("unscored", "ties", "wrong", "correct"),
        )
    raw["guards"] = {str(g): total([r["guards"][str(g)] for r in region_rows], keys) for g in GUARDS}
    raw["connectivity"] = {
        str(g): total(
            [r["connectivity"][str(g)] for r in region_rows],
            ("components", "mixed_components", "raw_in_mixed", "raw_without_anchor_component"),
        )
        for g in GUARDS
    }
    return raw


def collect():
    evidence = records.receipt(extension.SUMMARY)
    require(
        evidence["status"] == "verified"
        and evidence["scope"] == "hypothetical_inventory_only"
        and not evidence["stage_ii_allowed"]
        and not evidence["deployment_allowed"]
        and evidence["biological_estimates"] is None,
        "Wrong extension inventory",
    )
    verify(evidence["sources"])
    verify(evidence["metadata_sources"])
    src = hash_files(
        [
            Path("biology/separation.py"),
            extension.SUMMARY,
            Path("src/arborst/common.py"),
            Path("src/arborst/crosswalk.py"),
            Path("runs/01.json"),
        ]
    )
    src.update(evidence["sources"])
    source = Frozen()
    prior = readj("runs/01.json")["summary"]
    require(prior["raw_ambiguous"] == prior["atlas_ambiguous"] == 0, "Global key conflict")
    groups = roster(source, evidence)
    global_rows = extension.select(
        source, "global_crosswalk", "sample bundle n_exact group_supported quarantine"
    )
    expected = {
        (r["bundle"], r["sample"]): int(r["n_exact"]) for r in global_rows if r["bundle"] in groups
    }
    supported = {
        (r["bundle"], r["sample"])
        for r in global_rows
        if r["bundle"] in groups
        and cohort.flag(r["group_supported"])
        and not cohort.flag(r["quarantine"])
    }
    require(supported == {(b, s) for b in groups for s in groups[b]}, "Unexpected global support")
    local_rows = extension.select(
        source, "atlas_crosswalk", "bundle sample raw_n raw_duplicate atlas_n n_exact accepted"
    )
    local = {
        (r["bundle"], r["sample"]): r
        for r in local_rows
        if r["bundle"] in groups and cohort.flag(r["accepted"])
    }
    require(set(local) == supported, "Regional and global support disagree")
    files = [label(RAW / "S-BIAD3788" / b / "cells.parquet") for b in groups]
    raw = pd.concat(
        [
            pd.read_parquet(source.source(f), columns=RAW_COLS).assign(region=j)
            for j, f in enumerate(files)
        ],
        ignore_index=True,
    )
    require(not raw.duplicated(["region", "cell_id"]).any(), "Repeated regional barcode")
    atlas = pd.read_parquet(source.source(label(OBS)), columns=ATLAS_COLS)
    require(len(atlas) == prior["atlas_n"] and atlas["sample"].notna().all(), "Wrong atlas")
    atlas_n = atlas["sample"].value_counts()
    merged = match(raw, atlas)
    del atlas
    bundles = list(groups)
    overlaps = merged.groupby(["region", "sample"], observed=True).size()
    require(
        {(bundles[i], s): int(n) for (i, s), n in overlaps.items()} == expected,
        "Coordinate-only reconstruction disagrees with the frozen global crosswalk",
    )
    tags = np.zeros(len(raw), dtype=np.int8)
    for (j, s), cells in merged.groupby(["region", "sample"], observed=True):
        names = groups[bundles[j]]
        tags[cells.row.to_numpy()] = names.index(s) + 1 if s in names else -1
    counter = Counter()
    rows = []
    for j, b in enumerate(bundles):
        names = groups[b]
        prefix = "M" if len(names) == 2 else "S"
        counter[prefix] += 1
        use = raw.region.to_numpy() == j
        group = tags[use]
        xy = raw.loc[use, ["x_centroid", "y_centroid"]].to_numpy(dtype=float)
        result = inspect(xy, group)
        result["id"] = f"{prefix}{counter[prefix]:02d}"
        result["groups"] = {}
        for k, s in enumerate(names, 1):
            record = local[b, s]
            n = counts(group == k)
            require(
                int(record["raw_duplicate"]) == 0
                and int(record["raw_n"]) == len(group)
                and n == int(record["n_exact"]) == expected[b, s]
                and int(atlas_n[s]) == int(record["atlas_n"]),
                "Accepted linkage mismatch",
            )
            result["groups"]["AB"[k - 1]] = {"atlas": int(atlas_n[s]), "anchors": n}
        result["atlas"] = sum(r["atlas"] for r in result["groups"].values())
        rows.append(result)
    private = {k: v for k, v in source.inputs.items() if k.startswith("data/")}
    require(set(private) == set(files) | {label(OBS)}, "Unexpected spatial file")
    verify(src)
    verify(source.inputs)
    return {
        "status": "verified",
        "scope": "exploratory_coordinate_only",
        "new_data_acquired": False,
        "deployment_allowed": False,
        "stage_ii_allowed": False,
        "qualified_tissues": 0,
        "biological_estimates": None,
        "sources": src,
        "metadata_sources": {k: v for k, v in source.inputs.items() if k not in private},
        "private_files": len(private),
        "private_sha256": digest(private),
        "columns": {"centroids": RAW_COLS, "atlas": ATLAS_COLS},
        "guard_um": list(GUARDS),
        "tile_um": BLOCK,
        "max_global_match_error_um": float(merged.error_um.max()),
        "all": summarize(rows),
        "single": summarize([r for r in rows if "two_groups" not in r]),
        "shared": summarize([r for r in rows if "two_groups" in r]),
        "regions": sorted(rows, key=lambda r: r["id"]),
        "interpretation": [
            "All distances use released centroid coordinates in micrometres. Atlas group identity is a spatial anchor, with no independent tissue truth.",
            "At radius g, far means nearest accepted anchor farther than g. Uncertified means half the absolute difference between group distances is at most g. Single regions have no competing group to test.",
            "Held union combines far, uncertified and incidental links. Remaining is descriptive geometric coverage only. Every unanchored cell still lacks verified identity.",
            "Connectivity joins raw centroids at most g apart. A mixed component contains both supported groups, even through unmatched intermediates.",
            "No clinical or tissue qualification follows. Blinded spatial holdout tests anchor consistency only. Existing coverage ceilings and exclusions remain unchanged.",
        ],
    }


def main():
    report = collect()
    records.seal(SUMMARY, report)
    require(records.receipt(SUMMARY) == report, "Sealed report differs")
    print("Spatial audit only", report["shared"])


if __name__ == "__main__":
    main()
