"""Verify all 1 µm method A area quadrature and cross-component uniqueness.

Run on the signed study inputs. Each worker owns complete acquisition regions.
The independent branch indexes individual exterior segments rather than filled
polygons and classifies interiors with point-in-polygon tests. Both branches
use GEOS. A third, sparse check uses only vector projection for distances.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely

from arborst.common import digest, hash_files, readj, require, sha, verify
from arborst.metadata import BLOOD, ENDOTHELIAL, LYMPH
from biology import allocation, geometry
from refinement import records

OUT = Path("results/discovery/area_check.json")
ARCHIVE = Path("results/biology/technical/allocation.json")
SHELLS = ("0-20", "20-40", "40-80", "80-150", "150+")
VOID, INTERIOR, EMPTY, CENSORED = -1, -2, -3, -4
SHIFT = 80
EPS = 1e-8


def origin_xy(origin):
    xy = np.asarray(origin)
    require(
        xy.shape == (2,) and (xy >= 0).all() and np.array_equal(xy, np.floor(xy)), "Non-integral origin"
    )
    return xy.astype(int)


def overlap(first, second):
    """Exact intersection on an integer lattice, using half-open pixel cells."""
    a, xy = first
    b, uv = second
    xy, uv = origin_xy(xy), origin_xy(uv)
    lo = np.maximum(xy, uv)
    hi = np.minimum(xy + a.shape[::-1], uv + b.shape[::-1])
    if (lo >= hi).any():
        return 0, 0

    def window(mask, corner):
        left, top = lo - corner
        right, bottom = hi - corner
        return mask[top:bottom, left:right]

    aa, bb = window(a, xy), window(b, uv)
    require(aa.shape == bb.shape and aa.size == np.prod(hi - lo), "Grid slicing error")
    return aa.size, int(np.count_nonzero(aa & bb))


def shells(distances):
    """Nonzero exterior distance. Boundary values belong to the smaller shell."""
    x = np.asarray(distances)
    require(np.isfinite(x).all() and (x > 0).all(), "Non-exterior pixel")
    return (x > 20).astype(np.int8) + (x > 40) + (x > 80) + (x > 150)


def shifted(band, component, distance=SHIFT):
    """Audit +x displacement on the intersection of two supported domains."""
    require(distance > 0 and band.shape == component.shape, "Bad shift")
    target = np.full_like(band, VOID)
    a, b = band[:, :-distance], band[:, distance:]
    both = (a >= 0) & (b >= 0)
    same = component[:, :-distance] == component[:, distance:]
    ok = both & same
    target[:, :-distance][ok] = b[ok]
    return target, {
        "source": int((band >= 0).sum()),
        "past_grid_edge": int((band[:, -distance:] >= 0).sum()),
        "destination_unassigned": int(((a >= 0) & (b < 0)).sum()),
        "different_component": int((both & ~same).sum()),
        "common": int(ok.sum()),
    }


def contact(poly, component, origin, interior):
    """Check every apparently touched square, including boundary contact."""
    lo, hi = np.asarray(poly.bounds).reshape(2, 2) - origin
    bounds = np.asarray(component.shape[::-1])
    edge = (lo <= 0).any() or (hi >= bounds).any()
    x, y = np.maximum(np.ceil(lo - 1).astype(int), 0)
    end_x, end_y = np.minimum(np.floor(hi + 1).astype(int), bounds)
    if x >= end_x or y >= end_y:
        return [], True
    labels = component[y:end_y, x:end_x]
    xx = np.arange(x, end_x) + origin[0]
    yy = np.arange(y, end_y) + origin[1]
    inside = shapely.intersects_xy(poly, xx[None, :] + 0.5, yy[:, None] + 0.5)
    interior[y:end_y, x:end_x] |= inside
    if inside.any() and labels.min() == labels.max():
        touched = {int(labels.min())}
    else:
        boxes = shapely.box(xx[None, :], yy[:, None], xx[None, :] + 1, yy[:, None] + 1)
        touched = set(np.unique(labels[shapely.distance(boxes, poly) == 0]).tolist())
    valid = touched - {0}
    return sorted(valid), bool(edge or 0 in touched or len(valid) != 1)


def domains(profiles, mask, origin, reference):
    """Independent four-connectivity, closed-square contact and profile censoring."""
    count, cc = cv2.connectedComponentsWithAlgorithm(mask.astype(np.uint8), 4, cv2.CV_32S, cv2.CCL_WU)
    alias = np.zeros(count, dtype=np.int32)
    alias[cc] = reference.labels
    require(
        len(np.unique(alias)) == count == reference.n_components + 1
        and np.array_equal(alias[cc], reference.labels),
        "Tissue domain mismatch",
    )
    interior = np.zeros_like(mask)
    contours = profiles.geometry.to_numpy()
    bounds = shapely.bounds(contours)
    keep = ~profiles.truncated.to_numpy(bool)
    by_component = defaultdict(list)
    for i, p in enumerate(contours):
        keys, bad = contact(p, cc, origin, interior)
        for key in keys:
            by_component[key].append(i)
        x, y, u, v = bounds[i]
        neighbours = np.flatnonzero(
            (bounds[:, 0] <= u) & (bounds[:, 1] <= v) & (bounds[:, 2] >= x) & (bounds[:, 3] >= y)
        )
        others = contours[neighbours[neighbours != i]]
        keep[i] &= not (bad or np.any(shapely.distance(others, p) == 0))
    require(np.array_equal(keep, reference.keep), "Different truncation or intersection decisions")
    require(
        {alias[k]: v for k, v in by_component.items()}
        == {k: a.tolist() for k, (a, _) in reference.trees.items()},
        "Missing competing profile",
    )
    return cc, interior, keep, by_component


class Segments:
    def __init__(self, shapes, indices):
        lines = []
        owner = []
        for i in indices:
            for poly in shapely.get_parts(shapes[i]):
                xy = np.asarray(poly.exterior.coords)
                lines.append(np.stack([xy[:-1], xy[1:]], axis=1))
                owner.extend([i] * (len(xy) - 1))
        self.xy = np.concatenate(lines)
        self.ids = np.asarray(owner, dtype=np.int32)
        self.tree = shapely.STRtree(shapely.linestrings(self.xy))

    def nearest(self, xy):
        pair, d = self.tree.query_nearest(shapely.points(xy), return_distance=True, all_matches=True)
        k, i = pair
        owners = self.ids[i]
        low = np.full(len(xy), len(self.ids) + int(self.ids.max()), np.int32)
        high = np.full(len(xy), -1, np.int32)
        np.minimum.at(low, k, owners)
        np.maximum.at(high, k, owners)
        require((high >= 0).all(), "Incomplete nearest segment results")
        distance = np.empty(len(xy))
        distance[k] = d
        return low, distance, high != low

    def project(self, point, owner):
        """No search tree or geometry library. Project to every segment in this component."""
        v = self.xy[:, 1] - self.xy[:, 0]
        h = point - self.xy[:, 0]
        size = np.einsum("ij,ij->i", v, v)
        t = np.divide(np.einsum("ij,ij->i", h, v), size, out=np.zeros(len(size)), where=size > 0)
        delta = h - np.clip(t, 0, 1)[:, None] * v
        d = np.hypot(delta[:, 0], delta[:, 1])
        require(d[self.ids == owner].min() <= d.min() + EPS, "Projection chose a closer competitor")
        return float(d.min())


def replay(profiles, mask, origin):
    """Compare the two projection paths at every viable center in bounded chunks."""
    origin = origin_xy(origin)
    reference = geometry.Partition(profiles, mask, section="check", origin_um=origin)
    cc, inside, keep, groups = domains(profiles, mask, origin, reference)
    band = np.full(mask.shape, VOID, dtype=np.int8)
    trees = {k: Segments(profiles.geometry.to_numpy(), ids) for k, ids in groups.items()}
    errors = {"search": 0.0, "projection": 0.0}
    qc = Counter(
        grid_pixels=mask.size,
        off_support_pixels=int((~mask).sum()),
        components=reference.n_components,
        input_profiles=len(profiles),
        assigned_profiles=int(keep.sum()),
        censored_profiles=int((~keep).sum()),
        viable_area_um2=int(mask.sum()),
    )
    # Keep sparse analytical checks across sections and distance bands.
    seen = set()
    for top in range(0, len(mask), 64):
        y, x = np.nonzero(mask[top : top + 64])
        if not len(x):
            continue
        y += top
        xy = np.column_stack([x, y]) + origin + 0.5
        predicted = reference.query(xy)
        part = cc[y, x]
        internal = inside[y, x]
        result = np.where(internal, INTERIOR, EMPTY).astype(np.int32)
        layer = result.astype(np.int8)
        for key in np.unique(part):
            if key not in trees:
                continue
            ii = np.flatnonzero((part == key) & ~internal)
            if not len(ii):
                continue
            cand, d, tie = trees[key].nearest(xy[ii])
            result[ii] = np.where(keep[cand], cand, CENSORED)
            layer[ii] = np.where(keep[cand], shells(d), CENSORED)
            require(np.array_equal(tie, predicted.tied[ii]), "Exterior tie mismatch")
            errors["search"] = max(errors["search"], float(np.max(abs(predicted.distance[ii] - d))))
            qc["tied_pixels"] += int((tie & keep[cand]).sum())
            # Once per section and category, including clipped competitors and ties.
            kinds = np.where(tie, 8, layer[ii])
            for category in np.unique(kinds):
                if category in seen:
                    continue
                seen.add(category)
                j = np.flatnonzero(kinds == category)[0]
                check = trees[key].project(xy[ii[j]], cand[j])
                errors["projection"] = max(errors["projection"], abs(check - float(d[j])))
                qc["projection_samples"] += 1
        valid = result >= 0
        require(np.array_equal(result, predicted.owner), "Owner or eligibility mismatch")
        require(
            np.array_equal(layer[valid], np.searchsorted(geometry.CUTS, predicted.distance[valid])),
            "Shell mismatch",
        )
        band[y, x] = layer
    require(max(errors.values()) < EPS, "Segment and polygon distances disagree")
    for code, name in (
        (INTERIOR, "interior_pixels"),
        (EMPTY, "unowned_pixels"),
        (CENSORED, "censored_pixels"),
    ):
        qc[name] = int((band == code).sum())
    qc["assigned_pixels"] = int((band >= 0).sum())
    qc["primary_pixels"] = int(((band == 0) | (band == 1)).sum())
    require(
        qc["assigned_pixels"]
        + sum(qc[k] for k in ("interior_pixels", "unowned_pixels", "censored_pixels"))
        == qc["viable_area_um2"],
        "Pixel partition failed",
    )
    for k, name in enumerate(SHELLS):
        qc[name] = int((band == k).sum())
    offset, checks = shifted(band, cc)
    require(
        checks["source"] == sum(v for k, v in checks.items() if k != "source"),
        "Displacement accounting failed",
    )
    require(checks["common"] == int((offset >= 0).sum()), "Displaced grid mismatch")
    return band, offset, qc, checks, errors


def molecular(path, pages, extent=None):
    """Project Q20 transcript rows once per raw region after excluding vascular marker genes."""
    omitted = set(BLOOD + ENDOTHELIAL + LYMPH)
    field = np.max([xy + band.shape[::-1] for xy, band, _ in pages], axis=0)
    extent = field if extent is None else np.asarray(extent)
    require(
        extent.shape == (2,) and np.isfinite(extent).all() and (extent >= field).all(),
        "Unexpected raw extent",
    )
    # Bin by searching the actual edges instead of casting the coordinates to integers.
    # The image can contain finite transcript coordinates outside the int64 range.
    edges = np.arange(np.ceil(extent.max()) + 1, dtype=float)
    qc = Counter()
    cols = ["cell_id", "is_gene", "qv", "feature_name", "x_location", "y_location"]
    for batch in pq.ParquetFile(path).iter_batches(250000, columns=cols, use_threads=False):
        flagged = pc.fill_null(batch["is_gene"], False).to_numpy(zero_copy_only=False)
        keep = flagged & (batch["qv"].to_numpy() >= 20)
        qc["all_genic_q20"] += int(keep.sum())
        names = pc.dictionary_encode(batch["feature_name"])
        require(names.null_count == 0, "Missing gene name")
        grid = np.column_stack([batch[a].to_numpy() for a in cols[-2:]]).astype(float)
        valid = np.isfinite(grid).all(axis=1) & ((grid >= 0) & (grid < extent)).all(axis=1)
        overflow = (np.abs(grid) >= 2.0**63).any(axis=1)
        qc["raw_rows"] += len(grid)
        qc["outside_native"] += int((~valid).sum())
        qc["int64_risk"] += int(overflow.sum())
        qc["outside_native_genic_q20"] += int((~valid & keep).sum())
        qc["int64_risk_genic_q20"] += int((overflow & keep).sum())
        if not valid.all():
            drop = batch.filter(~valid & keep)
            qc["outside_native_assigned_to_cell_q20"] += sum(
                key != "UNASSIGNED" for key in drop["cell_id"].to_pylist()
            )
            qc["outside_native_target_q20"] += sum(
                gene in {"CCL19", "CD3E", "CD3G"} for gene in drop["feature_name"].to_pylist()
            )
        keep &= ~np.isin(
            names.indices.to_numpy(),
            [i for i, v in enumerate(names.dictionary.to_pylist()) if v in omitted],
        )
        qc["non_input_q20"] += int(keep.sum())
        qc["outside_native_non_input_q20"] += int((keep & ~valid).sum())
        grid = grid[keep & valid]
        ix = np.searchsorted(edges, grid, side="right") - 1
        require(((ix <= grid) & (grid < ix + 1)).all(), "Position outside selected unit bin")
        covered = np.zeros(len(ix), np.uint8)
        for xy, band, offset in pages:
            x, y = (ix - xy).T
            chosen = np.flatnonzero((x >= 0) & (y >= 0) & (x < band.shape[1]) & (y < band.shape[0]))
            p = band[y[chosen], x[chosen]]
            q = offset[y[chosen], x[chosen]]
            covered[chosen[p != VOID]] += 1
            for j, v in enumerate(np.bincount(p[p >= 0], minlength=5)):
                qc[SHELLS[j]] += int(v)
            ok = q >= 0
            qc["common"] += int(ok.sum())
            for name, status in [("intact", p), ("displaced", q)]:
                qc[name + "_near_common"] += int((ok & (status == 0)).sum())
                qc[name + "_far_common"] += int((ok & (status == 2)).sum())
        require((covered <= 1).all(), "Repeated location in a raw region")
        qc["on_support"] += int(covered.sum())
    qc["assigned"] = sum(qc[s] for s in SHELLS)
    require(
        qc["common"] <= qc["assigned"] <= qc["on_support"] <= qc["non_input_q20"],
        "Impossible molecular nesting",
    )
    return qc


def check_region(work):
    """Compare all components of each raw acquisition in the same process."""
    cv2.setNumThreads(1)
    source, roster, _ = allocation.setup()
    bundle, indices = work
    meta = readj(source.source(f"data/derived/audit/regions/{bundle}/qc.json"))
    ome = meta["ome"]
    require(
        ome["origin_um"] == [0.0, 0.0] and ome["direction"] == "x right, y down",
        "Unsupported native coordinate system",
    )
    extent = np.array(ome["shape"][::-1]) * ome["pitch_um"]
    pages = []
    total, shift, over = Counter(), Counter(), Counter()
    deviation = defaultdict(float)
    for idx in indices:
        row = roster[idx]
        sec = readj(source.source("data/derived/audit/sections/" + row["section"] + "/section.json"))
        require(
            sec["bundle"] == bundle == meta["bundle"] and sec["section"] == row["section"],
            "Component belongs to a different region",
        )
        profiles, _, mask, origin = allocation.load(source, row)
        origin = origin_xy(origin)
        require((origin + mask.shape[::-1] <= extent).all(), "Region crop beyond native field")
        prior = records.receipt(allocation.CACHE / f"{idx:02d}.json")
        band, offset, qc, checks, errors = replay(profiles, mask, origin)
        require(
            all(qc[k] == prior["totals"][k] for k in qc if k not in {*SHELLS, "projection_samples"}),
            "Pixel totals differ from the archived section",
        )
        require(all(qc[k] == prior["shells"][k]["area_um2"] for k in SHELLS), "Changed band area")
        total.update(qc)
        shift.update(checks)
        for k, v in errors.items():
            deviation[k] = max(deviation[k], v)
        pages.append((origin, band, offset))
        print("Section", idx, "pixels", qc["assigned_pixels"], "errors", errors, flush=True)
    for (xy, a, _), (uv, b, _) in combinations(pages, 2):
        size, shared = overlap((a != VOID, xy), (b != VOID, uv))
        _, kept = overlap((a >= 0, xy), (b >= 0, uv))
        require(shared == kept == 0, "One native location in two supports")
        over.update(
            pairs=1, intersecting_rectangles=int(size > 0), grid=size, supported=shared, assigned=kept
        )
    path = source.source(f"data/raw/S-BIAD3788/{bundle}/transcripts.parquet")
    q = molecular(path, pages, extent)
    q["regions_with_outside_native"] = int(q["outside_native"] > 0)
    require(q["all_genic_q20"] == meta["stats"]["n_genic_q20"], "Region RNA count differs from Stage I")
    return total, shift, over, q, dict(deviation), digest(source.inputs)


def check():
    archive = records.receipt(ARCHIVE)
    verify(archive["sources"])
    source, roster, _ = allocation.setup()
    source.source("src/arborst/metadata.py")
    source.source("src/arborst/common.py")
    pins = hash_files(
        [
            Path(__file__),
            ARCHIVE,
            Path("src/arborst/metadata.py"),
            Path("src/arborst/common.py"),
            Path("biology/allocation.py"),
            Path("biology/geometry.py"),
            Path("refinement/records.py"),
            Path("visual_review/extract.py"),
        ]
    )
    files = [allocation.CACHE / f"{i:02d}.json" for i in range(len(roster))]
    require(
        digest([sha(p) for p in files]) == archive["private_receipts_sha256"], "Changed source checks"
    )
    folds = [
        r for r in source.rows("manifests/folds.tsv") if (r["role"], r["design"]) == ("test", "LODO")
    ]
    by_section = {r["section"]: r for r in folds}
    groups = defaultdict(list)
    for idx, r in enumerate(roster):
        row = by_section[r["section"]]
        require(row["fold"] == r["fold"] and row["donor"] == r["donor"], "Wrong section identity")
        groups[row["bundle"]].append(idx)
    require(len(groups) == 14 and len(roster) == len(folds) == 20, "Changed region manifest")
    # Larger sections and multi-component regions first. Only coarse results leave each worker.
    tasks = sorted(
        groups.items(),
        key=lambda b: -sum(records.receipt(files[i])["totals"]["viable_area_um2"] for i in b[1]),
    )
    workers = min(5, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(check_region, tasks))
    total, shift, over, q = (sum((r[i] for r in rows), Counter()) for i in range(4))
    areas = {k: total.pop(k) for k in SHELLS}
    checks = total.pop("projection_samples")
    require(
        all(v == archive["totals"][k] for k, v in total.items())
        and all(areas[k] == archive["shells"][k]["area_um2"] for k in areas),
        "Changed global area",
    )
    require(
        over["pairs"] == sum(len(ix) * (len(ix) - 1) // 2 for ix in groups.values()),
        "Skipped region pair",
    )
    peak = {k: max(r[4][k] for r in rows) for k in ("search", "projection")}
    verify(pins)
    require(
        digest([sha(p) for p in files]) == archive["private_receipts_sha256"], "Changed source checks"
    )
    record = {
        "status": "verified",
        "schema": "arborst.discovery.area.v1",
        "sources": pins,
        "scope": "Geometric and molecular-denominator checks on the fixed method A support",
        "input_manifest_sha256": digest(sorted(r[5] for r in rows)),
        "sections": len(roster),
        "regions": len(groups),
        "shared_regions": sum(len(v) > 1 for v in groups.values()),
        "pitch_um": 1,
        "bands_um2": areas,
        "pixels": dict(total),
        "region_intersection": {
            k: over[k] for k in ("pairs", "intersecting_rectangles", "grid", "supported", "assigned")
        },
        "shift_x_um": SHIFT,
        "shift_pixels": {
            k: shift[k]
            for k in (
                "source",
                "past_grid_edge",
                "destination_unassigned",
                "different_component",
                "common",
            )
        },
        "segments": {
            "assigned_or_excluded_pixels_checked": total["viable_area_um2"],
            "owner_or_band_disagreements": 0,
            "exhaustive_projection_samples": checks,
            "max_abs_distance_error_um": peak,
            "tolerance_um": EPS,
        },
        "molecules": {
            **q,
            "outside_native_target_q20": q["outside_native_target_q20"],
            "duplicate_supported_rows": 0,
            "definition": "Q20 genic rows excluding the Stage I endothelial marker set. Counted once per native region.",
        },
        "methods": [
            "Place each half-open 1 µm square at its integer native origin. Intersect every component pair within each acquisition.",
            "Use four-connected components, closed-square contact, explicit filled interior tests and a separate search over individual exterior segments.",
            "Compare every supported center with the polygon query and the archived per-section shell totals. Project a sample against all segments without an index.",
            "Keep +80 µm displacements only inside the same connected domain with valid assignments on both ends. No wrapping.",
            "Exclude nonfinite and out-of-image positions before locating unit intervals by binary search. Target rows refer to CCL19, CD3E and CD3G.",
        ],
        "limits": [
            "Both search indexes use GEOS. The exhaustive analytical projection is a spot check.",
            "This verifies numerical consistency on fixed tissue and predicted boundaries. Biological identity and segmentation quality remain unverified.",
            "Molecular counts describe eligible denominators before statistical matching. Distinct molecules can share a pixel.",
        ],
    }
    records.seal(OUT, record)
    print("Verified", record, flush=True)


if __name__ == "__main__":
    check()
