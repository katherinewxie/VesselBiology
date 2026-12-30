"""Post hoc native-coordinate RNA sensitivity on the frozen method A maps.

Every observation is a genic molecule. Assigned and unassigned molecules enter
identically. Cell labels, segmented-cell ownership and treatment play no role.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import atomic, digest, hash_files, readj, require, sha, verify
from arborst.metadata import BLOOD, ENDOTHELIAL, LYMPH
from biology import allocation, geometry
from refinement import records

from . import core, labels, stats

ROOT = Path("runs/cache/discovery/transcripts")
PUBLIC = Path("results/discovery/transcripts.json")
PANELS = {"CD3": (labels.T_CORE, ("CD68", "CD163")), "CCL19": (("CCL19",), labels.F_PANEL)}
GENES = tuple(g for pair in PANELS.values() for panel in pair for g in panel)
CODE = {g: i + 1 for i, g in enumerate(GENES)}
EXCLUDED = frozenset((*ENDOTHELIAL, *BLOOD, *LYMPH))
OFFSETS = ((80, 0), (-80, 0), (0, 80), (0, -80))
BLOCK = ["component", "depth", "square_x", "square_y"]
MIN_PANEL = 5.0
MIN_ALL = 100.0


def sources():
    return hash_files(
        [
            Path(__file__),
            *(
                Path(p)
                for p in (
                    "discovery/core.py",
                    "discovery/labels.py",
                    "discovery/space.py",
                    "discovery/stats.py",
                    "discovery/plan.json",
                    "biology/geometry.py",
                    "biology/allocation.py",
                    "refinement/records.py",
                    "visual_review/extract.py",
                    "src/arborst/common.py",
                    "src/arborst/metadata.py",
                )
            ),
        ]
    )


def molecular_batch(batch, start):
    """Encode only the selected genes, keeping every other non-input gene in the denominator."""
    keep = pc.fill_null(batch["is_gene"], False).to_numpy(zero_copy_only=False)
    keep = keep & (batch["qv"].to_numpy() >= 20)
    names = pc.dictionary_encode(batch["feature_name"])
    require(not names.null_count and not batch["cell_id"].null_count, "Missing molecule identifier")
    code = np.array(
        [-1 if g in EXCLUDED else CODE.get(g, 0) for g in names.dictionary.to_pylist()], dtype=np.int8
    )[names.indices.to_numpy()]
    orphan = pc.equal(batch["cell_id"], "UNASSIGNED").to_numpy(zero_copy_only=False)
    index = np.flatnonzero(keep & (code >= 0))
    xy = np.column_stack([batch[k].to_numpy()[index] for k in ("x_location", "y_location")]).astype(
        float
    )
    require(np.isfinite(xy).all(), "Invalid RNA coordinate")
    return xy, code[index], orphan[index], start + index, int(keep.sum()), int(orphan[keep].sum())


def project(part, depth, xy, feature, unassigned, row):
    """Use native XY for wall distance and block. Only support and depth use the containing pixel."""
    uv = xy - part.origin
    inside = np.flatnonzero(((uv >= 0) & (uv < part.labels.shape[::-1])).all(axis=1))
    x, y = np.floor(uv[inside]).astype(np.int64).T
    chosen = inside[part.labels[y, x] > 0]
    if not len(chosen):
        return None
    q = part.query(xy[chosen])
    ok = q.owner >= 0
    require((q.distance[ok] > 0).all(), "Vessel interior entered analysis")
    if not ok.any():
        return None
    take = chosen[ok]
    x, y = np.floor(uv[take]).astype(np.int64).T
    block_x, block_y = np.floor(xy[take] / 250.0).astype(np.int32).T
    return pd.DataFrame(
        {
            "row": row[take],
            "gene": feature[take],
            "unassigned": unassigned[take],
            "x": xy[take, 0],
            "y": xy[take, 1],
            "component": q.component[ok],
            "square_x": block_x,
            "square_y": block_y,
            "depth": np.digitize(depth[y, x], core.DEPTH).astype(np.uint8),
            "owner": q.owner[ok],
            "distance": q.distance[ok],
        }
    )


def read(source, part, row):
    prefix = f"data/raw/S-BIAD3788/{row['bundle']}"
    qc = readj(source.source(f"data/derived/audit/regions/{row['bundle']}/qc.json"))
    panel = readj(source.source(prefix + "/gene_panel.json"))
    measured = [
        t["type"]["data"]["name"]
        for t in panel["payload"]["targets"]
        if t["type"]["descriptor"] == "gene"
    ]
    require(
        qc["panel_id"] == "hAtlas_v1.1"
        and all(measured.count(g) == 1 for g in GENES)
        and len(CODE) == len(GENES)
        and not EXCLUDED.intersection(GENES),
        "Unexpected gene panel",
    )
    with np.load(source.source(f"data/derived/inputs/{row['section']}/support.npz")) as f:
        epi = f["epithelial"]
    depth = (
        cv2.distanceTransform(np.uint8(~epi), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        if epi.any()
        else np.full(epi.shape, np.inf, np.float32)
    )
    frames = []
    raw = pq.ParquetFile(source.source(prefix + "/transcripts.parquet"))
    columns = ["is_gene", "qv", "feature_name", "cell_id", "x_location", "y_location"]
    start = q20 = orphan = 0
    for batch in raw.iter_batches(200000, columns=columns, use_threads=False):
        xy, feature, ua, idx, n, m = molecular_batch(batch, start)
        start += len(batch)
        q20 += n
        orphan += m
        item = project(part, depth, xy, feature, ua, idx)
        if item is not None:
            frames.append(item)
    expected = qc["stats"]
    require(
        start == expected["n_rows"]
        and q20 == expected["n_genic_q20"]
        and orphan == expected["n_unassigned_q20"],
        "Mismatch with regional RNA audit",
    )
    data = pd.concat(frames, ignore_index=True)
    index = data.pop("row").to_numpy()
    require(len(index) > 0 and (np.diff(index) > 0).all() and index[-1] < start, "Repeated molecule")
    # Protect against double-counting in adjacent sections cut from one raw region.
    retained = np.zeros(start, bool)
    retained[index] = True
    return data, np.packbits(retained), {"rows": start, "q20": q20, "unassigned": orphan}


def arms(distance, minimum=0):
    d = np.asarray(distance, dtype=float)
    return (d > minimum) & (d <= 20), (d > 40) & (d <= 80)


def matched(near, far, target, key):
    record = stats.match(near, far, target, key)
    for k in ("y1", "y0"):
        record[k] = int(record.get(k, 0))
    return record


def verify_match(frame, target, result):
    """Independently estimate the main fraction via grouped marker counts."""
    groups = []
    for arm in arms(frame.distance):
        tab = frame.loc[arm, BLOCK].assign(response=target[arm])
        groups.append(tab.groupby(BLOCK).response.agg(["size", "sum"]))
    a, b = groups
    joint = a.join(b, how="inner", lsuffix="_n", rsuffix="_f")
    require(len(joint) == result["strata"], "Changed marker overlap")
    if joint.empty:
        require(result["delta"] is None, "Missing support treated as a zero")
        return
    w = 1 / (1 / joint.size_n + 1 / joint.size_f)
    left = np.average(joint.sum_n / joint.size_n, weights=w)
    right = np.average(joint.sum_f / joint.size_f, weights=w)
    require(
        np.allclose(
            [left, right, w.sum()],
            [result["left"], result["right"], result["weight"]],
            rtol=1e-12,
            atol=1e-12,
        ),
        "Independent marker comparison failed",
    )


def displaced(part, frame):
    """Move marker positions only. Keep original local block and require same connected piece."""
    coordinates = frame[["x", "y"]].to_numpy()
    component = frame.component.to_numpy()
    distances = [frame.distance.to_numpy()]
    for offset in OFFSETS:
        q = part.query(coordinates + offset)
        distances.append(np.where((q.owner >= 0) & (q.component == component), q.distance, np.nan))
    return np.stack(distances)


def spatial(key, distances, positive):
    """Harmonize stratum support and weights over the original and all four shifts."""
    key, distances, positive = map(np.asarray, (key, distances, positive))
    require(
        distances.shape == (1 + len(OFFSETS), len(key)) and positive.shape == key.shape,
        "Inconsistent displacement arrays",
    )
    valid = np.isfinite(distances).all(axis=0)
    _, index = np.unique(key[valid], return_inverse=True)
    n = int(index.max(initial=-1)) + 1
    values = positive[valid]
    groups, successes = [], []
    for d in distances[:, valid]:
        near, far = arms(d)
        groups.append([np.bincount(index[arm], minlength=n) for arm in (near, far)])
        successes.append([np.bincount(index[arm & values], minlength=n) for arm in (near, far)])
    total = np.array(groups)
    hits = np.array(successes)
    inside = (total > 0).all(axis=(0, 1))
    a, b = total[:, :, inside], hits[:, :, inside]
    weights = len(distances) / (1 / a).sum(axis=(0, 1))
    estimates = np.average(b / a, axis=2, weights=weights) if len(weights) else None

    def summarize(selected):
        # Shifted totals count placements across four directions, not distinct molecules.
        used = a[selected].sum(axis=(0, 2))
        targets = b[selected].sum(axis=(0, 2))
        l, r = map(float, estimates[selected].mean(axis=0)) if estimates is not None else (None, None)
        return {
            "left": l,
            "right": r,
            "delta": l - r if l is not None else None,
            "weight": float(weights.sum()),
            "strata": int(inside.sum()),
            "eligible": int(total[selected].sum()),
            "used1": int(used[0]),
            "used0": int(used[1]),
            "y1": int(targets[0]),
            "y0": int(targets[1]),
        }

    return summarize(slice(0, 1)), summarize(slice(1, None))


def is_gene(frame, genes):
    return np.isin(frame.gene.to_numpy(), [CODE[g] for g in genes])


def analyze(data, part):
    """Keep the marker denominator explicit and compare against total non-input RNA."""
    key = data.groupby(BLOCK, sort=False).ngroup().to_numpy()
    near, far = arms(data.distance)
    only = data.gene.to_numpy() > 0
    markers = data.loc[only].copy()
    distances = displaced(part, markers)
    results = {}
    for name, (target, ref) in PANELS.items():
        selected = is_gene(markers, target + ref)
        m = markers.loc[selected]
        positive = is_gene(m, target)
        local = key[only][selected]
        k = m.groupby([*BLOCK, "owner"], sort=False).ngroup().to_numpy(dtype=int)
        base = matched(*arms(m.distance), positive, local)
        verify_match(m, positive, base)
        orig, shift = spatial(local, distances[:, selected], positive)
        result = {
            "base": base,
            "gap": matched(*arms(m.distance, 5), positive, local),
            "within": matched(*arms(m.distance), positive, k),
            "common": orig,
            "shift80": shift,
        }
        for gene in ref:
            keep = m.gene.to_numpy() != CODE[gene]
            result[f"omit_{gene}"] = matched(
                *arms(m.distance.to_numpy()[keep]), positive[keep], local[keep]
            )
        for term, genes in (("target", target), ("reference", ref)):
            hit = is_gene(data, genes)
            result[f"{term}_per_10k"] = matched(near, far, hit, np.zeros(len(data), np.int8))
            result[f"{term}_matched_per_10k"] = matched(near, far, hit, key)
        results[name] = result

    def totals(mask):
        counts = data.gene.to_numpy()[mask]
        unassigned = data.unassigned.to_numpy()[mask]

        def panel_counts(genes):
            n = np.bincount(genes, minlength=1 + len(GENES))
            return {"all": len(genes), **{g: int(n[i]) for g, i in CODE.items()}}

        return {"total": panel_counts(counts), "unassigned": panel_counts(counts[unassigned])}

    counts = {
        k: totals(mask)
        for k, mask in (("exterior", np.ones(len(data), bool)), ("near", near), ("far", far))
    }
    return results, counts


def measure(i):
    start = time.monotonic()
    code = sources()
    f, roster, pins = allocation.setup()
    row = core.roster()[i]
    require(row["section"] == roster[i]["section"], "Wrong section")
    profiles, _, mask, origin = allocation.load(f, roster[i])
    part = geometry.Partition(profiles, mask, section=row["section"], origin_um=origin)
    frame, occupied, region = read(f, part, row)
    print("Projected native coordinates", i, len(frame), flush=True)
    sample = frame.sample(n=min(64, len(frame)), random_state=stats.SEED + i)
    audit = allocation.independent(part, sample[["x", "y"]].to_numpy())
    require(audit["checked"] == len(sample), "Native-point validation missed positions")
    out, counts = analyze(frame, part)
    path = ROOT / f"{i:02d}.bits"
    atomic(path, occupied.tobytes())
    verify({**code, **pins})
    records.seal(
        ROOT / f"{i:02d}.json",
        dict(
            index=i,
            sources=code,
            inputs=f.inputs,
            region=region,
            bits=sha(path),
            audit=audit,
            results=out,
            counts=counts,
            **records.usage(start),
        ),
    )
    print("Verified marker strata", i, flush=True)


def aggregate(units, rows, threshold=MIN_PANEL, scale=1.0):
    """Equal sections and donors. Only descriptive intervals, no hypothesis tests."""
    require(len({r["section"] for r in units}) == len(rows) == len(units), "Mixed or duplicate sections")
    keep = defaultdict(list)
    scans = {}
    for u, r in zip(units, rows, strict=True):
        if r["delta"] is None or r["weight"] < threshold:
            continue
        d = u["donor"]
        require(scans.setdefault(d, u["scan"]) == u["scan"], "Donor crossed scans")
        keep[d].append(r)
    section = [r for rr in keep.values() for r in rr]
    out = {k: sum(r[k] for r in section) for k in ("strata", "eligible", "used1", "used0", "y1", "y0")}
    out.update(
        n=len(keep),
        sections=len(section),
        total_sections=len(rows),
        pos=0,
        neg=0,
        left=None,
        right=None,
        mean=None,
        ci=None,
        loo=None,
        range=None,
        scan_means={},
    )
    if not keep:
        return out
    donors = sorted(keep)
    means = scale * np.array(
        [[np.mean([r[k] for r in keep[d]]) for k in ("left", "right")] for d in donors]
    )
    delta = means[:, 0] - means[:, 1]
    out.update(
        left=float(means[:, 0].mean()),
        right=float(means[:, 1].mean()),
        mean=float(delta.mean()),
        pos=int((delta > 1e-12).sum()),
        neg=int((delta < -1e-12).sum()),
        range=[float(delta.min()), float(delta.max())],
        scan_means={
            s: float(delta[[scans[d] == s for d in donors]].mean()) for s in sorted(set(scans.values()))
        },
    )
    if len(delta) > 1:
        boot = np.random.default_rng(stats.SEED).choice(delta, (stats.BOOT, len(delta))).mean(axis=1)
        loo = (delta.sum() - delta) / (len(delta) - 1)
        out.update(
            ci=np.quantile(boot, [0.025, 0.975]).tolist(), loo=[float(loo.min()), float(loo.max())]
        )
    return out


def combine_bits(existing, occupied, expected):
    require(
        existing.shape == occupied.shape and not (existing & occupied).any(), "Region reused RNA rows"
    )
    require(int(np.unpackbits(occupied).sum()) == expected, "Retained position count mismatch")
    existing |= occupied


def summarize():
    code = sources()
    roster = core.roster()
    parts, hashes, files = [], [], {}
    regions, occupied = {}, {}
    for i, row in enumerate(roster):
        path = ROOT / f"{i:02d}.json"
        r = records.receipt(path)
        require(r["index"] == i and r["sources"] == code, "Stale RNA result")
        for file, h in r["inputs"].items():
            require(files.setdefault(file, h) == h, "Conflicting input digest")
        region = row["bundle"]
        require(regions.setdefault(region, r["region"]) == r["region"], "Changed raw region counts")
        bits = path.with_suffix(".bits")
        require(sha(bits) == r["bits"], "Corrupt molecule index")
        a = np.fromfile(bits, np.uint8)
        size = (r["region"]["rows"] + 7) // 8
        combine_bits(
            occupied.setdefault(region, np.zeros(size, np.uint8)),
            a,
            r["counts"]["exterior"]["total"]["all"],
        )
        hashes.append(sha(path))
        parts.append(r)
    require(
        len(regions) == 14 and len(parts) == 20 and len({x["donor"] for x in roster}) == 8,
        "Wrong cohort",
    )
    verify({**files, **code})
    results = {}
    for name in PANELS:
        results[name] = {}
        for key in parts[0]["results"][name]:
            rate = key.endswith("_per_10k")
            records_for_key = [r["results"][name][key] for r in parts]
            result = aggregate(
                roster, records_for_key, MIN_ALL if rate else MIN_PANEL, 10000 if rate else 1
            )
            results[name][key] = result
            print(
                name,
                key,
                result["n"],
                result["sections"],
                result["pos"],
                result["left"],
                result["right"],
                result["ci"],
            )
    counts = {
        arm: {
            kind: {g: sum(r["counts"][arm][kind][g] for r in parts) for g in ("all", *GENES)}
            for kind in ("total", "unassigned")
        }
        for arm in ("exterior", "near", "far")
    }
    for name, (target, ref) in PANELS.items():
        for label, arm in (("1", "near"), ("0", "far")):
            check = counts[arm]["total"]
            for side, genes in (("target", target), ("reference", ref)):
                out = results[name][side + "_per_10k"]
                require(
                    out["used" + label] == check["all"]
                    and out["y" + label] == sum(check[g] for g in genes),
                    "Unadjusted denominator or numerator mismatch",
                )
        a, b = (results[name][k] for k in ("common", "shift80"))
        require(all(a[k] == b[k] for k in ("sections", "n", "strata")), "Unequal shift support")
    methods = {
        "panels": PANELS,
        "excluded": sorted(EXCLUDED),
        "quality": "Genic Q20, including unassigned",
        "coordinates": "native XY in micrometres",
        "distance_um": "(0,20] versus (40,80]",
        "depth_bins_um": core.DEPTH,
        "square_um": 250,
        "minimum_weight": MIN_PANEL,
        "minimum_all_rna_weight": MIN_ALL,
        "shift_um": OFFSETS,
        "scale": "Fractions except per_10k fields. Shift totals count four placements per molecule.",
        "bootstrap": stats.BOOT,
        "seed": stats.SEED,
    }
    records.seal(
        PUBLIC,
        {
            "status": "verified",
            "scope": "post_hoc_relative_transcript_abundance",
            "sections": len(parts),
            "donors": 8,
            "regions": len(regions),
            "methods": methods,
            "raw": {k: sum(r[k] for r in regions.values()) for k in ("q20", "unassigned")},
            "counts": counts,
            "results": results,
            "checked_projections": sum(r["audit"]["checked"] for r in parts),
            "max_projection_error_um": max(r["audit"]["max_error_um"] for r in parts),
            "sources": code,
            "receipts_sha256": digest(hashes),
            "inputs_sha256": digest(files),
        },
    )
    records.receipt(PUBLIC)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.summary:
        summarize()
    else:
        measure(records.job_index(args.index, 20))
