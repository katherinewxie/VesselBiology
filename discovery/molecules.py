"""Descriptive RNA validation independent of cell assignments and atlas cell types.

Project Q20 molecular positions to 1 µm grid centers on the archived blood map.
The denominator excludes the endothelial features used to form method A calls.
Include unassigned molecules. A result cannot identify the producing cell type.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst.common import digest, hash_files, readj, require, sha, verify
from arborst.metadata import BLOOD, ENDOTHELIAL, LYMPH
from biology import allocation, geometry
from refinement import records

from . import core, stats

ROOT = core.CACHE / "molecules"
PUBLIC = core.RESULT / "molecules.json"
EXCLUDE = frozenset((*ENDOTHELIAL, *BLOOD, *LYMPH))
TARGETS = {"CCL19": ("CCL19",), "CD3": ("CD3E", "CD3G")}
MODES = ("base", "gap", "within", "shift80")


def sources():
    return hash_files(
        [
            Path(__file__),
            Path("discovery/core.py"),
            Path("discovery/stats.py"),
            Path("discovery/space.py"),
            Path("biology/geometry.py"),
            Path("biology/allocation.py"),
            Path("src/arborst/metadata.py"),
            Path("results/discovery/summary.json"),
        ]
    )


def counts(path, shape, origin, allowed):
    """Aggregate by occupied pixel before the exact projection of each pixel center."""
    h, w = shape
    slot = np.zeros((1 + len(TARGETS), h * w), dtype=np.uint32)
    loaded = usable = 0
    for b in pq.ParquetFile(path).iter_batches(
        250000, columns=["is_gene", "qv", "feature_name", "x_location", "y_location"], use_threads=False
    ):
        good = pc.fill_null(b["is_gene"], False).to_numpy(zero_copy_only=False) & (
            b["qv"].to_numpy() >= 20
        )
        loaded += int(good.sum())
        names = pc.dictionary_encode(b["feature_name"])
        ids = names.indices.to_numpy()
        names = names.dictionary.to_pylist()
        good &= np.array([v not in EXCLUDE for v in names])[ids]
        x, y = (
            b[k + "_location"].to_numpy().astype(float) - o for k, o in zip("xy", origin, strict=True)
        )
        # Reject sentinel coordinates in floating point. Some finite off-slide
        # values in the raw batches can exceed the int64 range.
        good &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x = np.floor(x[good]).astype(np.int64)
        y = np.floor(y[good]).astype(np.int64)
        inside = allowed[y, x]
        flat = (y * w + x)[inside]
        usable += len(flat)
        np.add.at(slot[0], flat, 1)
        feat = ids[good][inside]
        for j, group in enumerate(TARGETS.values(), 1):
            positive = np.array([k in group for k in names])[feat]
            np.add.at(slot[j], flat[positive], 1)
    require(slot[0].sum() == usable and (slot[1:].sum(axis=0) <= slot[0]).all(), "Lost spots")
    return slot, loaded, usable


def matched(key, a, b, z):
    """Compare target fractions at equal local total RNA opportunity."""
    valid = a | b
    group = key[valid]
    group, inv = np.unique(group, return_inverse=True)
    slots = []
    for arm in (a, b):
        arm = arm[valid]
        values = z[:, valid][:, arm]
        slots.append(np.stack([np.bincount(inv[arm], weights=v, minlength=len(group)) for v in values]))
    u, v = slots
    share = (u[0] > 0) & (v[0] > 0)
    r, s = u[:, share], v[:, share]
    w = r[0] * s[0] / (r[0] + s[0])
    out = {}
    for j, name in enumerate(TARGETS, 1):
        x = float(np.average(r[j] / r[0], weights=w)) if len(w) else None
        y = float(np.average(s[j] / s[0], weights=w)) if len(w) else None
        out[name] = {
            "left": x,
            "right": y,
            "delta": x - y if len(w) else None,
            "weight": float(w.sum()),
            "strata": int(share.sum()),
            "eligible": int(u[0].sum() + v[0].sum()),
            "used1": int(r[0].sum()),
            "used0": int(s[0].sum()),
            "y1": int(r[j].sum()),
            "y0": int(s[j].sum()),
        }
    return out


def measure(i):
    start = time.monotonic()
    code = sources()
    source, roster, _ = allocation.setup()
    row = core.roster()[i]
    require(row["section"] == roster[i]["section"], "Wrong roster")
    profiles, _, mask, origin = allocation.load(source, roster[i])
    part = geometry.Partition(profiles, mask, section=row["section"], origin_um=origin)
    raw = source.source("data/raw/S-BIAD3788/" + row["bundle"] + "/transcripts.parquet")
    qc = readj(source.source("data/derived/audit/regions/" + row["bundle"] + "/qc.json"))
    slot, n, usable = counts(raw, mask.shape, origin, mask)
    require(n == qc["stats"]["n_genic_q20"], "Q20 total mismatch")
    occupied = np.flatnonzero(slot[0])
    z = slot[:, occupied]
    del slot
    y, x = np.divmod(occupied, mask.shape[1])
    xy = part.coords(y, x)
    empty = np.array([], int)

    def locate(coords):
        owner, dist = [], []
        for a in range(0, len(coords), 100000):
            q = part.query(coords[a : a + 100000])
            owner.append(q.owner)
            dist.append(q.distance)
        return np.concatenate(owner or [empty]), np.concatenate(dist or [empty])

    owner, d = locate(xy)
    with np.load(source.source("data/derived/inputs/" + row["section"] + "/support.npz")) as f:
        epi = f["epithelial"]
    depth = cv2.distanceTransform(np.uint8(~epi), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[y, x]
    strata = stats.codes(
        part.labels[y, x],
        np.digitize(depth, core.DEPTH),
        np.floor(xy[:, 0] / 250),
        np.floor(xy[:, 1] / 250),
    )
    keep = owner >= 0
    print("Molecules", i, n, usable, int(z[0, keep].sum()), "pixels", len(owner), flush=True)
    out = {}
    for mode in MODES:
        low = 5 if mode == "gap" else 0
        key = owner if mode == "within" else strata
        if mode == "shift80":
            # Use a common domain for the intact and displaced landmarks.
            alt, displaced = locate(xy + (80.0, 0.0))
            both = keep & (alt >= 0)
            both &= (
                part.table.support_component.to_numpy()[owner.clip(min=0)]
                == (part.table.support_component.to_numpy()[alt.clip(min=0)])
            )
            out["common"] = matched(key, both & (d <= 20), both & (d > 40) & (d <= 80), z)
            out[mode] = matched(
                key, both & (displaced <= 20), both & (displaced > 40) & (displaced <= 80), z
            )
        else:
            out[mode] = matched(key, keep & (d > low) & (d <= 20), keep & (d > 40) & (d <= 80), z)
    verify(code)
    records.seal(
        ROOT / f"{i:02d}.json",
        {
            "index": i,
            "inputs": source.inputs,
            "sources": code,
            "counts": list(map(int, z[:, keep].sum(axis=1))),
            "results": out,
            **records.usage(start),
        },
    )


def summarize():
    roster = core.roster()
    parts, hashes = [], []
    code = sources()
    for i in range(len(roster)):
        f = ROOT / f"{i:02d}.json"
        rec = records.receipt(f)
        require(i == rec["index"] and code == rec["sources"], "Stale molecule result")
        parts.append(rec)
        hashes.append(sha(f))
    results = {}
    for k in TARGETS:
        results[k] = {}
        for mode in (*MODES, "common"):
            rows = [
                {**{a: r[a] for a in ("section", "donor", "scan")}, **p["results"][mode][k]}
                for r, p in zip(roster, parts, strict=True)
            ]
            # No inferential testing in this post hoc measurement check.
            out = stats.summarize(rows, threshold=100, full=True)
            for a in ("sign", "flip"):
                del out[a]
            results[k][mode] = out
            print(k, mode, out["n"], out["pos"], 10000 * out["left"], 10000 * out["right"], out["ci"])
    records.seal(
        PUBLIC,
        {
            "status": "verified",
            "scope": "post_hoc_molecule_positions",
            "methods": {
                "genes": TARGETS,
                "omitted": sorted(EXCLUDE),
                "qa": "Q20",
                "unit": "fraction of all eligible RNA",
                "pixel_um": 1.0,
            },
            "totals": dict(
                zip(
                    ["all", *TARGETS],
                    map(int, np.sum([p["counts"] for p in parts], axis=0)),
                    strict=True,
                )
            ),
            "results": results,
            "sources": code,
            "receipts_sha256": digest(hashes),
        },
    )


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
