"""Compact, anonymous same-tissue windows on registered stains and A contours.

Choose one geometry-centered field near each donor's median assigned cellularity
and one nonoverlapping illustration rich in nearby CCL19-positive stromal and T
observations. Neither choice is used for inference or independent reading.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from arborst.common import digest, hash_files, readj, require, sha, verify
from biology import allocation, geometry
from refinement import records
from visual_review.extract import arrays

from . import core, space

SIDE = 224
CACHE = core.CACHE / "gallery"
IMG = core.RESULT / "views.npz"
RECORD = core.RESULT / "views.json"
CHANNELS = ["dapi", "cd31", "cd3e", "cd45", "distance_bin"]


def sources():
    return hash_files(
        [
            Path(__file__),
            Path("discovery/core.py"),
            Path("discovery/space.py"),
            Path("biology/geometry.py"),
            core.RESULT / "summary.json",
        ]
    )


def candidates(t, p, mask, origin, i):
    centers = np.floor(p[space.XY].to_numpy() - origin).astype(int)
    xy = t[space.XY].to_numpy() - origin
    near = t.distance_um.to_numpy() <= 40
    positives = (t.rna_fibroblast & t.ccl).to_numpy()
    atlas_t = t.t_cell.to_numpy()
    ix, jx = cKDTree(xy).query_pairs(30, output_type="ndarray").T
    owners = t.profile_id.to_numpy()
    ok = (owners[ix] == owners[jx]) & near[ix] & near[jx]
    ok &= (positives[ix] & atlas_t[jx]) | (positives[jx] & atlas_t[ix])
    ix, jx = ix[ok], jx[ok]
    out = []
    for k, (x, y) in enumerate(centers - SIDE // 2):
        if x < 0 or y < 0 or x + SIDE > mask.shape[1] or y + SIDE > mask.shape[0]:
            continue
        fraction = float(mask[y : y + SIDE, x : x + SIDE].mean())
        if fraction < 0.60:
            continue
        inside = (xy[:, 0] >= x) & (xy[:, 0] < x + SIDE) & (xy[:, 1] >= y) & (xy[:, 1] < y + SIDE)
        if inside.sum() < 30:
            continue
        pairs = int((inside[ix] & inside[jx]).sum())
        out.append(
            {
                "i": i,
                "x": int(x),
                "y": int(y),
                "n": int(inside.sum()),
                "pairs": pairs,
                "area": fraction,
                "k": k,
                "t": int(atlas_t[inside].sum()),
            }
        )
    return out


def choose(options):
    require(len(options) >= 2, "Not enough illustration windows")
    target = np.median([r["n"] for r in options])
    first = min(options, key=lambda r: (abs(r["n"] - target), -r["area"], r["i"], r["k"]))
    available = [
        r
        for r in options
        if r["i"] != first["i"] or max(abs(r[k] - first[k]) for k in ("x", "y")) >= SIDE
    ]
    require(len(available) > 0, "No disjoint field available")
    second = min(available, key=lambda r: (-r["pairs"], -r["t"], -r["area"], r["i"], r["k"]))
    return first, second


def render_channels(source, section, loc, grid):
    prefix = Path("data/derived/registration") / section
    dst = core.CACHE / "protein" / section
    panel = records.receipt(dst / "record.json")
    require(
        panel["section"] == section and panel["qc"]["cd31_replayed"] and panel["qc"]["grid"] == grid,
        "Channels are misaligned",
    )
    with np.load(source.source(prefix / "support.npz")) as z:
        valid = z["valid"].copy()
    with np.load(source.source(f"data/derived/inputs/{section}/support.npz")) as z:
        valid &= z["tissue"] & ~z["forbidden"]
    y, x = loc["y"], loc["x"]
    sl = np.s_[y : y + SIDE, x : x + SIDE]
    channels, scales = [], []
    for name in CHANNELS[:-1]:
        if name in ("cd3e", "cd45"):
            path = dst / f"{name}.npy"
            require(sha(path) == panel["outputs"][str(path)], "Stale antigen map")
        else:
            path = source.source(prefix / f"{name}.npy")
        plane = np.load(path, mmap_mode="r", allow_pickle=False)
        require(plane.shape == valid.shape, "Wrong grid")
        a, b = np.percentile(plane[valid], [5.0, 99.7])
        require(b > a, "Flat channel")
        patch = (plane[sl].astype(np.float64) - a) / (b - a)
        patch[~valid[sl]] = 0
        channels.append(np.rint(np.clip(patch, 0, 1) ** 0.7 * 255).astype(np.uint8))
        scales.append([float(a), float(b)])
    return channels, scales, {str(dst / "record.json"): sha(dst / "record.json")}


def cell_marks(t, edge, owner_index):
    """Emit crop-local markers and distances, without global cell or field keys."""
    points = t[space.XY].to_numpy() - edge
    hit = ((points >= 0) & (points < SIDE)).all(axis=1)
    marks = []
    for j in np.flatnonzero(hit):
        row = t.iloc[j]
        flags = (
            row.t_cell,
            row.macrophage,
            row.dendritic,
            row.fibroblast,
            row.frc,
            row.rna_fibroblast and row.ccl,
            row.immune,
            row.rna_t,
            row.matched,
        )
        bits = sum(1 << i for i, flag in enumerate(flags) if flag)
        x, y = [round(v * 10) for v in points[j]]
        marks.append(
            [x, y, bits, max(1, round(row.distance_um * 10)), owner_index.get(row.profile_id, 0)]
        )
    return marks


def contours(p, edge):
    frame = shapely.box(*edge, *(edge + SIDE))
    paths, owners = [], {}
    for row in p.itertuples():
        g = shapely.from_wkb(row.outer_wkb)
        if not g.intersects(frame):
            continue
        paths_here = []
        for line in shapely.get_parts(g.intersection(frame)):
            xy = shapely.get_coordinates(line) - edge
            if len(xy) > 1:
                paths_here.append(np.rint(xy * 10).astype(int).ravel().tolist())
        if paths_here:
            paths.append(
                {
                    "lines": paths_here,
                    "active": bool(row.adhesion > 0),
                    "type": int(row.type),
                    "sources": int(row.n_src),
                }
            )
            owners[row.profile_id] = len(paths)
    return paths, owners


def extract(source, roster, public, option):
    i = option["i"]
    section = public[i]["section"]
    t, p, _, _, files = core.load(public[i])
    shapes, _, mask, origin = allocation.load(source, roster[i])
    part = geometry.Partition(shapes, mask, section=section, origin_um=origin)
    grid = readj(source.source(f"data/derived/inputs/{section}/grid.json"))["grid"]
    planes, scales, extra = render_channels(source, section, option, grid)
    edge = np.asarray(origin) + [option["x"], option["y"]]
    y, x = np.mgrid[:SIDE, :SIDE]
    q = part.query(np.c_[x.ravel(), y.ravel()] + edge + 0.5)
    zone = np.where(
        q.owner < 0,
        np.where(q.owner == geometry.INTERIOR, 1, 0),
        np.searchsorted([20.0, 40.0, 80.0], q.distance) + 2,
    )
    planes.append(zone.reshape(SIDE, SIDE).astype(np.uint8))
    paths, owners = contours(p, edge)
    marks = cell_marks(t, edge, owners)
    require(len(marks) == option["n"] and paths, "Wrong field")
    return (
        np.stack(planes),
        {
            "cells": marks,
            "outlines": paths,
            "scales": scales,
            "neighboring_pairs": option["pairs"],
            "assigned": option["n"],
            "eligible_fraction": option["area"],
        },
        {**extra, **files},
    )


def build(j):
    start = time.monotonic()
    code = sources()
    source, roster, _ = allocation.setup()
    public = core.roster()
    donor = f"D{j + 1}"
    options, ins = [], {}
    for i, r in enumerate(public):
        if r["donor"] != donor:
            continue
        t, p, _, _, files = core.load(r)
        _, _, mask, origin = allocation.load(source, roster[i])
        ins.update(files)
        options.extend(candidates(t, p, mask, origin, i))
    picks = choose(options)
    print("Windows", j, len(options), [(o["n"], o["pairs"]) for o in picks])
    info, views = [], []
    for name, choice in zip(["median", "enriched"], picks, strict=True):
        a, item, extra = extract(source, roster, public, choice)
        info.append({"donor": donor, "selection": name, "candidates": len(options), **item})
        views.append(a)
        ins.update(extra)
    verify(code)
    img = CACHE / f"{donor}.npz"
    arrays(img, {"planes": np.stack(views)})
    records.seal(
        CACHE / f"{donor}.json",
        {
            "sources": code,
            "inputs": {**ins, **source.inputs},
            "picks": picks,
            "fields": info,
            "images": sha(img),
            **records.usage(start),
        },
    )


def assemble():
    code = sources()
    fields, data, sigs = [], [], []
    for j in range(1, 9):
        rec, img = CACHE / f"D{j}.json", CACHE / f"D{j}.npz"
        payload = records.receipt(rec)
        require(payload["sources"] == code and payload["images"] == sha(img), "Changed display inputs")
        verify({k: v for k, v in payload["inputs"].items() if k.endswith("/record.json")})
        with np.load(img, allow_pickle=False) as z:
            data.append(z["planes"])
        fields.extend(payload["fields"])
        sigs.append(sha(rec))
    flat = np.concatenate(data)
    require(flat.shape == (16, len(CHANNELS), SIDE, SIDE) and flat.dtype == np.uint8, "Planes")
    require(np.max(flat[:, 4]) <= 5 and np.all(flat[:, :4].max(axis=(2, 3)) > 0), "Display channels")
    arrays(IMG, {"planes": flat})
    records.seal(
        RECORD,
        {
            "fields": fields,
            "side": SIDE,
            "channels": CHANNELS,
            "pitch_um": 1.0,
            "scale": {"percentile": [5.0, 99.7], "gamma": 0.7},
            "status": "verified",
            "scope": "illustrations_for_investigator",
            "sources": code,
            "outputs": hash_files([IMG]),
            "private_receipts": digest(sigs),
        },
    )
    print(len(fields), sum(len(f["cells"]) for f in fields), [f["neighboring_pairs"] for f in fields])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        assemble()
    else:
        build(records.job_index(args.index, 8))
