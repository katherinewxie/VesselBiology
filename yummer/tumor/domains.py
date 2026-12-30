"""Localize tumor-rich mouse tissue without reading any vascular outcome or call.

A 25 µm square gets a label from RNA in a much larger neighborhood. All tissue
pixels, including gaps filled within a region, contribute to the area.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, tsv, writej

from ..core import CACHE, GENES, private, task
from ..tiles import by_pixel
from .discover import LAB, lib, top
from .matrices import MAIN, M, O, T, load

HERE = Path(__file__).parent
P = readj(HERE / "plan.json")
C = P["spatial"]
STEP = C["step_um"]
A = P["positive"]
VALIDATION = ["Bmp2", "Ptprc", "Sox9", "Ngf", "Col1a1", "Cdkn2a", "Sox10", "Adipoq", "Mki67", "Myh4"]
RINGS = {"disk": (0, 100), "small": (0, 50), "big": (0, 150), "annulus": (50, 150)}
assert STEP == 25 and C["radius_um"] == 100
LABELS = {
    "main": "Tumor-rich tissue · primary",
    "other": "Remaining tissue · mixed or uncertain",
    "whole": "All supported tissue",
    "raw_mask": "Without island or hole cleanup",
    "lo80": "Threshold × 0.80",
    "lo90": "Threshold × 0.90",
    "hi110": "Threshold × 1.10",
    "hi120": "Threshold × 1.20",
    "small": "50 µm radius",
    "big": "150 µm radius",
    "annulus": "50–150 µm ring · center excluded",
    "minor": "Omit the locally strongest gene",
    "panel_b": "Separate 35-gene program",
    "bmp": "Bmp2 · pooled cutoff",
    "bmp2": "Bmp2 · 2 per 10,000",
    "intersection": "Both programs agree",
    "union": "Either program",
    "uncertain": "Programs disagree",
    "inner50": "Erode 50 µm",
    "inner100": "Erode 100 µm",
    "outer50": "Dilate 50 µm",
    "outer100": "Dilate 100 µm",
    "trim": "Exclude outer tissue strip · 100 µm",
    "proximal": "Inside, ≤100 µm to other tissue",
    "deeper": "Inside, >100 µm to other tissue",
}


def second():
    d = pd.read_csv(LAB / "candidates.tsv", sep="\t")
    require(
        d.loc[d.ratio >= 5, "gene"].tolist() == A and not set(d.gene) & set(GENES + VALIDATION),
        "Gene sets changed",
    )
    b = d.loc[d.ratio < 5, "gene"].tolist()
    require(len(b) == 35 and len(set(A + b)) == 47, "Nonoverlapping panel size")
    return b


def support(name):
    f = CACHE / name
    checked = readj(f / "intake.json")
    require(sha(f / "support.npz") == checked["files"]["support.npz"], "Tissue changed")
    require(
        checked["grid"]["x0"] == checked["grid"]["y0"] == 0 and checked["grid"]["pitch"] == 1,
        "Unexpected grid",
    )
    with np.load(f / "support.npz") as s:
        return s["main"]


def counts(image, step=STEP):
    return by_pixel(image, step, 0).reshape(tuple((k + step - 1) // step for k in image.shape))


def expand(tile, mask):
    return (
        np.repeat(np.repeat(tile, STEP, axis=0), STEP, axis=1)[: mask.shape[0], : mask.shape[1]] & mask
    )


def aggregate(xy, values, points, outer, inner):
    tree = cKDTree(xy)
    out = []
    for start in range(0, len(points), 384):
        p = points[start : start + 384]
        neighbors = tree.query_ball_point(p, outer, return_sorted=True)
        ids = np.concatenate(neighbors).astype(np.int32)
        row = np.repeat(np.arange(len(p), dtype=np.int32), [len(v) for v in neighbors])
        if inner:
            keep = ((xy[ids] - p[row]) ** 2).sum(axis=1) > inner**2
            ids = ids[keep]
            row = row[keep]
        agg = sparse.csr_matrix((np.ones(len(ids), np.int64), (row, ids)), shape=(len(p), len(xy)))
        out.append(agg @ values)
    return np.vstack(out)


def prepare(name):
    b = second()
    out = private(T / name)
    mask = support(name)
    area = counts(mask)
    r, col = np.nonzero(area)
    centers = np.column_stack([col + 0.5, r + 0.5]) * STEP
    x, m, g, _ = load(name)
    ix = m.main.to_numpy()
    x = x[ix]
    xy = m.loc[ix, ["x_um", "y_um"]].to_numpy(dtype=np.float64)
    require(mask[xy[:, 1].astype(int), xy[:, 0].astype(int)].all(), "A centroid was misplaced")
    data = np.column_stack(
        [np.ones(len(xy), np.int64), lib(x, g), top(x, g, A + b + VALIDATION)]
    ).astype("i8")
    fields = {"area": area.astype("i4")}

    def add(key, vec):
        frame = np.zeros_like(area, dtype=vec.dtype)
        frame[r, col] = vec
        fields[key] = frame

    # Mutually exclusive cell counts by square, independent of the smoothing radius.
    ij = np.floor(xy[:, ::-1] / STEP).astype(int).T
    fields["cells"] = np.zeros(area.shape, dtype=np.int32)
    np.add.at(fields["cells"], tuple(ij), 1)
    for j, key in enumerate(["library", *A, *b, *VALIDATION], start=1):
        key = "sum_" + key
        fields[key] = np.zeros_like(fields["cells"])
        np.add.at(fields[key], tuple(ij), data[:, j])
    for kind, (inner, outer) in RINGS.items():
        y = aggregate(xy, data, centers, outer, inner)
        n, mol = y[:, 0], y[:, 1]
        primary = y[:, 2 : 2 + len(A)]
        alternate = y[:, 2 + len(A) : 2 + len(A + b)]
        bmp = y[:, 2 + len(A + b)]
        factor = 1e4 / np.maximum(1, mol)
        scale = (outer**2 - inner**2) / 10000
        ok = (n >= np.ceil(C["min_cells"] * scale)) & (mol >= C["min_counts"] * scale)
        add(kind, primary.sum(axis=1) * factor)
        add(kind + "_ok", ok & ((primary > 0).sum(axis=1) >= C["min_genes"]))
        if kind == "disk":
            add("nc", n)
            add("nm", mol)
            add("minor", (primary.sum(axis=1) - primary.max(axis=1)) * factor)
            add("minor_ok", fields["disk_ok"][r, col])
            add("panel_b", alternate.sum(axis=1) * factor)
            add("panel_b_ok", ok & ((alternate > 0).sum(axis=1) >= C["min_genes"]))
            add("bmp", bmp * factor)
            add("bmp_ok", ok)
    np.savez_compressed(out / "disks.npz", **fields)
    writej(
        out / "windows.json",
        {
            "prep": sha(Path(__file__)),
            "plan": sha(HERE / "plan.json"),
            "data": sha(M / name / "receipt.json"),
            "candidates": sha(LAB / "candidates.tsv"),
            "disk": sha(out / "disks.npz"),
        },
    )
    print(name, len(r), int(area.sum()), int((fields["area"] * fields["disk_ok"]).sum()))


def split(score, mass):
    """Exact weighted Otsu split. Never break ties in expression."""
    require((mass > 0).all() and np.isfinite(score).all(), "Invalid cutoff input")
    u, idx = np.unique(score, return_inverse=True)
    require(len(u) > 1, "Cannot separate a constant field")
    w = np.bincount(idx, weights=mass)
    z = np.cumsum(w * u)
    h = np.cumsum(w)
    # Maximizing sum of class mass times squared class mean is equivalent
    # to minimizing within-class sums of weighted squared residuals.
    val = z[:-1] ** 2 / h[:-1] + (z[-1] - z[:-1]) ** 2 / (h[-1] - h[:-1])
    i = int(np.argmax(val))
    return float((u[i] + u[i + 1]) / 2)


def cutoff(domains, key):
    s = []
    m = []
    for d in domains:
        use = d[key + "_ok"]
        s.append(d[key][use])
        weights = d["area"][use].astype("f8")
        m.append(weights / weights.sum())
    return split(np.concatenate(s), np.concatenate(m))


def clean(candidate, area):
    """Remove small 8-connected islands, fill small enclosed 4-connected gaps."""
    inside = area > 0
    require(not (candidate & ~inside).any(), "Outside tissue")
    lab, n = ndi.label(candidate, np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), weights=area.ravel(), minlength=n + 1)
    large = (lab > 0) & (size[lab] >= C["min_patch_um2"])
    # Exclude holes that include unsupported tissue, borders or larger regions.
    holes = ndi.binary_fill_holes(large) & ~large
    h, k = ndi.label(holes)
    count = np.bincount(h.ravel(), weights=area.ravel(), minlength=k + 1)
    gap = np.bincount(h.ravel(), weights=(~inside).ravel(), minlength=k + 1)
    return large | (holes & (gap[h] == 0) & (count[h] < C["fill_holes_um2"]))


def scores(name):
    f = T / name
    check = readj(f / "windows.json")
    require(
        check["disk"] == sha(f / "disks.npz")
        and check["prep"] == sha(Path(__file__))
        and check["plan"] == sha(HERE / "plan.json"),
        "Rerun disk aggregation",
    )
    with np.load(f / "disks.npz") as q:
        return dict(q)


def depth(d):
    return ndi.distance_transform_edt(np.pad(d, 1))[1:-1, 1:-1] * STEP


def masks(d, thresholds):
    area = d["area"]
    support = area > 0

    def select(key, scale=1, raw=False, cut=None):
        z = d[key + "_ok"] & (d[key] >= (thresholds[key] * scale if cut is None else cut))
        return z if raw else clean(z, area)

    main = select("disk")
    require((support & ~main).any() and main.any(), "No mask contrast")
    other = support & ~main
    ret = {"main": main, "other": other, "whole": support, "raw_mask": select("disk", raw=True)}
    for k, x in zip(["lo80", "lo90", "hi110", "hi120"], [0.8, 0.9, 1.1, 1.2], strict=True):
        ret[k] = select("disk", scale=x)
    for k in ["small", "big", "annulus", "minor", "panel_b", "bmp"]:
        ret[k] = select(k, cut=thresholds.get(k, thresholds["disk"]))
    ret["bmp2"] = select("bmp", cut=2)
    ret["intersection"] = main & ret["panel_b"]
    ret["union"] = main | ret["panel_b"]
    ret["uncertain"] = ret["union"] & ~ret["intersection"]
    inward = depth(main)
    outward = ndi.distance_transform_edt(~main) * STEP
    for distance in [50, 100]:
        ret["inner" + str(distance)] = main & (inward > distance)
        ret["outer" + str(distance)] = support & (outward <= distance)
    ret["trim"] = main & (depth(support) > 100)
    interface = ndi.distance_transform_edt(~other) * STEP
    ret["proximal"] = main & (interface <= 100)
    ret["deeper"] = main & (interface > 100)
    require(set(ret) == set(LABELS) and all(v.dtype == bool for v in ret.values()), "Region definitions")
    return ret


def quantify(mask, fields, key):
    area = fields["area"][mask].sum()
    info = {"area": int(area), "cells": int(fields["cells"][mask].sum())}
    den = fields["sum_library"][mask].sum()
    info["library"] = int(den)
    for g in [*VALIDATION, "positive", "second"]:
        genes = A if g == "positive" else second() if g == "second" else [g]
        n = sum(fields["sum_" + gene][mask].sum() for gene in genes)
        info[g] = n * 1e4 / den if den else np.nan
    size = fields["area"]
    lab, num = ndi.label(mask, np.ones((3, 3)))
    ic = np.bincount(lab.ravel(), weights=size.ravel(), minlength=num + 1)[1:]
    info["pieces"] = num
    info["largest"] = ic.max() if num else 0
    info["share"] = area / size.sum()
    return info


def run():
    private(O)
    both = [scores(n) for n in MAIN]
    thresholds = {k: cutoff(both, k) for k in ["disk", "panel_b", "bmp", "minor"]}
    rows = []
    pins = {}
    for name, d in zip(MAIN, both, strict=True):
        f = private(O / name)
        regions = masks(d, thresholds)
        for key, m in regions.items():
            info = quantify(m, d, key)
            rows.append(dict(sample=name, region=key, **info))
        print(
            name,
            "supported",
            d["area"].sum(),
            "main score",
            np.percentile(d["disk"][d["disk_ok"]], [1, 10, 50, 90, 99]),
        )
        v = d["area"]
        counts = np.histogram(d["disk"][d["disk_ok"]], np.arange(0, 351, 10), weights=v[d["disk_ok"]])[0]
        print("score intervals, 0–350", (counts / 1e6).round(2))
        np.savez_compressed(f / "regions.npz", **regions)
        pins[name] = {"windows": sha(T / name / "windows.json"), "regions": sha(f / "regions.npz")}
    df = pd.DataFrame(rows)
    tsv(df, O / "localization.tsv")
    writej(
        O / "boundary.json",
        {
            "status": "locked",
            "basis": sha(HERE / "plan.json"),
            "localization": sha(O / "localization.tsv"),
            "code": sha(Path(__file__)),
            "inputs": pins,
            "thresholds": thresholds,
            "positive": A,
            "second": second(),
            "labels": LABELS,
            "step": STEP,
        },
    )
    print("RNA thresholds", thresholds)
    print(
        df[
            [
                "sample",
                "region",
                "area",
                "share",
                "pieces",
                "positive",
                "second",
                "Bmp2",
                "Ptprc",
                "Col1a1",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


def read_masks(name):
    entry = readj(O / "boundary.json")
    require(
        entry["status"] == "locked"
        and entry["code"] == sha(Path(__file__))
        and entry["basis"] == sha(HERE / "plan.json"),
        "Outdated domains",
    )
    f = O / name / "regions.npz"
    require(
        entry["inputs"][name]["regions"] == sha(f)
        and entry["inputs"][name]["windows"] == sha(T / name / "windows.json"),
        "Changed masks",
    )
    with np.load(f) as z:
        return dict(z)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare(MAIN[task()])
    else:
        require(sys.argv[1:] == ["freeze"], "Unknown option")
        run()
