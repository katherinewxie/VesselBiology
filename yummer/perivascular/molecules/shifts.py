"""Translate the sampling grid over the original wall map, preserving outcome support."""

import cv2
import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ...core import SAMPLES, private, task
from . import MARKERS, PLAN, SYMBOLS, TMP, projection
from .analysis import arms, finish, fold, gradient, rate, upstream

SH = PLAN["shift"]


def translations():
    """Integer approximations of equally spaced polar coordinates. Axis order x, y."""
    n = SH["directions"]
    theta = np.arange(n) * 2 * np.pi / n
    result = [(0, 0, 0)]
    for r in SH["radii_um"]:
        xy = np.rint(np.column_stack((np.cos(theta), np.sin(theta))) * r).astype(int)
        require(
            len(np.unique(xy, axis=0)) == n and np.max(np.linalg.norm(xy, axis=1)) < SH["interior_um"],
            "Translation support",
        )
        result.extend((r, x, y) for x, y in xy)
    return np.asarray(result)


def count(region, base, lib, pix, gene):
    """Interior support is fixed across all offsets, including the origin."""
    dist = cv2.distanceTransform(np.pad(region.astype("u1"), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]
    interior = dist >= SH["interior_um"]
    anchor = np.flatnonzero(interior).astype("i4")
    depth = lib[anchor]
    valid = interior.ravel()[pix]
    chosen = pix[valid]
    symbols = gene[valid]
    weights = projection(SYMBOLS)
    offsets = translations()
    w = region.shape[1]
    native = base.ravel()
    vals = []
    for _, dx, dy in offsets:
        step = int(dy * w + dx)
        target = anchor + step
        require(
            np.all(region.ravel()[target]) and (target % w == anchor % w + dx).all(),
            "Translation crossed boundary",
        )
        b = native[target]
        area = np.bincount(b, minlength=6)
        genic = np.bincount(b, weights=depth, minlength=6).astype("i8")
        k = native[chosen + step].astype("i4") * len(SYMBOLS) + symbols
        hits = np.bincount(k, minlength=6 * len(SYMBOLS)).reshape(6, -1)
        vals.append(np.column_stack([area, genic, hits @ weights]))
    vals = np.stack(vals)
    require(np.all(vals.sum(1) == vals[0].sum(0)), "Outcome count changed during shift")
    return offsets, vals


def summarize(name, offsets, vals):
    """Empirical orientation checks at two radii. Never interpret directions as replicates."""
    sides = np.stack([arms(v) for v in vals])
    sizes = sides[0, :, :2]
    results = []
    for r in SH["radii_um"]:
        keep = offsets[:, 0] == r
        tab = {
            "sample": name,
            "radius_um": r,
            "marker": list(MARKERS),
            "directions": int(keep.sum()),
            "interior_area_um2": vals[0, :, 0].sum(),
            "interior_genic": vals[0, :, 1].sum(),
            "near_area_um2": sizes[0, 0],
            "far_area_um2": sizes[1, 0],
            "near_count": sides[0, 0, 2:],
            "far_count": sides[0, 1, 2:],
            "sparse": sides[0, :, 2:].min(axis=0) < 20,
        }
        for label, rates in zip(["fold", "fold_area"], rate(sides), strict=True):
            ratios = fold(rates)
            original, shifts = ratios[0], ratios[keep]
            valid = np.isfinite(original) & np.isfinite(shifts)
            tab[label] = original
            tab[label + "_valid"] = valid.sum(0)
            tab[label + "_min"] = np.nanmin(shifts, axis=0)
            tab[label + "_median"] = np.nanmedian(shifts, axis=0)
            tab[label + "_max"] = np.nanmax(shifts, axis=0)
            tab[label + "_above"] = np.sum(valid & (original > shifts), axis=0)
            tab[label + "_below"] = np.sum(valid & (original < shifts), axis=0)
        results.append(pd.DataFrame(tab))
    return pd.concat(results, ignore_index=True)


def main(name):
    cv2.setNumThreads(2)
    folder = private(TMP / name)
    _, cache = upstream(name, "measure", ["native.npz"])
    with np.load(folder / "native.npz") as z:
        offsets, vals = count(z["main"], z["base"], z["lib"], z["pix"], z["gene"])
    tab = summarize(name, offsets, vals)
    np.savez_compressed(folder / "translated.npz", offsets=offsets, values=vals)
    tsv(tab, folder / "shifts.tsv")
    tsv(gradient(name, "interior", arms(vals[0])), folder / "interior.tsv")
    finish(
        name,
        "shifts",
        ["translated.npz", "shifts.tsv", "interior.tsv"],
        cache,
        area=int(vals[0, :, 0].sum()),
        genic=int(vals[0, :, 1].sum()),
        positions=len(vals),
    )
    print(
        name,
        vals[0, :, 0].sum(),
        vals[0, :, 1].sum(),
        tab[
            tab.marker.isin(
                ["division", "T_core", "IFN", "Cxcl9", "Cxcl10", "Ccl2", "Ccr2", "Igf2bp1", "matrix"]
            )
        ][["marker", "radius_um", "fold", "fold_min", "fold_max", "fold_above", "fold_below"]]
        .round(3)
        .to_string(index=False),
        sep="\n",
    )


if __name__ == "__main__":
    main(SAMPLES[task()])
