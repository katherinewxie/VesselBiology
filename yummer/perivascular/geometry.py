"""Measure exact supported area and centroid distances around the archived blood profiles."""

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from arborst.common import require, tsv

from ..core import CACHE, OUT
from ..tumor.domains import expand, read_masks, support
from ..tumor.measure import load_wall
from .base import BANDS, HERE, REGIONS, RESULTS, VARIANTS, WORK, bands, cells, fields, sample, save


def tiles(a, width=4):
    h, w = a.shape
    return np.pad(a, ((0, (-h) % width), (0, (-w) % width))).reshape(
        (h + width - 1) // width, width, (w + width - 1) // width, width
    )


def preview(tissue, region, ids, sizes, dist):
    # Every 4 x 4 µm display bin is classified by its closest supported tumor pixel.
    code = np.where(tissue, 1, 0).astype("u1")
    code[region] = (5 - bands(dist[region])).astype("u1")
    use = region & (ids > 0)
    code[use] = np.where(sizes[ids[use]] >= 2, 7, 6)
    return tiles(code).max(axis=(1, 3))


def by_band(group, y, nb):
    both = np.bincount(group * 4 + y, minlength=4 * nb)
    require(both.sum() == len(group) and len(both) == 4 * nb, "Bad area totals")
    return both.reshape(nb, 4)


def geometry(name):
    cv2.setNumThreads(1)
    c = cells(name)
    where = (c.y_um.to_numpy(int), c.x_um.to_numpy(int))
    out, work = RESULTS / name, WORK / name
    tissue = support(name)
    masks = read_masks(name)
    regions = {k: expand(masks[k], tissue) for k in REGIONS}
    use = regions["main"]
    require(np.array_equal(use[where], c.region), "Cell and area masks differ")
    base, sizes, raw, _unknown, frame, _ = load_wall(name, "base")
    f = OUT / "tumor" / name / "measured.tsv"
    totals = pd.read_csv(f, sep="\t").query("region=='main' and variant=='base'").iloc[0]
    require(
        totals.area == use.sum()
        and totals.wall == (use & (base > 0)).sum()
        and (use & raw & (base > 0)).sum() == totals.direct,
        "Baseline geometry",
    )
    print(name, "area", use.sum(), "wall", totals.wall)
    cached = [
        CACHE / name / "support.npz",
        OUT / name / "base/calls.parquet",
        OUT / name / "base/maps.npz",
        OUT / name / "base/profiles.parquet",
        OUT / "tumor" / name / "regions.npz",
    ]
    sources = [
        HERE.parent / "tumor/measure.py",
        HERE.parent / "tumor/domains.py",
        HERE.parent / "response/base.py",
        HERE.parent / "response/location.py",
        OUT / "tumor/verification.json",
        OUT / name / "base/receipt.json",
        f,
    ]
    distances = {}
    rows = []
    previews = work / "native.npz"
    distances_file = work / "distance.npz"
    for variant in VARIANTS:
        if variant == "base":
            wall = base > 0
        elif variant == "direct":
            wall = (base > 0) & raw
        elif variant in ("multi", "four"):
            wall = sizes[base] >= (2 if variant == "multi" else 4)
        elif variant == "clip":
            wall = (base > 0) & use
        else:
            lab, _, _, _, _, src = load_wall(name, variant)
            wall = lab > 0
            cached.extend([src / "receipt.json", src / "maps.npz", src / "profiles.parquet"])
            del lab
        require(wall.dtype == bool and wall.any() and wall.shape == use.shape, "Wall inputs")
        if variant == "base":
            d, ix = ndi.distance_transform_edt(~wall, return_indices=True)
            closest = base[tuple(ix)]
            del ix
            require(np.all(closest > 0) and np.array_equal(d[where], c.wall_um), "Baseline distances")
            distances["id"] = closest[where].copy()
            # Integer bins for tissue, exact distances for all cells and native geometry tests.
            y, x = np.where(use)
            loc = fields(x, y)
            tag = bands(d[use])
            labels = np.unique(loc)
            nfield = by_band(np.searchsorted(labels, loc), tag, len(labels))
            a = pd.DataFrame(nfield, columns=BANDS)
            a.insert(0, "field", labels)
            tsv(a, out / "fields.tsv")
            per = by_band(closest[use].astype("i8") - 1, tag, len(frame))
            require(np.array_equal(nfield.sum(0), per.sum(0)), "Area assignment")
            np.savez_compressed(previews, profile_area=per, display=preview(tissue, use, base, sizes, d))
            tree = cKDTree(np.argwhere(wall))
            exact = tree.query(np.column_stack(where))[0]
            require(np.array_equal(exact, d[where]), "Independent nearest-pixel failure")
            del loc, tag, x, y, closest, tree
        elif variant == "multi":
            d = ndi.distance_transform_edt(~wall)
            require(np.array_equal(d[where], c.multi_um), "Multicell distances")
        else:
            d = cv2.distanceTransform((~wall).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Distances on this lattice have integral squares. Recover exact thresholds from floats.
        cell_d = np.sqrt(np.rint(d[where].astype("f8") ** 2))
        require(np.max(np.abs(cell_d - d[where])) < 0.002, "Unexpected distance precision")
        distances[variant] = cell_d
        for key, region in regions.items() if variant == "base" else [("main", use)]:
            pix = d[region].astype("f8")
            a = np.bincount(bands(np.sqrt(np.rint(pix**2))), minlength=4)
            require(a.sum() == region.sum(), "Area accounting")
            if variant == "base" and key == "main":
                require(
                    np.array_equal(a, per.sum(0))
                    and totals.near50 == sum(a[:2])
                    and totals.far100 == a[3],
                    "Older region readouts",
                )
            if variant == "multi":
                require(totals.near_multi == sum(a[:2]), "Older multicell area")
            for i, k in enumerate(BANDS):
                rows.append(
                    {
                        "variant": variant,
                        "region": key,
                        "band": k,
                        "area_um2": a[i],
                        "fraction": a[i] / a.sum(),
                        "cells": np.sum(region[where] & (bands(cell_d) == i)),
                    }
                )
        print(name, variant, "area", a)
        del d, wall, pix
    tsv(pd.DataFrame(rows), out / "areas.tsv")
    np.savez_compressed(distances_file, **distances)
    save(
        "geometry",
        [out / "areas.tsv", out / "fields.tsv"],
        sources,
        name,
        [previews, distances_file, *cached],
        cells=len(c),
        profiles=len(frame),
        tumor=int(use.sum()),
        checks=[
            "archived tissue fractions",
            "cell k-d tree against distance transform",
            "profile and field sums",
        ],
    )


if __name__ == "__main__":
    geometry(sample())
