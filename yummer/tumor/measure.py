"""Intersect fixed Method A outputs with the RNA territories exactly on the 1 µm grid."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import readj, require, sha, tsv, writej

from ..core import CACHE, CHECKS, CONTEXT, GENES, OUT, ROOT, check, flags, task
from .domains import STEP, counts, expand, read_masks, scores, support
from .matrices import MAIN, O, T

EV = {
    "base": "Method A · 8 µm",
    "gap4": "4 µm gap",
    "gap2": "2 µm gap",
    "strict": "≥3 distinct core markers",
    "immune": "Exclude immune mixtures",
    "held": "Require corroborating RNA",
    "dual": "Require Pecam1 and Cdh5",
    "alternative": "Different positive genes",
}
VARIANTS = list(EV) + [f"thin{i:02d}" for i in range(20)]
FIELDS = {
    "wall_pct": ("wall", 100),
    "direct_pct": ("direct", 100),
    "multi_pct": ("multi_wall", 100),
    "four_pct": ("four_wall", 100),
    "profile_mm2": ("profiles", 1e6),
    "multi_mm2": ("multi", 1e6),
    "four_mm2": ("four", 1e6),
    "cells_mm2": ("cells", 1e6),
    "ec_mm2": ("ec", 1e6),
    "added_pct": ("added", 100),
    "unknown_pct": ("unknown", 100),
    "near50_pct": ("near50", 100),
    "near_multi_pct": ("near_multi", 100),
    "far100_pct": ("far100", 100),
    "average_um": ("distance_sum", 1),
    "contour_mm_mm2": ("contour", 1000),
    "ec_held_mm2": ("ec_held", 1e6),
    "ec_held2_mm2": ("ec_held2", 1e6),
    "elliptic_mm2": ("elongated", 1e6),
}


def totals(t):
    area = t["area"]
    return {k: t[p] * u / area if area > 0 else None for k, (p, u) in FIELDS.items() if p in t}


def place(shape, x, y, values=None):
    xx = np.asarray(x) // STEP
    yy = np.asarray(y) // STEP
    index = yy.astype(int) * shape[1] + xx.astype(int)
    return np.bincount(index, weights=values, minlength=shape[0] * shape[1]).reshape(shape)


def load_wall(name, variant):
    f = (OUT if variant == "base" else CACHE) / name / variant
    rec = readj(f / "receipt.json")
    check(f, rec["files"])
    check(ROOT, rec["code"])
    require(
        rec["inputs"] == sha(CACHE / name / "intake.json")
        and rec["variant"] == variant
        and rec["name"] == name,
        "Variant mismatch",
    )
    frame = pd.read_parquet(f / "profiles.parquet")
    with np.load(f / "maps.npz") as z:
        ids = z["ids"]
        direct = z["raw"]
        unknown = z["unknown"]
    n = frame.n_cells.to_numpy()
    sizes = np.r_[0, n]
    require(
        np.array_equal(frame.local_id, np.arange(1, len(n) + 1)) and ids.max() == len(n),
        "Bad component keys",
    )
    require(np.array_equal(np.bincount(ids.ravel())[1:], frame.area_um2), "Component areas")
    y, x = frame.anchor_y_um.to_numpy().astype(int), frame.anchor_x_um.to_numpy().astype(int)
    require(np.array_equal(ids[y, x], frame.local_id), "Anchor missing")
    return ids, sizes, direct, unknown, frame, f


def base_cells(name, region, shape):
    data = pd.read_parquet(
        CACHE / name / "cells.parquet",
        columns=[
            "main",
            "cell_id",
            "x_um",
            "y_um",
            "area_um2",
            "nucleus_area_um2",
            "transcript_counts",
            *GENES,
        ],
    )
    data = data.loc[data.main].copy().reset_index(drop=True)
    p = pd.read_parquet(OUT / name / "base/calls.parquet")
    d = data.merge(p, how="left", on="cell_id", validate="1:1")
    require(not d.call.isna().any() and len(d) == len(p), "Call join mismatch")
    y = (d.y_um.to_numpy() // STEP).astype(int)
    x = (d.x_um.to_numpy() // STEP).astype(int)
    d["region"] = region[y, x]
    d["iy"] = y
    d["ix"] = x
    d["ec"] = d.call == "blood"
    d["held_sum"] = d[CHECKS["held"]].sum(axis=1)
    d["ec_held"] = d.ec & (d.held_sum >= 1)
    d["ec_held2"] = d.ec & ((d[CHECKS["held"]] > 0).sum(axis=1) >= 2)
    for k in ["immune", "matrix", "cycling"]:
        d[k] = flags(d, CONTEXT[k])

    def tally(w=None):
        return place(shape, d.x_um, d.y_um, w)

    keys = ["ec", "ec_held", "ec_held2", "immune", "matrix", "cycling", "transcript_counts"]
    ss = {k: tally(d[k].to_numpy()).astype("i8") for k in keys}
    ss["cells"] = tally()
    df = d[
        [
            "ix",
            "iy",
            "region",
            "cell_id",
            "area_um2",
            "nucleus_area_um2",
            "transcript_counts",
            *keys[:-1],
        ]
    ]
    df.to_parquet(T / name / "local_cells.parquet", index=False)
    return ss, d


def at_grid(ids, sizes, raw, unknown, p, tissue, extra=False):
    require(ids.shape == tissue.shape and not (ids[~tissue] > 0).any(), "Off-tissue wall")
    wall = ids > 0
    mw = sizes[ids] >= 2
    s = {
        "area": counts(tissue),
        "wall": counts(wall),
        "direct": counts(wall & raw),
        "multi_wall": counts(mw),
        "four_wall": counts(sizes[ids] >= 4),
        "unknown": counts(tissue & unknown),
    }
    s["added"] = s["wall"] - s["direct"]

    def tally(val=None):
        return place(s["area"].shape, p.anchor_x_um, p.anchor_y_um, val)

    s["profiles"] = tally()
    s["multi"] = tally(p.n_cells.to_numpy() >= 2)
    s["four"] = tally(p.n_cells.to_numpy() >= 4)
    s["anchored_area"] = tally(p.area_um2)
    s["sources"] = tally(p.n_cells)
    s["contour"] = tally(p.length_um)
    s["elongated"] = tally((p.n_cells >= 2) & (p.orientation_q >= 0.6))
    if extra:
        for name, pos in [("all", wall), ("multi", mw)]:
            dist = cv2.distanceTransform((~pos).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            if name == "all":
                s["near50"] = counts(tissue & (dist <= 50))
                s["far100"] = counts(tissue & (dist > 100))
                s["distance_sum"] = counts(dist * tissue)
            else:
                s["near_multi"] = counts(tissue & (dist <= 50))
        edge = cv2.distanceTransform(np.pad(tissue.astype("u1"), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
            1:-1, 1:-1
        ]
        s["edge_sum"] = counts(edge)
    for k in list(s):
        if not k.endswith(("_sum", "contour")):
            require((s[k] % 1 == 0).all(), "Inexact component tally")
            s[k] = s[k].astype("i8")
    return s


def quantify(s, m):
    r = {k: v[m].sum() for k, v in s.items()}
    r.update(totals(r))
    r["mean_um2"] = r["anchored_area"] / r["profiles"] if r["profiles"] > 0 else None
    r["mean_cells"] = r["sources"] / r["profiles"] if r["profiles"] > 0 else None
    return r


def run(name, variants, base=False):
    cv2.setNumThreads(2)
    masks = read_masks(name)
    tissue = support(name)
    receipt = {}
    table = []
    if base:
        z = scores(name)
        census, cells = base_cells(name, masks["main"], z["area"].shape)
        require(np.array_equal(census["cells"], z["cells"]), "Duplicated cells")
        main = expand(masks["main"], tissue)
    for variant in variants:
        ids, sizes, raw, u, p, f = load_wall(name, variant)
        receipt[variant] = sha(f / "receipt.json")
        s = at_grid(ids, sizes, raw, u, p, tissue, extra=variant == "base")
        if variant == "base":
            s.update(census)
            require(np.array_equal(s["area"], z["area"]), "Inconsistent area raster")
            require((s["wall"] + s["unknown"] <= s["area"]).all(), "Overlap")
            lab, _n = ndi.label(masks["main"], np.ones((3, 3)))
            ranked = np.argsort(-np.bincount(lab.ravel(), weights=s["area"].ravel())[1:]) + 1
            rgn = {**masks, **{"piece" + str(j + 1): lab == k for j, k in enumerate(ranked)}}
            np.savez_compressed(T / name / "units.npz", **s)
            intersect = np.bincount(ids[main], minlength=len(p) + 1)[1:]
            require((intersect <= p.area_um2).all(), "Overlap exceeds profile")
            anchors = main[p.anchor_y_um.to_numpy().astype(int), p.anchor_x_um.to_numpy().astype(int)]
            require(np.array_equal(np.bincount(ids[tissue])[1:], p.area_um2), "Support loss")
            selected = p[
                [
                    "profile_id",
                    "anchor_x_um",
                    "anchor_y_um",
                    "n_cells",
                    "area_um2",
                    "length_um",
                    "orientation_q",
                    "profile_class",
                ]
            ].copy()
            selected["anchor_inside"] = anchors
            selected["wall_inside_um2"] = intersect
            selected["fraction_inside"] = intersect / p.area_um2
            tsv(selected, O / name / "profile_membership.tsv")
            membership = pd.DataFrame(
                {
                    "cell_id": cells.cell_id,
                    "group": np.where(cells.region, "Tumor-rich territory", "Other or uncertain"),
                }
            )
            original = pd.read_parquet(CACHE / name / "cells.parquet", columns=["cell_id"])
            membership = original.merge(membership, on="cell_id", how="left", validate="1:1").fillna(
                {"group": "Outside main tissue"}
            )
            membership.to_csv(O / name / "territory_groups.csv", index=False)
        else:
            rgn = {
                k: masks[k] for k in ["main", "inner100", "panel_b", "annulus", "intersection", "whole"]
            }
        for key, m in rgn.items():
            result = quantify(s, m)
            if variant == "base":
                inside = m[cells.iy.to_numpy(), cells.ix.to_numpy()]
                c = cells.loc[inside]
                require(len(c) == result["cells"], "Missing inside cells")
                result.update(
                    median_rna=c.transcript_counts.median(),
                    median_cell_um2=c.area_um2.median(),
                    median_nucleus_um2=c.nucleus_area_um2.median(),
                    median_ec_rna=c.loc[c.ec, "transcript_counts"].median(),
                )
                if key == "main":
                    require(
                        result["profiles"] == anchors.sum() and result["wall"] == intersect.sum(),
                        "Component intersection mismatch",
                    )
                    result.update(
                        fully_inside=int((intersect == p.area_um2).sum()),
                        majority=int((2 * intersect >= p.area_um2).sum()),
                        touching=int((intersect > 0).sum()),
                        crossing=int(((intersect > 0) & (intersect < p.area_um2)).sum()),
                    )
            table.append(dict(sample=name, variant=variant, region=key, **result))
        print(name, variant, table[-len(rgn)]["wall_pct"], table[-len(rgn)]["profile_mm2"], flush=True)
        del ids, raw, u
    namebase = "measured" if base else "sensitivity"
    if not base and variants[0].startswith("thin"):
        namebase = variants[0]
    dest = O / name / (namebase + ".tsv")
    tsv(pd.DataFrame(table), dest)
    products = {dest.name: sha(dest)}
    files = {}
    if base:
        for key in ["profile_membership.tsv", "territory_groups.csv"]:
            products[key] = sha(O / name / key)
        for key in ["units.npz", "local_cells.parquet"]:
            files[key] = sha(T / name / key)
    writej(
        dest.with_suffix(".json"),
        {
            "code": sha(Path(__file__)),
            "inputs": receipt,
            "boundary": sha(O / "boundary.json"),
            "exports": products,
            "cache": files,
        },
    )


if __name__ == "__main__":
    i = task()
    if len(sys.argv) == 1:
        run(MAIN[i], ["base"], True)
    elif sys.argv[1] == "stress":
        if i < 2:
            run(MAIN[i], list(EV)[1:])
        else:
            require(2 <= i < 7, "Thinning chunk")
            run(MAIN[0], VARIANTS[len(EV) + (i - 2) * 4 : len(EV) + (i - 1) * 4])
