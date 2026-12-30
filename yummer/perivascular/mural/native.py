"""Exact adjacent sides between vendor segments of anchored blood profiles and eligible cells."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, sha, tsv, writej

from ...core import CACHE, OUT, SAMPLES, raw
from ...native import blocks
from ...response.base import finish, previous, sample
from ...tumor.measure import load_wall
from .base import HERE, SAVE, WORK, depth_strata, field, stage
from .profiles import TESTED, expected

MIN_SIDES = (1, 5, 15)


def boundaries(chunks, shape, profile):
    """Return label areas and aggregated profile-neighbor side counts in a complete tiling."""
    n = len(profile)
    size = np.zeros(n, dtype=np.int64)
    edges = []
    above = {}
    right = None
    row, col = 0, 0

    def pair(a, b):
        hits = a != b
        first, second = a[hits], b[hits]
        for left, other in [(first, second), (second, first)]:
            rows = profile[left]
            sel = (rows >= 0) & (profile[other] < 0) & (other > 0)
            if sel.any():
                edges.append(rows[sel].astype("i8") * n + other[sel].astype("i8"))

    for y, x, image in chunks:
        require((y, x) == (row, col) and image.max() < n, "Invalid order or missing native chunk")
        size += np.bincount(image.ravel(), minlength=n)
        pair(image[:-1], image[1:])
        pair(image[:, :-1], image[:, 1:])
        if y:
            pair(above[x], image[0])
        if x:
            pair(right, image[:, 0])
        above[x] = image[-1].copy()
        right = image[:, -1].copy()
        col += image.shape[1]
        if col == shape[1]:
            row += image.shape[0]
            col = 0
    require(row == shape[0] and col == 0 and size.sum() == np.prod(shape), "Native image incomplete")
    values, counts = np.unique(
        np.concatenate(edges) if edges else np.zeros(0, dtype="i8"), return_counts=True
    )
    return size, values // n, values % n, counts


def read_archive(name, c, p):
    folder = CACHE / name
    path = raw(name)[0] / "cells.zarr.zip"
    prior = readj(OUT / name / "evidence.json")["native"]
    meta = readj(folder / "intake.json")
    pitch = meta["experiment"]["pixel_size"]
    require(
        sha(path) == prior["segmentation_sha256"] and prior["input"] == sha(folder / "intake.json"),
        "Vendor mask changed",
    )
    _, _, _, _, profiles, _ = load_wall(name, "base")
    frame = profiles.set_index("profile_id").loc[p.profile_id].reset_index()
    require(np.array_equal(frame.n_cells, p.n_cells), "Inconsistent profile members")
    n = len(c)
    lut = np.full(n + 1, -1, dtype=int)
    with ZipFile(path) as store:
        spec = json.loads(store.read("masks/1/.zarray"))
        _, _, transform = next(blocks(store, "masks/homogeneous_transform"))
        require(
            spec["shape"] == meta["image_shape"]
            and np.allclose(transform, np.diag([1 / pitch, 1 / pitch, 1, 1])),
            "Native registration",
        )
        key = np.zeros((n, 2), np.uint32)
        for y, x, vals in blocks(store, "cell_id"):
            key[y : y + vals.shape[0], x : x + vals.shape[1]] = vals
        ids = pd.Index(
            ["".join(chr(97 + int(v, 16)) for v in f"{a:08x}") + f"-{suffix}" for a, suffix in key]
        )
        order = pd.Index(c.cell_id).get_indexer(ids)
        require(ids.is_unique and order.min() >= 0 and len(ids) == len(c), "Cell correspondence")
        labels = c.iloc[order].reset_index(drop=True)
        source = frame.source_cell_ids.explode()
        members = ids.get_indexer(source)
        require(
            source.is_unique
            and members.min() >= 0
            and labels.blood.to_numpy()[members].all()
            and np.array_equal(np.bincount(source.index), p.n_cells),
            "Source-cell reuse",
        )
        lut[members + 1] = source.index
        areas, rows, neighbors, sides = boundaries(blocks(store, "masks/1"), spec["shape"], lut)
    mismatch = np.abs(areas[1:] * pitch**2 - labels.area_um2.to_numpy())
    require(mismatch.max() < 0.001, "Cell labeling drift")
    eligible = (labels.eligible & labels.region).to_numpy()
    use = eligible[neighbors - 1]
    compact = np.cumsum(eligible) - 1
    adj = sparse.csr_matrix(
        (sides[use], (rows[use], compact[neighbors[use] - 1])), shape=(len(p), int(eligible.sum()))
    )
    return (
        labels[eligible].reset_index(drop=True),
        adj,
        {
            "pixel_pitch_um": pitch,
            "cells": n,
            "max_area_error_um2": mismatch.max(),
            "mask_sha256": prior["segmentation_sha256"],
            "sides": int(adj.sum()),
            "links": int(adj.nnz),
        },
    )


def run(name):
    scratch = WORK / name
    out = SAVE / name
    previous(scratch / "profile.json")
    previous(WORK / "matched.json")
    c, _ = stage(name)
    p = pd.read_parquet(scratch / "profiles.parquet")
    p = p[(p.radius_um == 10) & ~p.exclusive].reset_index(drop=True)
    cells, adj, meta = read_archive(name, c, p)
    paired = pd.read_csv(WORK / "pairs.tsv", sep="\t")
    col = "s_profile" if SAMPLES.index(name) == 0 else "r_profile"
    paired = paired[(paired.radius_um == 10) & (paired.design == "neighborhood")][col]
    multi = p.n_cells.to_numpy() >= 2
    subsets = {
        "all": np.ones(len(p), bool),
        "one": ~multi,
        "two_three": multi & (p.n_cells.to_numpy() < 4),
        "multi": multi,
        "four": p.n_cells.to_numpy() >= 4,
        "matched_multi": multi & p.profile_id.isin(paired).to_numpy(),
    }
    values = cells[TESTED].to_numpy(dtype=np.int64)
    strata = field(cells, 400) * 100 + depth_strata(cells.depth.to_numpy())
    rows = []
    audit = p[["profile_id", "n_cells", "anchor_x_um", "anchor_y_um"]].copy()
    for cut in MIN_SIDES:
        rel = (adj >= cut).astype("i8")
        counts = rel @ values
        any_neighbor = np.asarray(rel.sum(1)).ravel() > 0
        probs = expected(rel, values, strata)
        for j, label in enumerate(TESTED):
            active = counts[:, j] > 0
            centroid = p[label].to_numpy() > 0
            audit[f"n{cut}_" + label] = counts[:, j]
            for subset, keep in subsets.items():
                rows.append(
                    {
                        "sample": name,
                        "group": label,
                        "subset": subset,
                        "min_sides": cut,
                        "profiles": int(keep.sum()),
                        "eligible_profiles": int((any_neighbor & keep).sum()),
                        "supported": int((active & keep).sum()),
                        "pct": 100 * active[keep].mean(),
                        "expected_pct": 100 * probs[keep, j].mean(),
                        "links": int(counts[keep, j].sum()),
                        "centroid": int((centroid & keep).sum()),
                        "both": int((centroid & active & keep).sum()),
                    }
                )
    frame = pd.DataFrame(rows)
    tsv(frame, out / "native.tsv")
    writej(out / "native.json", meta)
    audit.to_parquet(scratch / "native.parquet", index=False)
    finish(
        scratch / "native.json",
        [out / "native.tsv", out / "native.json", scratch / "native.parquet"],
        [
            HERE / "native.py",
            HERE / "native_plan.json",
            HERE / "base.py",
            HERE / "profiles.py",
            HERE / "plan.json",
            HERE.parent.parent / "native.py",
            scratch / "profile.json",
            scratch / "measured.json",
            WORK / "matched.json",
            WORK / "pairs.tsv",
            OUT / name / "evidence.json",
            CACHE / name / "intake.json",
        ],
        name=name,
    )
    print(name, meta)
    print(
        frame.query(
            "group in ('mural','channel','contractile','fibro') and subset in ('multi','matched_multi') and min_sides==5"
        )
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(sample())
