"""Align all segmented cells to prior masks and assign marker evidence without forcing a label."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from arborst.common import readj, require, sha, tsv

from ..core import CACHE, OUT, private
from ..tumor.domains import STEP, depth
from ..tumor.matrices import M, O, T
from ..tumor.measure import load_wall
from .base import (
    BASE,
    GROUPS,
    HERE,
    PLAN,
    WORK,
    annotate,
    boundaries,
    cell_masks,
    finish,
    gate_matrix,
    matrix,
    readouts,
    sample,
)


def prepare(name):
    out = private(BASE / name)
    f = private(WORK / name)
    x, meta, g = matrix(name)
    masks, d = boundaries(name)
    require(
        PLAN["gates"]["tumor"]["genes"].split() == readj(O / "boundary.json")["positive"],
        "Unexpected tumor marker gate",
    )
    points = cell_masks(meta, masks)
    info = readj(O / "verification.json")["counts"][name]
    meta["region"] = points["main"]
    meta["depth"] = meta.transcript_counts.astype("i8")
    require(
        meta.region.sum() == info["cells"]
        and d["area"][masks["main"]].sum() == info["area"]
        and np.array_equal(meta.main, points["whole"]),
        "Compartment mismatch",
    )
    print(
        name,
        "n, main tissue, tumor region, mean count per cell",
        len(meta),
        meta.main.sum(),
        meta.region.sum(),
        meta.loc[meta.region, "depth"].mean(),
    )
    lib = meta.depth.to_numpy()
    a, sel = gate_matrix(x, g)
    groups, hits = annotate(a, sel, lib)
    meta["group"] = groups
    for k, passed in hits.items():
        meta["has_" + k] = passed
    for rule in ("loose", "tight", "counts", "panel_b"):
        meta[rule] = annotate(a, sel, lib, rule)[0]
    meta["row"] = np.floor(meta.y_um / STEP).astype(int)
    meta["col"] = np.floor(meta.x_um / STEP).astype(int)
    ij = meta.row.to_numpy(), meta.col.to_numpy()
    meta["edge"] = depth(masks["main"])[ij]
    meta["tissue_edge"] = depth(masks["whole"])[ij]
    meta["score"] = d["disk"][ij]
    meta["no_strip"] = points["no_strip"]
    meta["both"] = points["intersection"]
    meta["inner"] = points["inner100"]
    meta["alternate"] = points["panel_b"]
    ids, sizes, _, _, _, _ = load_wall(name, "base")
    for k, obj in [("wall_um", ids > 0), ("multi_um", sizes[ids] >= 2)]:
        dist = ndi.distance_transform_edt(~obj)
        meta[k] = dist[meta.y_um.to_numpy().astype(int), meta.x_um.to_numpy().astype(int)]
        del dist
    meta.to_parquet(f / "cells.parquet", index=False, compression="zstd")
    tab = []
    for domain in ("whole", "main", "other", "panel_b", "intersection", "inner100", "no_strip"):
        area = int(d["area"][masks[domain]].sum())
        for key in ("group", "loose", "tight", "counts", "panel_b"):
            for label in ["all", *GROUPS]:
                use = points[domain].copy()
                if label != "all":
                    use &= meta[key].to_numpy() == label
                n = int(use.sum())
                tab.append(
                    {
                        "sample": name,
                        "region": domain,
                        "gate": key,
                        "group": label,
                        "n": n,
                        "area_um2": area,
                        "genic": int(lib[use].sum()),
                        "median": np.median(lib[use]) if n else None,
                        "density": n * 1e6 / area,
                        "share": n / points[domain].sum(),
                    }
                )
    frame = pd.DataFrame(tab)
    tsv(frame, out / "counts.tsv")
    print(
        frame.query("region=='main' and gate=='group'")[
            ["group", "n", "genic", "median", "density", "share"]
        ]
        .round(3)
        .to_string(index=False)
    )
    reads, detected = readouts(x, g)
    np.savez_compressed(f / "reads.npz", counts=reads, detected=detected)
    sources = [
        Path(__file__),
        HERE / "plan.json",
        HERE / "base.py",
        HERE.parent / "tumor/matrices.py",
        HERE.parent / "tumor/domains.py",
        HERE.parent / "tumor/measure.py",
        O / "verification.json",
        OUT / "verification.json",
        O / "boundary.json",
        O / "pairs.json",
        O / name / "regions.npz",
        T / name / "bright.npz",
        T / name / "windows.json",
        T / name / "disks.npz",
        OUT / name / "base/receipt.json",
        OUT / name / "base/maps.npz",
        OUT / name / "evidence.json",
        CACHE / name / "intake.json",
        M / name / "receipt.json",
        M / name / "obs.parquet",
        M / name / "rna.npz",
    ]
    finish(
        f / "cells.json",
        [f / "cells.parquet", f / "reads.npz", out / "counts.tsv"],
        sources,
        name=name,
        n=len(meta),
        region=int(meta.region.sum()),
        area=int(info["area"]),
        panel=sha(M / name / "receipt.json"),
    )


if __name__ == "__main__":
    prepare(sample())
