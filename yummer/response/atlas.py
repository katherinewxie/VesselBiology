"""Make disclosure-limited 50 µm grids from cell assignments and supported tissue."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from .base import BASE, HERE, WORK, boundaries, columns, finish, previous, sample
from .robust import KEYS, prepare

MARKERS = [
    "division",
    "IFN",
    "Mki67",
    "Igf2bp1",
    "Ccl2",
    "Ccl7",
    "synthesis",
    "glycolysis_hypoxia",
    "Cd274",
    "Axl",
    "Ngf",
]
ALL = ["T_core", "cytotoxic", "CD8", "myeloid", "Ccr2", "Arg1", "Mmp12", "chemo_T"]
RESOLUTION = 50


def merge(area):
    """Sum 25 µm coverage squares without treating edge bins as complete."""
    a = np.pad(area, [(0, k % 2) for k in area.shape])
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).sum(axis=(1, 3))


def run(name):
    previous(WORK / name / "expression.json")
    c, y, seen, sel, area, x, g = prepare(name)
    _, d = boundaries(name)
    whole = merge(d["area"])
    inside = merge(area)
    rows, cols = np.where(whole > 0)
    out = pd.DataFrame(
        {"row": rows, "col": cols, "tissue": whole[rows, cols], "region": inside[rows, cols]}
    )
    grid = c.row.to_numpy() // 2 * whole.shape[1] + c.col.to_numpy() // 2

    def place(z):
        a = np.bincount(grid, weights=z, minlength=whole.size).reshape(whole.shape)
        require(a.sum() == np.sum(z) == a[rows, cols].sum(), "Misplaced contribution")
        return a[rows, cols].astype("i8")

    r = c.region.to_numpy()
    tumor = r & sel["tumor"]
    lib = c.depth.to_numpy()
    genes = {k: y[:, j] for j, k in enumerate(KEYS)}
    genes["Igf2bp1"] = x[:, columns(g, ["Igf2bp1"])].toarray().ravel()
    out["cells"] = place(r)
    out["genic"] = place(r * lib)
    out["tumor"] = place(tumor)
    out["tumor_genic"] = place(tumor * lib)
    out["T"] = place(r & sel["has_T"])
    out["CCR2"] = place(r & sel["myeloid"] & (genes["Ccr2"] > 0))
    for key in MARKERS:
        out[key] = place(tumor * genes[key])
    for key in ALL:
        out[key] = place(r * genes[key])
    for key in ("division", "IFN"):
        out[key + "_positive"] = place(tumor & (genes[key] >= 3) & (seen[:, KEYS.index(key)] >= 2))
    require(
        (out.tissue >= out.region).all()
        and (out.tissue <= RESOLUTION**2).all()
        and out.loc[out.region == 0, "cells"].sum() == 0
        and (out.cells >= out.tumor).all(),
        "Invalid grid",
    )
    outpath = BASE / name / "atlas.tsv"
    tsv(out, outpath)
    print(name, len(out), out[["row", "col"]].max().to_dict(), out.sum().to_dict())
    finish(
        WORK / name / "atlas.json",
        [outpath],
        [
            Path(__file__),
            HERE / "base.py",
            HERE / "robust.py",
            HERE / "expression.py",
            WORK / name / "cells.json",
            WORK / name / "expression.json",
        ],
        rows=len(out),
        pitch=RESOLUTION,
    )


if __name__ == "__main__":
    run(sample())
