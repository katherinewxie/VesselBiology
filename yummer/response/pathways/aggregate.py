"""Spatial and cell-type pools for a fixed pathway screen. Never store barcode lists here."""

import os
from pathlib import Path

import numpy as np
from scipy import sparse

from arborst.common import readj, require, sha, writej

from ...core import SAMPLES, task
from ...tumor.matrices import M
from ..base import load_cells, matrix
from .common import BASE, CACHE_DIR, HERE, PARENT, TUMOR, P, check_upstream, directories, relative

# An extra DAPI and gate sensitivity does not affect the primary screen.
EXTRA = ["no_strip", "loose", "tight", "panel_b_gate"]
TILES = 200


def pool_counts(x, selected):
    return np.asarray(x[selected].sum(axis=0, dtype=np.int64)).ravel()


def tile_counts(x, xy):
    """Sum disjoint squares on the native origin. Every omission grid is a union of these."""
    require(all((w % (2 * TILES)) == 0 for w in P["block_um"]), "Incompatible tile size")
    tile, assignment, n = np.unique(
        np.floor(xy / TILES).astype(np.int32), axis=0, return_inverse=True, return_counts=True
    )
    z = sparse.csr_matrix(
        (np.ones(len(xy), dtype=np.int32), (assignment.ravel(), np.arange(len(xy)))),
        shape=(len(tile), len(xy)),
    )
    count = (z @ x).toarray()
    require(
        np.array_equal(count.sum(0), np.asarray(x.sum(axis=0, dtype=np.int64)).ravel()), "Lost counts"
    )
    require(n.sum() == len(xy), "Lost cells")
    return tile * TILES, n, count


def run(name):
    directories()
    locked = check_upstream()
    reference = readj(TUMOR / "reference.json")
    require(reference["inputs"][name] == sha(M / name / "receipt.json"), "Changed aligned matrix")
    x, m, g = matrix(name)
    cells = load_cells(name)
    for k in ("cell_id", "main", "x_um", "y_um", "transcript_counts"):
        require(np.array_equal(m[k], cells[k]), f"Row identity mismatch for {k}")
    depth = cells.depth.to_numpy(dtype=np.int64)
    require(np.array_equal(m.transcript_counts, depth), "Depth mismatch")
    territory = {}
    with np.load(TUMOR / name / "regions.npz", allow_pickle=False) as raw:
        step = readj(TUMOR / "boundary.json")["step"]
        i, j = (np.floor(m[k].to_numpy(dtype=float) / step).astype(int) for k in ("y_um", "x_um"))
        for key, col in zip(
            P["territories"], ["region", "alternate", "both", "inner", "main"], strict=True
        ):
            territory[key] = raw[key][i, j] & m.main.to_numpy()
            require(np.array_equal(territory[key], cells[col]), f"Mismatch in {key}")
    require(territory["main"].sum() == locked["counts"][name]["cells"], "Cell total")
    require(territory["main"].dtype == bool, "Invalid territory flags")
    territory["no_strip"] = cells.no_strip.to_numpy()
    require(not (territory["no_strip"] & ~territory["main"]).any(), "DAPI selection")
    labels = ["group", "loose", "tight", "panel_b"]
    key_main = "main"
    rates = {}
    info = {}
    groups = cells.group.to_numpy()
    for group in P["strata"]:
        tag = group + "_"
        filt = np.ones(len(m), bool) if group == "bulk" else groups == group
        key_cells = {}
        for key, mask in territory.items():
            key_cells[key] = mask & filt
        for gate, key in zip(labels[1:], EXTRA[1:], strict=True):
            gate_group = np.ones(len(m), bool) if group == "bulk" else cells[gate].to_numpy() == group
            key_cells[key] = territory["main"] & gate_group
        sizes = {}
        for key, use in key_cells.items():
            abundance = pool_counts(x, use)
            require(abundance.sum() == depth[use].sum() and abundance.sum() > 0, "Invalid pool")
            rates[tag + key] = abundance
            sizes[key] = {"cells": int(use.sum()), "genic": int(abundance.sum())}
        idx = key_cells[key_main]
        ok = idx & (depth > 0)
        info[group] = {"domains": sizes, "nonempty": int(ok.sum())}
        freq = np.asarray(x.T @ (np.where(ok, 1.0, 0.0) / np.maximum(1, depth))).ravel() * 1e4 / ok.sum()
        require(np.isclose(freq.sum(), 1e4), "Equal-cell denominator")
        rates[tag + "equal"] = freq
        xy = cells.loc[idx, ["x_um", "y_um"]].to_numpy(dtype=float)
        tile, n, count = tile_counts(x[idx], xy)
        rates[tag + "tile"] = tile
        rates[tag + "tile_n"] = n
        rates[tag + "counts"] = count
        print(name, group, sizes["main"], len(tile), flush=True)
    dest = CACHE_DIR / (name + ".npz")
    np.savez_compressed(dest, genes=g.to_numpy(dtype=str), **rates)
    inputs = [
        Path(__file__),
        HERE / "plan.json",
        HERE / "common.py",
        PARENT,
        TUMOR / "verification.json",
        TUMOR / "boundary.json",
        TUMOR / name / "regions.npz",
        M / name / "receipt.json",
        BASE / name / "cells.parquet",
        BASE / name / "cells.json",
    ]
    writej(
        CACHE_DIR / (name + ".json"),
        {
            "sample": name,
            "pools": info,
            "job": os.getenv("SLURM_JOB_ID", "cpu"),
            "inputs": relative(inputs),
            "array": sha(dest),
        },
    )


if __name__ == "__main__":
    run(SAMPLES[task()])
