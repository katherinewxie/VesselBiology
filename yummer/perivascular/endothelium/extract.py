"""Replay blood annotations, profile source identity and nearby non-EC counts."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from arborst.common import readj, require, sha, writej

from ...alternative import alternative
from ...core import CACHE, CHECKS, OUT, ROOT, SAMPLES, calls, check, task
from ...response.base import BASE, GATES
from .common import PROGRAMS, STATE, WORKDIR, P, mkdir, signed, source


def membership(p, ids, base):
    require(p.profile_id.is_unique and (p.n_cells >= 1).all(), "Profile keys")
    require(p.source_cell_ids.map(len).eq(p.n_cells).all(), "Member count")
    rows = p[["source_cell_ids", "n_cells"]].explode("source_cell_ids")
    ix = ids.get_indexer(rows.source_cell_ids)
    require(min(ix) >= 0 and base[ix].all() and len(np.unique(ix)) == len(ix), "Source membership")
    n = np.zeros(len(base), dtype=np.int32)
    n[ix] = rows.n_cells.to_numpy()
    return n


def background(c, keep, q, x):
    points = c[["x_um", "y_um"]].to_numpy()
    ix = np.flatnonzero(keep)
    require(not (keep & q).any() and keep.any(), "Neighbor overlap")
    rows = cKDTree(points[q]).sparse_distance_matrix(
        cKDTree(points[keep]), P["neighbor_um"], output_type="coo_matrix"
    )
    mat = sparse.csr_matrix(
        (np.ones(len(rows.data), dtype=np.int32), (rows.row, ix[rows.col])), shape=(q.sum(), len(c))
    )
    n = np.asarray(mat.sum(1)).ravel()
    totals = (mat @ x).toarray()
    require(np.array_equal(totals.sum(1), mat @ c.depth.to_numpy()), "Neighbor counts")
    return totals, n


def run(name):
    mkdir()
    x, c, g, z, base, files = source(name)
    files.extend([Path(__file__), ROOT / "yummer/alternative.py"])
    ids = pd.Index(c.cell_id)
    d = CACHE / name / "alternative"
    rec = readj(d / "diagnostic.json")
    check(d, rec["files"])
    check(ROOT, rec["code"])
    check(d, readj(d / "receipt.json")["files"])
    files.extend([d / k for k in ["calls.parquet", "receipt.json", "diagnostic.json"]])
    alt = c.main.to_numpy() & (alternative(z) == "blood")
    old = pd.read_parquet(d / "calls.parquet").set_index("cell_id")
    require(
        old.index.is_unique and len(old) == c.main.sum() and old.index.isin(ids[c.main]).all(),
        "Alternate identity",
    )
    require(np.array_equal(alt, old.call.reindex(ids).eq("blood").to_numpy()), "Alternate mismatch")
    size = membership(pd.read_parquet(OUT / name / "base/profiles.parquet"), ids, base)
    evidence = readj(OUT / name / "evidence.json")
    require(evidence["membership"]["unique_sources"] == int((size > 0).sum()), "Member support mismatch")
    region = c.region.to_numpy()
    primary = region & base
    pure = c.group.eq("endothelial").to_numpy()
    keep = base | (region & (alt | pure))
    held = (z[CHECKS["held"]] > 0).sum(axis=1).to_numpy()
    other = c[["has_" + k for k in GATES if k != "endothelial"]].any(axis=1).to_numpy()
    immune = (z[CHECKS["immune_mix"]].sum(axis=1) > 0).to_numpy()
    stringent = primary & (held >= 2) & ~other & ~immune
    f = {
        "base": primary,
        "strict": primary & (calls(z, "strict") == "blood"),
        "dual": primary & (calls(z, "dual") == "blood"),
        "held": primary & (calls(z, "held") == "blood"),
        "held2": primary & (held >= 2),
        "multi": primary & (size >= 2),
        "four": primary & (size >= 4),
        "single": primary & (size == 1),
        "disjoint": region & alt,
        "shared": primary & alt,
        "exclusive": region & pure,
        "exclusive_base": primary & pure,
        "no_other": primary & ~other,
        "no_immune": primary & ~immune,
        "clean": stringent,
        "clean_multi": stringent & (size >= 2),
    }
    for key in ["alternate", "both", "inner", "no_strip", "main"]:
        f[key] = base & c[key].to_numpy()
    require(
        all(q.dtype == bool and q.sum() > 0 and not (q & ~keep).any() for q in f.values()),
        "Invalid filters",
    )
    ix = g.get_indexer(sorted(STATE))
    bg = c.depth.to_numpy() - np.asarray(x[:, ix].sum(1)).ravel()
    require(min(bg) >= 0, "Background yield")
    tab = (
        c.loc[keep, ["x_um", "y_um", "area_um2", "depth", "edge", "tissue_edge", "region", "group"]]
        .copy()
        .reset_index(drop=True)
    )
    tab["background"] = bg[keep]
    tab["size"] = size[keep]
    tab["index"] = np.flatnonzero(keep)
    for k, v in f.items():
        tab["is_" + k] = v[keep]
    counts = x[keep].toarray()
    neighbors, n = background(c, region & ~base & ~alt & ~c.has_endothelial.to_numpy(), primary, x)
    region_total = np.asarray(x[region].sum(axis=0, dtype=np.int64)).ravel()
    paths = [WORKDIR / f"{name}.parquet", WORKDIR / f"{name}.npz"]
    tab.to_parquet(paths[0], index=False, compression="zstd")
    np.savez_compressed(
        paths[1],
        counts=counts,
        neighbors=neighbors,
        n=n,
        genes=g.to_numpy(dtype=str),
        tissue=region_total,
    )
    parent = BASE / name / "genes.tsv"
    require(
        sha(parent) == readj(BASE / "verification.json")["files"][str(parent.relative_to(ROOT))],
        "Expression snapshot",
    )
    frame = pd.read_csv(parent, sep="\t").set_index(["group", "gene"])
    require(
        np.array_equal(frame.loc["all"].loc[g, "count"], region_total)
        and np.array_equal(frame.loc["endothelial"].loc[g, "count"], counts[tab.is_exclusive].sum(0)),
        "Expression replay",
    )
    files.append(parent)
    stats = {k: int(v.sum()) for k, v in f.items()}
    print(name, stats, flush=True)
    for k, members in PROGRAMS.items():
        cols = g.get_indexer(members)
        print(
            k,
            [
                round(1e4 * counts[tab["is_" + l]][:, cols].sum() / counts[tab["is_" + l]].sum(), 2)
                for l in ("base", "disjoint", "clean", "multi")
            ],
        )
    writej(
        WORKDIR / f"{name}.json",
        {
            "name": name,
            "cells": stats,
            "inputs": signed(files),
            "files": signed(paths),
            "job": os.environ["SLURM_JOB_ID"],
        },
    )


if __name__ == "__main__":
    run(SAMPLES[task()])
