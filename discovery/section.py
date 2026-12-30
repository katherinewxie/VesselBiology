"""Compute per-section private summaries for the exploratory discovery family."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from arborst.common import hash_files, require, verify
from biology import geometry
from refinement import records

from . import contrasts, core, focal, space

OUTPUT = core.CACHE / "effects"
RADIAL_MODES = (
    "base",
    "fine",
    "coarse",
    "shift",
    "gap",
    "near10",
    "near40",
    "epithelial",
    "deep",
    "capture",
    "supported",
    "multiple",
    "seed",
    "same",
    "concordant",
    "ccl_two",
)
TYPE_MODES = (
    "base",
    "fine",
    "coarse",
    "gap",
    "near20",
    "far",
    "size",
    "capture",
    "unique",
    "multiple",
    "sele",
    "same_type",
    "same_n",
)
CCL_MODES = ("base", "r20", "r40", "atlas", "both", "noimmune", "two", "rna", "exact", "gap")
COUNTS = (
    "matched",
    "pool",
    "immune",
    "t_cell",
    "fibroblast",
    "frc",
    "dendritic",
    "macrophage",
    "mast",
    "pericyte",
    "rna_t",
    "rna_fibroblast",
    "ccl",
)


def sources():
    return hash_files(
        [
            *(
                Path("discovery") / (k + ".py")
                for k in ("space", "labels", "core", "contrasts", "stats", "focal", "section")
            ),
            space.LOCK,
            Path("biology/stats_h20.py"),
            Path("biology/geometry.py"),
            Path("biology/allocation.py"),
            Path("discovery/plan.json"),
        ]
    )


def bands(t, sh):
    out = {}
    for shell in geometry.SHELLS:
        s = sh.loc[sh.shell.eq(shell)]
        a = t[t.shell.eq(shell)]
        out[shell] = {
            "area": float(s.area_um2.sum()),
            "original": int(s.n_cells.sum()),
            "cells": len(a),
            **{k: int(a[k].sum()) for k in COUNTS},
            "rna_f_ccl": int((a.rna_fibroblast & a.ccl).sum()),
            "both_f": int((a.rna_fibroblast & a.fibroblast).sum()),
            "both_f_ccl": int((a.rna_fibroblast & a.fibroblast & a.ccl).sum()),
            "atlas_f_ccl": int((a.fibroblast & a.ccl).sum()),
            "f3_ccl": int((a.frc & a.ccl).sum()),
        }
    return out


def run(index):
    start = time.monotonic()
    code = sources()
    row = core.roster()[index]
    t, p, sh, variants, files = core.load(row, True)
    desc = {
        "profiles": len(p),
        "typed_ve3": int(p.type.eq(3).sum()),
        "typed_ve4": int(p.type.eq(4).sum()),
        "with_src": int(p.n_src.gt(0).sum()),
        "single": int(p.n_src.eq(1).sum()),
        "unique": int(p.unique_src.eq(p.n_src).sum()),
        "with_atlas_ve": int(p.n_ve.gt(0).sum()),
        "adhesion": int(p.adhesion.gt(0).sum()),
        "join6": int(p.join6.nunique()),
        "join12": int(p.join12.nunique()),
        "t": int(t.t_cell.sum()),
        "frc": int(t.frc.sum()),
        "rna_t": int(t.rna_t.sum()),
    }
    print("Geometry and annotation", index, desc, flush=True)
    results = {}

    def append(mode, block):
        for k, val in block.items():
            require(mode not in results.setdefault(k, {}), "Duplicate sensitivity")
            results[k][mode] = val

    for mode in RADIAL_MODES:
        append(mode, contrasts.radial(t, mode))
    for k, tab in variants.items():
        append(k, contrasts.radial(tab))
    for mode in TYPE_MODES:
        append(mode, contrasts.typology(t, mode))
    for mode in CCL_MODES:
        append(mode, contrasts.stroma(t, mode))
    print("Composition and stromal comparisons complete", flush=True)
    for j, mode in enumerate(focal.SETTINGS):
        for h, target in enumerate(("t_immune", "immune_if")):
            n = core.PLAN["permutations"] if mode == "base" else 1999
            record = focal.measure(t, p, target, mode, n, [core.PLAN["seed"], index, j, h])
            append(mode, {"focal_" + target: record})
    require(
        {k for k in results if not k.startswith("check_")} == set(core.FAMILY)
        and all("base" in r for r in results.values()),
        "Incomplete exploratory family",
    )
    verify(code)
    verify(files)
    records.seal(
        OUTPUT / f"{index:02d}.json",
        {
            "index": index,
            "data": files,
            "code": code,
            "desc": desc,
            "bands": bands(t, sh),
            "results": results,
            **records.usage(start),
        },
    )
    print("Completed", index, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    run(records.job_index(parser.parse_args().index, 20))
