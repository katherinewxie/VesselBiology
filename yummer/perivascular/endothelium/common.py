"""Local input contracts and shared evidence checks."""

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha

from ...core import CACHE, CHECKS, GENES, OUT, ROOT, RULE, calls, check, private
from ...response.base import PLAN, WORK, load_cells, matrix
from ...tumor.matrices import O

HERE = Path(__file__).resolve().parent
DEST = OUT / "perivascular/endothelium"
WORKDIR = CACHE / "perivascular/endothelium"
P = readj(HERE / "plan.json")
PROGRAMS = {k: v.split() for k, v in P["programs"].items()}
DIAG = {k: v.split() for k, v in P["diagnostics"].items()}
STATE = set(P["individual"].split()).union(*PROGRAMS.values())
MARKERS = {**PROGRAMS, **DIAG, **{g: [g] for g in sorted(STATE.union(*DIAG.values()))}}
EXCLUDED = set().union(
    *(RULE[k] for k in ["core", "blood", "exclude"]),
    *CHECKS.values(),
    *(g["genes"].split() for g in PLAN["gates"].values()),
    *(v for k, v in DIAG.items() if k != "old_sprouting"),
)


def mkdir():
    private(DEST)
    private(WORKDIR)


def exclude():
    b = readj(O / "boundary.json")
    return EXCLUDED.union(b["positive"], b["second"])


def signed(files):
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def source(name):
    x, m, g = matrix(name)
    c = load_cells(name)
    for k in ["cell_id", "main", "x_um", "y_um", "transcript_counts", "area_um2"]:
        require(np.array_equal(m[k], c[k]), f"Cell order mismatch {k}")
    require(np.array_equal(c.depth, m.transcript_counts), "Count mismatch")
    require(
        c.region.dtype == bool and c.main.dtype == bool and not (c.region & ~c.main).any(),
        "Mask failure",
    )
    require(
        c.region.sum() == readj(O / "verification.json")["counts"][name]["cells"], "Tumor mask count"
    )
    require(not (set(P["missing"].split()) & set(g)) and set(g) >= STATE | set(GENES), "Panel differs")
    require(not (STATE & exclude()), "Circular state readout")
    require(all(len(a) == len(set(a)) for a in MARKERS.values()), "Duplicate marker")
    ids = pd.Index(c.cell_id)
    ix = g.get_indexer(GENES)
    require(min(ix) >= 0, "Gate coverage")
    z = pd.DataFrame(x[:, ix].toarray(), columns=GENES)
    base = c.main.to_numpy() & (calls(z) == "blood")
    folder = OUT / name / "base"
    rec = readj(folder / "receipt.json")
    check(folder, rec["files"])
    check(ROOT, rec["code"])
    require(rec["inputs"] == sha(CACHE / name / "intake.json"), "Base receipt differs")
    archived = pd.read_parquet(folder / "calls.parquet").set_index("cell_id")
    require(
        archived.index.is_unique
        and len(archived) == c.main.sum()
        and archived.index.isin(ids[c.main]).all(),
        "Source IDs",
    )
    require(
        np.array_equal(base, archived.call.reindex(ids).eq("blood").to_numpy()), "Base calls changed"
    )
    files = [
        HERE / "plan.json",
        HERE / "common.py",
        WORK / name / "cells.json",
        WORK / name / "cells.parquet",
        folder / "receipt.json",
        folder / "calls.parquet",
        folder / "profiles.parquet",
        OUT / name / "evidence.json",
    ]
    return x, c, g, z, base, files
