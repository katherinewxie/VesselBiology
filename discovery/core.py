"""Private verified joins from RNA and method A. No patient endpoints are constructed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import digest, readj, require, sha, verify
from refinement import records
from visual_review.extract import Frozen

from . import labels, space

PLAN = readj("discovery/plan.json")
RESULT = Path("results/discovery")
CACHE = Path("runs/cache/discovery")
FAMILY = PLAN["tests"]
DEPTH = [50, 150, 300, 600]


def roster():
    data = space.input_rows(Frozen())
    # Stable opaque plot codes, separate from clinical and blinded-review identifiers.
    names = sorted({r["donor"] for r in data}, key=lambda d: digest(["exploratory-v1", d]))
    scans = sorted({r["scan"] for r in data})
    return [
        {**row, "donor": f"D{names.index(row['donor']) + 1}", "scan": f"S{scans.index(row['scan']) + 1}"}
        for row in data
    ]


def profile_covariates(p, sources, cells):
    """Assign VE3 / VE4 when *all* typed vascular sources agree; others are untyped."""
    require(cells.cell_id.is_unique and not sources.duplicated().any(), "Repeated source pair")
    cols = ["cell_id", "q20", "annotation", "blood", "SELE", "SELP", "ICAM1"]
    z = sources.merge(cells[cols], on="cell_id", how="left", validate="m:1")
    require(z.q20.notna().all(), "Missing source barcode")
    z["ven"] = z.annotation.isin(["VE3_Ven", "VE3_Ven_APLN+"])
    z["cap"] = z.annotation.eq("VE4_Cap").fillna(False).astype(bool)
    z["adh"] = z.SELE + z.SELP + z.ICAM1
    z["unique_source"] = ~z.cell_id.duplicated(keep=False)
    sums = z.groupby("profile_id").agg(
        n_src=("cell_id", "size"),
        n_ve=("blood", "sum"),
        n_ven=("ven", "sum"),
        n_cap=("cap", "sum"),
        adhesion=("adh", "sum"),
        sele=("SELE", "sum"),
        src_rna=("q20", "sum"),
        unique_src=("unique_source", "sum"),
    )
    frame = p.join(sums, on="profile_id", validate="1:1").fillna({k: 0 for k in sums})
    frame["type"] = np.select(
        [(frame.n_ve > 0) & frame.n_ve.eq(frame.n_ven), (frame.n_ve > 0) & frame.n_ve.eq(frame.n_cap)],
        [3, 4],
        default=0,
    )
    frame["src_depth"] = frame.src_rna / frame.n_src.clip(lower=1)
    return frame


def attach(geometry, labels_frame):
    idx = geometry.cell_id.to_numpy()
    selected = labels_frame.iloc[idx]
    require(
        geometry.cell_id.is_unique
        and np.array_equal(selected.cell_id, idx)
        and np.array_equal(geometry[space.XY], selected[space.XY]),
        "Wrong section or row",
    )
    tab = geometry.merge(labels_frame.drop(columns=space.XY), on="cell_id", validate="1:1")
    tab["frc"] = tab.annotation.eq("F3: FRC-like").fillna(False).astype(bool)
    require(
        not (tab.t_cell & ~tab.immune).any() and not (tab.immune & tab.fibroblast).any(),
        "Inconsistent label hierarchy",
    )
    tab["pool"] = tab.immune | tab.fibroblast
    tab["depth"] = np.digitize(tab.epi_um, DEPTH)
    tab["qbin"] = np.digitize(tab.q20, [50, 100, 200, 400, 800])
    tab["nonccl"] = np.digitize(tab.q20 - tab.CCL19, [50, 100, 200, 400, 800])
    tab["ccl"] = tab.CCL19.ge(1)
    return tab.loc[~tab.input_blood].copy().reset_index(drop=True)


def load(row, variants=False):
    name = row["section"]
    root = space.ROOT / name
    p = labels.CACHE / f"{name}.parquet"
    (found,) = [
        rec
        for rec in (records.receipt(f) for f in sorted(labels.CACHE.glob("region-*.json")))
        if name in rec["outputs"]
    ]
    require(sha(p) == found["outputs"][name], "Changed label source")
    verify(found["sources"])
    dataset = pd.read_parquet(p)
    files = {str(p): found["outputs"][name]}
    for tag in ("base", "variants") if variants else ("base",):
        meta = records.receipt(root / f"{tag}.json")
        verify(meta["code"])
        verify(meta["outputs"])
        files.update(meta["outputs"])

    def table(key):
        f = root / (key + ".parquet")
        require(str(f) in files, "Unverified spatial file")
        return pd.read_parquet(f)

    base = table("cells")
    p0 = table("profiles")
    require(base.section.eq(name).all() and p0.section.eq(name).all(), "Wrong spatial sample")
    profiles = profile_covariates(p0, table("sources"), dataset)
    primary = attach(base, dataset)
    columns = [
        "profile_id",
        "length_um",
        "footprint_um2",
        "join6",
        "join12",
        "n_src",
        "n_ve",
        "n_ven",
        "n_cap",
        "adhesion",
        "sele",
        "type",
        "src_depth",
        "unique_src",
    ]
    out = primary.merge(profiles[columns], on="profile_id", validate="m:1")
    require(len(out) == len(primary), "Dropped primary candidates")
    other = {k: attach(table(k), dataset) for k in space.VARIANTS} if variants else {}
    return out, profiles, table("shells"), other, files
