"""Exploratory cell annotations for the 20 archived method A test sections.

All segmented cells receive RNA counts. The atlas labels remain missing where
there is no accepted, coordinate-verified atlas observation. No coordinates are
exported beyond the private workspace. Run by raw region, once per transcript
file, to keep the ownership of split tissue components unambiguous.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arborst import crosswalk
from arborst.common import hash_files, readj, require, sha
from refinement import records
from visual_review.extract import Frozen

CACHE = Path("runs/cache/discovery/labels")
SUMMARY = Path("results/discovery/labels.json")
T_CORE = ("CD3E", "CD3G")
T_PANEL = (*T_CORE, "CD2", "CD5", "CD7", "CD247")
F_CORE = ("PDGFRA", "DPT", "PI16")
F_PANEL = (*F_CORE, "COL5A1", "COL5A2", "CDH11")
GENES = (
    *T_PANEL,
    *F_PANEL,
    "CCL19",
    "CXCL12",
    "CCL17",
    "CCR7",
    "CCL22",
    "CXCL9",
    "CXCL10",
    "CD4",
    "CD8A",
    "CD8B",
    "FOXP3",
    "CD1C",
    "CLEC10A",
    "LAMP3",
    "MMP12",
    "CMA1",
    "KIT",
    "MS4A2",
    "CD68",
    "CD163",
    "CCL14",
    "SELE",
    "SELP",
    "VCAM1",
    "ICAM1",
    "APLN",
)
ATLAS_FLAGS = (
    "t_cell",
    "fibroblast",
    "dendritic",
    "macrophage",
    "mast",
    "myeloid",
    "immune",
    "blood",
    "pericyte",
)
RULES = {
    "rna_t": {"core": T_CORE, "panel": T_PANEL, "min_core_q20": 1, "min_panel_q20": 2},
    "rna_fibroblast": {
        "core": F_CORE,
        "panel": F_PANEL,
        "min_core_q20": 1,
        "min_distinct_panel_genes": 2,
        "exclude_any": T_CORE,
    },
}


def atlas_flags(annotation: pd.Series) -> pd.DataFrame:
    """Boolean labels are valid as outcomes only for matched observations."""
    a = annotation.astype("string").fillna("")
    group = a.map(crosswalk.class_map)
    t = group.eq("T_cell")
    dc = group.eq("dendritic")
    mac = a.str.startswith("Mac")
    mast = a.eq("Mast cell")
    myeloid = dc | mac | a.isin(["Monocyte", "Neutrophil"])
    immune = t | myeloid | mast | a.isin(["Bcell", "Plasma cell", "NK"]) | a.str.startswith("ILC")
    flags = pd.DataFrame(
        {
            "t_cell": t,
            "fibroblast": group.eq("fibroblast"),
            "dendritic": dc,
            "macrophage": mac,
            "mast": mast,
            "myeloid": myeloid,
            "immune": immune,
            "blood": group.eq("blood"),
            "pericyte": a.str.startswith("Pericyte"),
        }
    )
    return flags.astype(bool)


def rna_flags(counts: pd.DataFrame) -> pd.DataFrame:
    """Deliberately independent of CCL19, atlas labels, position and vascular markers."""
    cd3 = counts[list(T_CORE)].sum(axis=1).ge(1)
    t = cd3 & counts[list(T_PANEL)].sum(axis=1).ge(2)
    fibro = counts[list(F_CORE)].sum(axis=1).ge(1)
    fibro &= counts[list(F_PANEL)].gt(0).sum(axis=1).ge(2) & ~cd3
    return pd.DataFrame({"rna_t": t, "rna_fibroblast": fibro})


def transcript_counts(path, raw):
    """Count all Q20 gene assignments for QC and retain the selected genes."""
    ids = pd.Index(raw.cell_id)
    require(ids.is_unique and not ids.hasnans, "Invalid segmented cell keys")
    n = len(ids)
    panel = pd.Index(GENES)
    counts = np.zeros((n, len(panel)), np.int64)
    totals = np.zeros(n, np.int64)
    unassigned = 0
    columns = ["cell_id", "feature_name", "qv", "is_gene"]
    for b in pq.ParquetFile(path).iter_batches(250_000, columns=columns, use_threads=False):
        keep = pc.fill_null(b["is_gene"], False).to_numpy(zero_copy_only=False) & (
            b["qv"].to_numpy() >= 20
        )
        keys = pc.dictionary_encode(b["cell_id"])
        features = pc.dictionary_encode(b["feature_name"])
        require(not keys.null_count and not features.null_count, "Missing transcript identifier")
        owners = keys.dictionary.to_pylist()
        ix = keys.indices.to_numpy()[keep]
        row = ids.get_indexer(owners)[ix]
        assigned = row >= 0
        require(
            all(owners[j] == "UNASSIGNED" for j in np.unique(ix[~assigned])),
            "Unrecognized Q20 transcript owner",
        )
        unassigned += int((~assigned).sum())
        totals += np.bincount(row[assigned], minlength=n)
        col = panel.get_indexer(features.dictionary.to_pylist())[features.indices.to_numpy()[keep]]
        selected = assigned & (col >= 0)
        np.add.at(counts, (row[selected], col[selected]), 1)
    require(np.array_equal(totals, raw.transcript_counts), "Q20 cell counts disagree")
    require((counts.sum(axis=1) <= totals).all(), "Panel counts exceed assigned RNA")
    frame = pd.DataFrame(counts, columns=panel)
    frame["q20"] = totals
    return frame, unassigned


def match_atlas(raw, atlas, prior, expected):
    """Recheck a frozen regional crosswalk against barcode, XY and trusted sample."""
    require(raw.cell_id.is_unique and raw.cell_id.notna().all(), "Duplicate or missing raw keys")
    require(
        atlas[["sample", "cell_id", "x_um", "y_um", "annotation"]].notna().all().all()
        and set(atlas["sample"]) == set(expected),
        "Missing atlas cells or unexpected sample",
    )
    matches = crosswalk.composite(raw, atlas)
    by_sample = matches.groupby("sample", observed=True).size().to_dict()
    require(by_sample == expected, "Fresh global sample counts disagree")
    require(matches.raw_row.is_unique and prior.raw_row.is_unique, "Repeated atlas link")
    compare = ["cell_id", "sample", "annotation"]
    a = matches.set_index("raw_row")[compare].sort_index().astype(str)
    b = prior.set_index("raw_row")[compare].sort_index().astype(str)
    require(a.index.equals(b.index) and np.array_equal(a, b), "Frozen atlas link disagrees")
    require(matches.error_um.le(0.001).all(), "Atlas coordinate mismatch")
    return matches.set_index("raw_row").reindex(pd.RangeIndex(len(raw)))


def inventory():
    """Authenticate the outer method A roster without consulting any disease label."""
    f = Frozen()
    for key in ("src/arborst/common.py", "src/arborst/crosswalk.py", "manifests/atlas_source.json"):
        f.source(key)
    roster = {
        row["section"]: row
        for row in f.rows("manifests/folds.tsv")
        if (row["role"], row["design"]) == ("test", "LODO")
    }
    predicted = [
        row
        for row in f.rows("results/metrics/frozen_predictions.tsv")
        if (row["role"], row["design"], row["method"], row["variant"]) == ("test", "LODO", "A", "base")
    ]
    require(
        len(roster) == len(predicted) == 20
        and len({r["donor"] for r in roster.values()}) == 8
        and all(
            r["section"] in roster and all(r[k] == roster[r["section"]][k] for k in ("fold", "donor"))
            for r in predicted
        )
        and {r["section"] for r in predicted} == set(roster),
        "Wrong held-out sections",
    )
    regions = sorted({r["bundle"] for r in roster.values()})
    require(len(regions) == 14, "Unexpected number of transcript files")
    return f, roster, regions


def sources():
    return hash_files(
        [
            Path(__file__),
            Path("visual_review/extract.py"),
            Path("refinement/records.py"),
            Path("src/arborst/common.py"),
            Path("src/arborst/crosswalk.py"),
        ]
    )


def component(cells, raw, matches, counts, section):
    """Identify cells once, use Stage I input order and drop real barcodes."""
    idx = pd.Index(raw.cell_id).get_indexer(cells.cell_id)
    require(
        (idx >= 0).all()
        and cells.cell_id.is_unique
        and len(cells) == section["sample_n"]
        and np.array_equal(
            cells[["x_um", "y_um", "area_um2"]].to_numpy(),
            raw.iloc[idx][["x_centroid", "y_centroid", "cell_area"]].to_numpy(),
        ),
        "Input rows do not match native cells",
    )
    labels = matches.iloc[idx].reset_index(drop=True)
    assigned = labels["sample"].notna()
    require(
        int(assigned.sum()) == section["n_matches"]
        and labels.loc[assigned, "sample"].eq(section["atlas_sample"]).all()
        and labels.annotation.notna().equals(assigned),
        "Incorrect tissue component for atlas label",
    )
    base = cells[["x_um", "y_um", "area_um2"]].copy().reset_index(drop=True)
    base.insert(0, "cell_id", np.arange(len(base), dtype=np.int64))
    base["matched"] = assigned
    base["annotation"] = labels.annotation.astype("string")
    matrix = counts.iloc[idx].reset_index(drop=True)
    frame = pd.concat([base, atlas_flags(base.annotation), rna_flags(matrix), matrix], axis=1)
    require(not frame.loc[~assigned, list(ATLAS_FLAGS)].any().any(), "Unmatched cell has a label")
    return frame, idx


def run_region(index=None):
    started = time.monotonic()
    frozen, roster, regions = inventory()
    code = sources()
    i = records.job_index(index, len(regions))
    bundle = regions[i]
    cross = [
        row
        for row in frozen.rows("manifests/global_crosswalk.tsv")
        if row["bundle"] == bundle and row["group_supported"] == "True"
    ]
    require(
        cross and all(r["consistent"] == "True" and r["quarantine"] == "False" for r in cross),
        "Conflicting atlas region",
    )
    expected = {r["sample"]: int(r["n_exact"]) for r in cross}
    sections = {}
    for s, row in roster.items():
        if row["bundle"] != bundle:
            continue
        item = readj(frozen.source(f"data/derived/audit/sections/{s}/section.json"))
        require(
            item["bundle"] == bundle
            and item["section"] == s
            and item["donor"] == row["donor"]
            and item["verified"]
            and item["publication_group"] == "validation",
            "Unverified validation component",
        )
        sections[s] = item
    require({item["atlas_sample"] for item in sections.values()} == set(expected), "Wrong samples")
    prefix = f"data/raw/S-BIAD3788/{bundle}"
    src = f"data/derived/audit/regions/{bundle}"
    qc = readj(frozen.source(src + "/qc.json"))
    panel = readj(frozen.source(prefix + "/gene_panel.json"))
    measured = [
        t["type"]["data"]["name"]
        for t in panel["payload"]["targets"]
        if t["type"]["descriptor"] == "gene"
    ]
    require(
        qc["panel_id"] == "hAtlas_v1.1" and all(measured.count(g) == 1 for g in GENES),
        "Unknown panel, absent or duplicated target",
    )
    raw = pd.read_parquet(
        frozen.source(prefix + "/cells.parquet"),
        columns=["cell_id", "x_centroid", "y_centroid", "cell_area", "transcript_counts"],
    )
    prior = pd.read_parquet(frozen.source(f"data/derived/audit/matches/{bundle}.parquet"))
    atlas = pd.read_parquet(
        frozen.source("data/derived/audit/atlas_obs.parquet"),
        columns=["sample", "cell_id", "x_um", "y_um", "annotation", "site_status"],
        filters=[("sample", "in", sorted(expected))],
    )
    require(atlas.site_status.eq("Validation_dataset").all(), "Unexpected atlas source subset")
    matches = match_atlas(raw, atlas, prior, expected)
    print(f"Region {i}: {len(raw)} raw cells, {matches.annotation.notna().sum()} links", flush=True)
    counts, unassigned = transcript_counts(frozen.source(prefix + "/transcripts.parquet"), raw)
    gene_qc = pd.read_parquet(frozen.source(src + "/gene_qc.parquet")).set_index("gene")
    require(
        counts.q20.sum() + unassigned == qc["stats"]["n_genic_q20"]
        and unassigned == qc["stats"]["n_unassigned_q20"]
        and counts.CCL19.sum() == gene_qc.loc["CCL19", "n_assigned_q20"],
        "RNA counts disagree with original region QC",
    )
    used = np.zeros(len(raw), bool)
    outputs = {}
    for s, info in sorted(sections.items()):
        p = f"data/derived/inputs/{s}/cells.parquet"
        cells = pd.read_parquet(frozen.source(p), columns=["cell_id", "x_um", "y_um", "area_um2"])
        frame, idx = component(cells, raw, matches, counts, info)
        require(not used[idx].any(), "A segmented cell entered two sections")
        used[idx] = True
        path = CACHE / f"{s}.parquet"
        records.parquet(frame, path)
        outputs[s] = sha(path)
    require(code == sources(), "Label extraction code changed")
    payload = {
        "index": i,
        "raw": len(raw),
        "known": int(matches.annotation.notna().sum()),
        "retained": int(used.sum()),
        "known_retained": int(matches.annotation.notna()[used].sum()),
        "q20": int(counts.q20.sum()),
        "unassigned": unassigned,
        "max_error_um": float(matches.error_um.max()),
        "outputs": outputs,
        "sources": code,
        "inputs": frozen.inputs,
        **records.usage(started),
    }
    records.seal(CACHE / f"region-{i:02d}.json", payload)
    print(f"Verified {len(outputs)} components, {used.sum()} RNA rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, help="Raw region index, default from Slurm array")
    run_region(parser.parse_args().index)
