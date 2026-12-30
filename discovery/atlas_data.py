"""Additional Xenium samples for an atlas-centroid sensitivity analysis.

Start with tissue-independent metadata and the existing accession ledger.
Use only atlas observations with a verified barcode and coordinate match in
their expected raw region. No cellular data leave this worker.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from arborst.common import RAW, digest, label, readj, require, verify
from arborst.crosswalk import OBS
from biology import cohort, extension, separation
from refinement import records
from visual_review.extract import Frozen

NEW = ("new_ad", "new_remission", "new_psoriasis")
SEEN = "seen_ad"
GROUPS = (*NEW, SEEN)


def extras(row, meta):
    """Conservative screen for additional donor-disjoint fresh-frozen samples."""
    if row["time"] == "remission" and row["condition"] == "AD_Non-lesional_remission":
        return (
            "new_remission"
            if meta["site_status"] == "Non-lesional" and meta["drug"] == row["therapy"]
            else None
        )
    if meta["drug"] != "psoriasis":
        return None
    if (row["time"], row["condition"], meta["site_status"]) in (
        ("lesional", "PSO_Lesional", "Lesional"),
        ("nonlesional_unspecified", "PSO_Non-lesional", "Non-lesional"),
    ):
        return "new_psoriasis"
    return None


def roster(source):
    """Select records without examining spatial phenotypes."""
    extension_record = records.receipt(extension.SUMMARY)
    verify(extension_record["sources"])
    verify(extension_record["metadata_sources"])
    approved = separation.roster(source, extension_record)
    prior = [
        r for r in source.rows("manifests/folds.tsv") if r["design"] == "LODO" and r["role"] == "test"
    ]
    seen = {r["donor"] for r in prior}
    require(len(prior) == 20 and len(seen) == 8, "Unexpected original study size")
    atlas = cohort.unique(source.rows("manifests/atlas_samples.tsv"), "sample")
    blocks = cohort.unique(source.rows("manifests/cohort.tsv"), "biopsy_id")
    global_rows = source.rows("manifests/global_crosswalk.tsv")
    local = {
        (r["bundle"], r["sample"]): r
        for r in source.rows("manifests/atlas_crosswalk.tsv")
        if cohort.flag(r["accepted"])
    }
    supported = {
        (r["bundle"], r["sample"]): r
        for r in global_rows
        if cohort.flag(r["group_supported"]) and not cohort.flag(r["quarantine"])
    }
    out = {}
    for row in source.rows("manifests/section_map.tsv"):
        sample, donor, bundle = row["atlas_sample"], row["donor"], row["bundle"]
        if (
            not sample
            or row["panel_id"] != extension.PANEL
            or row["exclusion_reason"] != "no_paired_protein"
            or row["link_evidence"] != "barcode_and_XY"
            or any(
                cohort.flag(row[k]) for k in ("replicate", "replicate_label_conflict", "level_conflict")
            )
        ):
            continue
        block = blocks[row["biopsy_id"]]
        if cohort.flag(block["donor_hold"]) or cohort.flag(block["psoriasis_stem_conflict"]):
            continue
        meta = atlas[sample]
        if sample in approved.get(bundle, ()):
            group = SEEN if donor in seen else "new_ad"
        elif donor not in seen:
            group = extras(row, meta)
            if group is None:
                continue
        else:
            continue
        key = bundle, sample
        require(
            not row["section"]
            and row["preservation"] == "freshfrozen"
            and row["site"] == row["site_raw"] == "Lower back/buttock"
            and donor == block["donor"] == meta["donor"]
            and donor in row["donor_raw"].split(";")
            and row["condition"] in row["condition_raw"].split(";")
            and key in local
            and key in supported
            and supported[key]["donor_atlas"] == local[key]["donor"] == donor
            and local[key]["n_exact"] == supported[key]["n_exact"]
            and meta["n_cells"] == local[key]["atlas_n"]
            and meta["tech"] == "xenium"
            and sample not in out
            and row["n_reported"] in ("1", "2"),
            "Unresolved sample or region",
        )
        out[sample] = {
            "group": group,
            "donor": donor,
            "bundle": bundle,
            "shared": row["n_reported"] == "2",
            "observed": int(meta["n_cells"]),
            "expected": int(local[key]["n_exact"]),
            "run": row["run"],
            "software": row["software"],
            "slide": row["slide"],
        }
    require(
        Counter(r["group"] for r in out.values()) == dict(zip(GROUPS, (9, 8, 5, 9), strict=True))
        and len({r["donor"] for r in out.values()}) == 12
        and {r["donor"] for r in out.values() if r["group"] == "new_ad"}
        == set(extension_record["new_donors_without_holds"]),
        "Unexpected sample roster",
    )
    regions = Counter(r["bundle"] for r in out.values())
    require(
        all(regions[r["bundle"]] == 1 + r["shared"] for r in out.values())
        and not set(regions).intersection(r["bundle"] for r in prior)
        and {(b, s) for b, s in supported if b in regions} == {(r["bundle"], s) for s, r in out.items()},
        "Shared or overlapping tissues not accounted for",
    )
    return out


def samples():
    source = Frozen()
    selection = roster(source)
    regions = sorted({r["bundle"] for r in selection.values()})
    prior = readj(source.source("runs/01.json"))["summary"]
    require(prior["atlas_ambiguous"] == prior["raw_ambiguous"] == 0, "Ambiguous original keys")
    raw = pd.concat(
        [
            pd.read_parquet(
                source.source(label(RAW / "S-BIAD3788" / b / "cells.parquet")),
                columns=separation.RAW_COLS,
            ).assign(region=i)
            for i, b in enumerate(regions)
        ],
        ignore_index=True,
    )
    require(not raw.duplicated(["region", "cell_id"]).any(), "Duplicate raw segmentation identifier")
    atlas = pd.read_parquet(source.source(label(OBS)), columns=[*separation.ATLAS_COLS, "annotation"])
    require(len(atlas) == prior["atlas_n"], "Unexpected atlas size")
    atlas_n = atlas["sample"].value_counts()
    matched = separation.match(raw, atlas)
    counts = matched.groupby(["region", "sample"], observed=True).size()
    expected = {
        (regions.index(r["bundle"]), r["sample"]): int(r["n_exact"])
        for r in source.rows("manifests/global_crosswalk.tsv")
        if r["bundle"] in regions
    }
    require(counts.to_dict() == expected, "Match counts differ from global crosswalk")
    # Bring back the atlas label only for the unique accepted composite match.
    approved = {(regions.index(r["bundle"]), s) for s, r in selection.items()}
    groups = {}
    for (region, sample), m in matched.groupby(["region", "sample"], observed=True):
        if (region, sample) not in approved:
            continue
        paired = raw.iloc[m.row.to_numpy()].reset_index(drop=True)
        a = atlas.loc[atlas["sample"].eq(sample)]
        both = join_annotation(paired, a)
        require(
            selection[sample]["observed"] == atlas_n[sample]
            and len(m) == len(both) == selection[sample]["expected"]
            and sample not in groups,
            "Invalid number of matched atlas anchors",
        )
        groups[sample] = both
    require(set(groups) == set(selection), "Samples missing at linkage")
    verify(source.inputs)
    quality = {
        "raw": len(raw),
        "regions": len(regions),
        "atlas": sum(r["observed"] for r in selection.values()),
        "matched": sum(len(a) for a in groups.values()),
        "incidental": len(matched) - sum(len(a) for a in groups.values()),
        "max_error_um": float(matched.error_um.max()),
        "atlas_sha256": source.inputs[label(OBS)],
        "input_files": len(source.inputs),
        "input_sha256": digest(source.inputs),
        "selection_sha256": digest(selection),
    }
    return selection, groups, quality


def join_annotation(raw, atlas):
    """Never join labels on barcode alone, even within one atlas sample."""
    left = raw[separation.RAW_COLS].copy()
    right = atlas[["cell_id", "x_um", "y_um", "annotation"]].copy()
    for df, suffix in ((left, "_centroid"), (right, "_um")):
        df["cell_id"] = df.cell_id.astype(str)
        for k in "xy":
            df[k] = np.rint(df[k + suffix] * 1000).astype(np.int64)
    match = left.merge(right, on=["cell_id", "x", "y"], how="left", validate="1:1")
    error = np.hypot(match.x_um - match.x_centroid, match.y_um - match.y_centroid)
    require((error <= 0.001).all(), "Linkage tolerance failed")
    return match[["x_um", "y_um", "annotation"]].reset_index(drop=True)


if __name__ == "__main__":
    selection, groups, qc = samples()
    print(qc)
    for group in GROUPS:
        names = [s for s, r in selection.items() if r["group"] == group]
        print(group, len(names), sum(len(groups[s]) for s in names))
