"""Check private atlas/RNA tables and publish only aggregate cell-label diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import digest, hash_files, require, sha
from refinement import records

from . import labels


def tally(flags):
    return int(np.count_nonzero(flags))


def ratio(a, b):
    return float(a / b) if b else None


def correspondence(frame: pd.DataFrame, gate: str, target: str):
    """Overlaps with transferred labels on the intersection only."""
    known = frame.matched
    atlas = frame[target] & known
    selected = frame[gate] & known
    positive = tally(atlas & selected)
    return {
        "gate": gate,
        "atlas_target": target,
        "matched_cells": tally(known),
        "gate_all": tally(frame[gate]),
        "gate_unmatched": tally(frame[gate] & ~known),
        "gate_matched": tally(selected),
        "atlas_matched": tally(atlas),
        "both": positive,
        "atlas_fraction_of_gate": ratio(positive, tally(selected)),
        "gate_fraction_of_atlas": ratio(positive, tally(atlas)),
    }


def verified(section, checksum):
    path = labels.CACHE / f"{section}.parquet"
    require(sha(path) == checksum, "Changed cell output")
    frame = pd.read_parquet(path)
    allowed = {
        "cell_id",
        "x_um",
        "y_um",
        "area_um2",
        "q20",
        "matched",
        "annotation",
        *labels.ATLAS_FLAGS,
        *labels.RULES,
        *labels.GENES,
    }
    require(
        set(frame.columns) == allowed
        and frame.columns.is_unique
        and np.array_equal(frame.cell_id, np.arange(len(frame)))
        and frame.matched.equals(frame.annotation.notna()),
        "Private row schema mismatch",
    )
    require(
        frame[list(labels.ATLAS_FLAGS)].equals(labels.atlas_flags(frame.annotation))
        and frame[list(labels.RULES)].equals(labels.rna_flags(frame))
        and frame[list(labels.GENES)].ge(0).all().all()
        and (frame[list(labels.GENES)].sum(axis=1) <= frame.q20).all(),
        "Marker or annotation assignment changed",
    )
    return frame


def distributions(values):
    observed = [v for v in values if v is not None]
    return {
        "defined": len(observed),
        "min": min(observed, default=None),
        "median": float(np.median(observed)) if observed else None,
        "max": max(observed, default=None),
    }


def attribution(data):
    """Describe CCL19 assignment and label agreement without interpreting cellular origin."""
    labelled = data.annotation.astype("string").fillna("")
    groups = {
        "fibroblast": data.fibroblast,
        "blood_endothelial": data.blood,
        "pericyte": data.pericyte,
        "smooth_muscle": labelled.eq("Smooth muscle"),
        "keratinocyte": labelled.str.startswith("KC"),
        "t_cell": data.t_cell,
        "dendritic": data.dendritic,
        "macrophage": data.macrophage,
        "other_immune": data.immune & ~(data.t_cell | data.dendritic | data.macrophage),
        "unmatched": ~data.matched,
    }
    frame = pd.DataFrame(groups).astype(bool)
    require(frame.sum(axis=1).le(1).all(), "Overlapping categories in assignment audit")
    frame["other_matched"] = ~frame.any(axis=1)
    parts = {}
    for key, mask in frame.items():
        c = data.CCL19[mask]
        parts[key] = {
            "cells": tally(mask),
            "q20": int(data.q20[mask].sum()),
            "ccl19_q20": int(c.sum()),
            "positive": tally(c > 0),
            "at_least_two": tally(c >= 2),
            "rna_fibroblast": tally(data.rna_fibroblast[mask]),
            "positive_rna_fibroblast": tally(data.rna_fibroblast[mask] & (c > 0)),
        }
    require(
        sum(v["cells"] for v in parts.values()) == len(data)
        and sum(v["positive"] for v in parts.values()) == tally(data.CCL19 > 0)
        and sum(v["ccl19_q20"] for v in parts.values()) == data.CCL19.sum(),
        "CCL19 assignment partition changed",
    )
    return parts


def aggregate():
    f, roster, regions = labels.inventory()
    source = {**labels.sources(), **hash_files([Path(__file__)])}
    receipts = []
    outputs = {}
    for i, bundle in enumerate(regions):
        receipt = records.receipt(labels.CACHE / f"region-{i:02d}.json")
        sections = {s for s in roster if roster[s]["bundle"] == bundle}
        require(
            receipt["index"] == i
            and receipt["sources"] == labels.sources()
            and set(receipt["outputs"]) == sections
            and not sections.intersection(outputs),
            "Region receipt does not match the frozen split",
        )
        for name, stated in receipt["inputs"].items():
            if name == "runs/07.json":
                require(f.inputs[name] == stated, "Changed original release")
            else:
                f.source(name, stated)
        receipts.append(receipt)
        outputs.update(receipt["outputs"])
    require(set(outputs) == set(roster), "Missing section")
    rows = []
    section_ratios = []
    for s in sorted(outputs):
        frame = verified(s, outputs[s])
        path = f"data/derived/inputs/{s}/cells.parquet"
        keys = ["x_um", "y_um", "area_um2"]
        raw = pd.read_parquet(f.source(path), columns=keys)
        require(np.array_equal(frame[keys], raw[keys]), "Cell coordinate/order mismatch")
        rows.append(frame)
        section_ratios.append(float(frame.matched.mean()))
    data = pd.concat(rows, ignore_index=True)
    count = len(data)
    links = tally(data.matched)
    require(
        count == sum(x["retained"] for x in receipts) == 344696
        and links == sum(x["known_retained"] for x in receipts)
        and int(data.q20.sum()) <= sum(r["q20"] for r in receipts),
        "Unexpected total cell counts",
    )
    gates = {}
    for gate, target in [("rna_t", "t_cell"), ("rna_fibroblast", "fibroblast")]:
        checks = [correspondence(frame, gate, target) for frame in rows]
        gates[gate] = {
            **correspondence(data, gate, target),
            "by_section": {
                key: distributions([r[key] for r in checks])
                for key in ("atlas_fraction_of_gate", "gate_fraction_of_atlas")
            },
        }
    record = {
        "status": "verified",
        "scope": "All archived method A test input rows before any spatial restriction",
        "subset": "Validation_dataset",
        "source": "CellAtlas.io lvl5_annotation plus assigned Xenium Q20 gene transcripts",
        "evidence": "Exploratory cell labels. Atlas and RNA rules reuse the same assay.",
        "schema": "arborst.discovery.labels.v1",
        "sources": source,
        "input_manifest_sha256": digest(f.inputs),
        "input_count": len(f.inputs),
        "private_output_manifest_sha256": digest(dict(sorted(outputs.items()))),
        "panel": "hAtlas_v1.1",
        "genes": list(labels.GENES),
        "rules": labels.RULES,
        "regions": len(regions),
        "sections": len(roster),
        "donors": len({r["donor"] for r in roster.values()}),
        "raw_region_cells": sum(r["raw"] for r in receipts),
        "raw_region_links": sum(r["known"] for r in receipts),
        "raw_assigned_q20": sum(r["q20"] for r in receipts),
        "raw_unassigned_q20": sum(r["unassigned"] for r in receipts),
        "cells": count,
        "q20": int(data.q20.sum()),
        "atlas_matched": links,
        "atlas_unmatched": count - links,
        "match_fraction": links / count,
        "match_by_section": distributions(section_ratios),
        "max_region_error_um": max(x["max_error_um"] for x in receipts),
        "atlas_counts": {key: tally(data[key]) for key in labels.ATLAS_FLAGS},
        "correspondence": gates,
        "ccl19": {
            "positive_cells": tally(data.CCL19 > 0),
            "assigned_q20": int(data.CCL19.sum()),
            "in_atlas_fibroblasts": tally(data.fibroblast & (data.CCL19 > 0)),
            "in_rna_fibroblasts": tally(data.rna_fibroblast & (data.CCL19 > 0)),
            "by_atlas_group": attribution(data),
        },
    }
    require(source == {**labels.sources(), **hash_files([Path(__file__)])}, "Changed audit")
    records.seal(labels.SUMMARY, record)
    print(f"Verified {count} test cells with {links} atlas labels in {len(roster)} sections")
    print("Marker overlap on matched cells", gates)


if __name__ == "__main__":
    aggregate()
