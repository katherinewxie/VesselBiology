"""Technical panel deletion on Steele sections. Never read outcomes, protein or patient contrasts."""

import numpy as np
import pandas as pd

from arborst import geometry, xenium
from arborst.common import DER, RAW, readj, require, sha, writej

from .core import CACHE, ROOT, RULE, calls, hashes, private, protocol, task
from .infer import predict


def recompute(section):
    old = readj(DER / "audit/sections" / section / "section.json")
    bundle = old["bundle"]
    qc = readj(DER / "audit/regions" / bundle / "qc.json")
    source = RAW / "S-BIAD3788" / bundle
    paths = [source / f for f in ["cells.parquet", "transcripts.parquet"]]
    for p in paths:
        require(sha(p) == qc["sources"][str(p)], "Human source digest differs")
    cells = pd.read_parquet(paths[0], columns=["cell_id", "transcript_counts"])
    grid = xenium.Grid(tuple(qc["ome"]["shape"]), qc["ome"]["pitch_um"])
    counts, _, _, stats = xenium.get_transcripts(paths[1], cells, qc["measured"], grid)
    require(stats["n_counts_disagree"] == stats["n_invalid_cell_id_q20"] == 0, "Human Q20 disagreement")
    counts.index = cells.cell_id
    s = geometry.load_section(section, protocol())
    counts = counts.loc[s.cells.cell_id].reset_index(drop=True)
    require(np.array_equal(xenium.marker_calls(counts), s.cells.call), "Frozen cell calls changed")
    # Human LYVE1 was never measured in these inputs. Keep its historical no-evidence state
    # identical for both arms, without imagining any measurements on the mouse material.
    require("LYVE1" not in qc["measured"] and not counts.LYVE1.any(), "Recheck exclusion set")
    required = RULE["core"] + RULE["blood"] + RULE["exclude"]
    lookup = {g: "CA4" if g == "Car4" else g.upper() for g in required}
    require(set(lookup.values()) - {"LYVE1"} <= set(qc["measured"]), "Shared marker missing")
    require({g.upper() for g in RULE["unmeasured"]} <= set(qc["measured"]), "Deletion not supported")
    smaller = calls(counts.rename(columns={h: m for m, h in lookup.items()}))
    full = s.cells.call.replace({"lymphatic": "uncertain"}).to_numpy()
    require(not ((smaller == "blood") & (full != "blood")).any(), "Ablation gained positive calls")
    record = {
        "section": section,
        "donor": old["donor"],
        "cells": len(counts),
        "raw": {p.name: qc["sources"][str(p)] for p in paths},
        "frozen_cells": sha(DER / "inputs" / section / "cells.parquet"),
        "script": hashes(
            ROOT, ["yummer/transfer.py", "yummer/core.py", "yummer/infer.py", "yummer/plan.json"]
        ),
    }
    for label, truth in [("full", full), ("reduced", smaller)]:
        s.cells["call"] = truth
        f = geometry.build_features(s, protocol())
        r, _ = predict(f, 8)
        record[label] = {
            "calls": int((truth == "blood").sum()),
            "um2": int(r.masks[0].sum()),
            "raw_um2": int(f.raw[0].sum()),
            "profiles": len(r.table),
            "multi": int((r.table.n_cells >= 2).sum()),
        }
        del f, r
    writej(private(CACHE / "transfer") / f"{section}.json", record)
    print(section, record["full"], record["reduced"])


if __name__ == "__main__":
    sections = readj(ROOT / "results/geometry_lock.json")["tested_sections"]
    require(len(set(sections)) == len(sections) == 20, "Steele sections")
    recompute(sections[task()])
