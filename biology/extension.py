"""Potential Xenium-only coverage inferred from frozen metadata, with no data acquisition."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from arborst.common import CFG, hash_files, load_yaml, require, sha, verify
from refinement import records
from visual_review.extract import Frozen

from . import cohort, lock

OUT = cohort.OUT
SUMMARY = OUT / "extension.json"
TIMES = {"L": "baseline_L", "N": "baseline_N", "W": "week12"}
PANEL = "hAtlas_v1.1"
FILES = (
    "experiment.xenium",
    "gene_panel.json",
    "metrics_summary.csv",
    "morphology_focus_0000.ome.tif",
    "cells.parquet",
    "cell_boundaries.parquet",
    "nucleus_boundaries.parquet",
    "transcripts.parquet",
)


def select(source, name, columns):
    with source.source("manifests/" + name + ".tsv").open(encoding="utf-8", newline="") as f:
        return [{k: r[k] for k in columns.split()} for r in csv.DictReader(f, delimiter="\t")]


def inventory(source):
    columns = ["bundle", "name", "size_bytes", "bytes_cached", "status"]
    table = pd.read_parquet(source.source("manifests/files.parquet"), columns=columns)
    keep = table[table.name.isin(FILES)]
    require(not keep.duplicated(["bundle", "name"]).any(), "Repeated file in inventory")
    files = defaultdict(dict)
    for q in keep.itertuples(index=False):
        require(
            q.status in ("catalogued", "verified")
            and q.size_bytes > 0
            and q.bytes_cached == (q.size_bytes if q.status == "verified" else 0),
            "Unknown download state in historical catalogue",
        )
        files[q.bundle][q.name] = (int(q.size_bytes), int(q.bytes_cached))
    return files


def footprint(rows, files):
    """Count a shared release region once, even if more than one visit could use it."""
    unique = {q["bundle"] for q in rows}
    require(all(set(files[k]) == set(FILES) for k in unique), "Incomplete historical inventory")
    entries = [file for k in unique for file in files[k].values()]
    return {
        "visit_rows": len(rows),
        "distinct_regions": len(unique),
        "shared_regions": len({r["bundle"] for r in rows if r["shared"]}),
        "files": len(entries),
        "verified_files": sum(a == b for a, b in entries),
        "total_bytes": sum(a for a, _ in entries),
        "additional_bytes": sum(a - b for a, b in entries),
        "fully_cached_regions": sum(all(a == b for a, b in files[k].values()) for k in unique),
    }


def scan(source, files):
    """Reduce all competing row links to one decision per published Table 3 record."""
    atlas = cohort.unique(
        select(source, "atlas_samples", "sample donor timepoint site_status drug"), "sample"
    )
    cross = {
        (r["bundle"], r["sample"], r["donor"])
        for r in select(source, "atlas_crosswalk", "bundle sample donor accepted")
        if cohort.flag(r["accepted"])
    }
    links = select(
        source,
        "section_map",
        "table_id donor time condition donor_raw condition_raw site site_raw therapy preservation "
        "atlas_sample bundle panel_id n_reported run slide software section exclusion_reason link_evidence",
    )
    groups = defaultdict(list)
    original = []
    for q in links:
        if q["time"] not in cohort.ATLAS:
            continue
        require(set(files[q["bundle"]]) == set(FILES), "Missing required file type")
        if q["exclusion_reason"] == "no_paired_protein":
            require(not q["section"], "Existing paired tissue entered extension inventory")
            groups[q["table_id"]].append(q)
        elif q["exclusion_reason"] == "":
            original.append(q)
    require(len({q["section"] for q in original}) == len(original), "Confounded current levels")
    result = []
    for rows in groups.values():
        require(
            all(len({q[k] for q in rows}) == 1 for k in ("donor", "time", "panel_id")),
            "Conflicting candidate release links",
        )
        linked = [
            q
            for q in rows
            if q["link_evidence"] == "barcode_and_XY"
            and (q["bundle"], q["atlas_sample"], q["donor"]) in cross
        ]
        require(len(linked) <= 1, "Multiple approved links for one published level")
        q = (linked or rows)[0]
        require(q["preservation"] == "freshfrozen", "Review preservation")
        if q["panel_id"] != PANEL:
            require(q["panel_id"] == "hSkin_v1", "Unexpected candidate panel")
            state = "other_panel"
        elif not linked:
            state = "no_accepted_xy"
        else:
            require(
                q["donor"] in q["donor_raw"].split(";")
                and q["condition"] in q["condition_raw"].split(";")
                and q["site"] == q["site_raw"]
                and q["n_reported"] in ("1", "2"),
                "Region labels do not support a candidate link",
            )
            a = atlas[q["atlas_sample"]]
            confirmed = (
                a["donor"] == q["donor"]
                and a["drug"] == q["therapy"]
                and (a["timepoint"], a["site_status"]) == cohort.ATLAS[q["time"]]
            )
            state = "concordant" if confirmed else "visit_unresolved"
        result.append(
            {
                **q,
                "state": state,
                "shared": int(q["n_reported"]) > 1,
                "competing": len(rows) > 1,
            }
        )
    xy = [r["atlas_sample"] for r in result if r["state"] in ("concordant", "visit_unresolved")]
    require(len(xy) == len(set(xy)), "Repeated atlas sample in proposed extension")
    return result, original


def potential(baseline, extension, allowed, drugs):
    """Count unique donors in the union of current and hypothetical visit rosters."""
    grouped = defaultdict(lambda: defaultdict(set))
    for r in [*baseline, *extension]:
        if r["donor"] in allowed:
            grouped[r["donor"]][r["time"]].add((r["slide"], r["run"], r["software"], r["panel_id"]))
    by_visit = {k: {d for d, q in grouped.items() if t in q} for k, t in TIMES.items()}
    lset, nset, wset = (by_visit[k] for k in "LNW")
    pairs = lset & wset & drugs
    batch = {d for d in pairs if grouped[d][TIMES["L"]] & grouped[d][TIMES["W"]]}
    return {
        "lesion": len(lset),
        "nonlesion": len(nset),
        "week12": len(wset),
        "lesion_nonlesion": len(lset & nset),
        "lesion_week12_all_therapies": len(lset & wset),
        "lesion_week12_dupilumab_label": len(pairs),
        "same_slide_run_software_panel_dupilumab_label": len(batch),
        "triad_dupilumab_label": len(pairs & nset),
        "week12_nonlesion_dupilumab_label": len(nset & wset & drugs),
        "lesion_donors": sorted(lset),
        "lesion_nonlesion_donors": sorted(lset & nset),
        "lesion_week12_dupilumab_ids": sorted(pairs),
    }


def dossier(ledger, rows, base):
    donor = ledger["donor"]
    held = cohort.match(base, donor=donor)
    items = cohort.match(rows, donor=donor)
    visits = {}
    for k, t in TIMES.items():
        assigned = cohort.match(held, time=t)
        current = cohort.match(items, time=t)
        extra = cohort.match(current, state="concordant")
        visits[k] = {
            "outer": len(assigned),
            "unpaired_rows": len(current),
            "other_panel": len(cohort.match(current, state="other_panel")),
            "no_accepted_xy": len(cohort.match(current, state="no_accepted_xy")),
            "visit_unresolved": len(cohort.match(current, state="visit_unresolved")),
            "single": len(cohort.match(extra, shared=False)),
            "shared": len(cohort.match(extra, shared=True)),
            "unique_xy_among_multiple_links": sum(r["competing"] for r in extra),
        }
    allowed = ledger["metadata_holds"] == "none_detected"
    return {
        "donor": donor,
        "therapy_label": ledger["therapy_table2"],
        "holds": ledger["metadata_holds"],
        "visits": visits,
        "policy": "hold" if not allowed else "prior_donor" if held else "unseen_donor",
        "concordant_software": cohort.joined(cohort.match(items, state="concordant"), "software"),
    }


def collect():
    require(sha(lock.LOCK) == cohort.PLAN, "Unexpected plan")
    plan = lock.check()
    protocol = load_yaml(CFG / "protocol.yaml")
    require(
        {"PECAM1", "CDH5", "CLDN5"} <= set(protocol["training"]["channels"]["rna"]),
        "Changed predictor panel",
    )
    src = hash_files(
        [
            Path("biology/extension.py"),
            OUT / "coverage.json",
            lock.LOCK,
            CFG / "biology.yaml",
            CFG / "protocol.yaml",
            Path("biology/cohort.py"),
            Path("visual_review/extract.py"),
            Path("refinement/records.py"),
        ]
    )
    report = records.receipt(OUT / "coverage.json")
    require(
        report["status"] == "verified"
        and not report["stage_ii_allowed"]
        and report["biological_estimates"] is None,
        "Wrong cohort evidence",
    )
    verify(report["outputs"])
    verify(report["sources"])
    src.update(report["outputs"])
    with (OUT / cohort.TABLES["candidates"]).open(encoding="utf-8") as f:
        ledger = list(csv.DictReader(f, delimiter="\t"))
    source = Frozen()
    panels = cohort.unique(select(source, "panels", "panel_id PECAM1 CDH5 CLDN5 CCL19"), "panel_id")
    require(
        all(cohort.flag(panels[PANEL][k]) for k in cohort.GENES)
        and not cohort.flag(panels["hSkin_v1"]["PECAM1"]),
        "Panel compatibility changed",
    )
    files = inventory(source)
    rows, paired = scan(source, files)
    all_ids = cohort.donors(ledger)
    drug = cohort.donors(cohort.match(ledger, dupilumab_label="True"))
    clear = cohort.donors(cohort.match(ledger, metadata_holds="none_detected"))
    base = [r for r in paired if r["donor"] != protocol["design"]["development_donor"]]
    eligible = [q for q in rows if q["donor"] in clear and q["state"] == "concordant"]
    single = cohort.match(eligible, shared=False)
    require(
        len(rows) == 51
        and len(all_ids) == 10
        and clear <= all_ids
        and len(clear) == 6
        and len({(r["time"], r["donor"]) for r in eligible}) == len(eligible)
        and all(
            sum(r["donor"] == q["donor"] and r["time"] == TIMES[k] for r in base)
            == int(q["outer_" + visit])
            for q in ledger
            for k, visit in zip("LNW", cohort.VISITS, strict=True)
        ),
        "Coverage changed",
    )
    scenarios = {
        "current_all": potential(base, [], all_ids, drug),
        "current_without_holds": potential(base, [], clear, drug),
        "add_single": potential(base, single, clear, drug),
        "add_shared_and_single": potential(base, eligible, clear, drug),
    }
    selected = scenarios["add_shared_and_single"]
    current = scenarios["current_without_holds"]
    require(
        selected["lesion"] >= current["lesion"]
        and selected["lesion_week12_dupilumab_label"] >= current["lesion_week12_dupilumab_label"],
        "Adding candidate visits removed existing coverage",
    )
    seen = {(q["donor"], q["time"]) for q in base}
    missing = [r for r in eligible if (r["donor"], r["time"]) not in seen]
    proposed = sorted(cohort.donors(eligible) - cohort.donors(base))
    costs = {
        "all_single": footprint(single, files),
        "all_single_and_shared": footprint(eligible, files),
        "missing_lesion": footprint(cohort.match(missing, time=TIMES["L"]), files),
        "missing_primary_visits": footprint(
            [
                r
                for r in missing
                if r["time"] == TIMES["L"] or r["time"] == TIMES["W"] and r["donor"] in drug
            ],
            files,
        ),
        "missing_primary_and_nonlesion": footprint(
            [r for r in missing if r["time"] != TIMES["W"] or r["donor"] in drug], files
        ),
    }
    state_counts = Counter(r["state"] for r in rows)
    verify(src)
    verify(source.inputs)
    return {
        "status": "verified",
        "scope": "hypothetical_inventory_only",
        "stage_ii_allowed": False,
        "deployment_allowed": False,
        "biological_estimates": None,
        "new_data_acquired": False,
        "sources": src,
        "metadata_sources": source.inputs,
        "unpaired_published_rows": len(rows),
        "screen": dict(state_counts),
        "unpaired_by_visit": {k: len(cohort.match(rows, time=t)) for k, t in TIMES.items()},
        "direct_rows_without_holds": len(eligible),
        "single_rows_without_holds": len(single),
        "new_donors_without_holds": proposed,
        "required_files": list(FILES),
        "acquisition_scenarios": costs,
        "scenarios": scenarios,
        "donors": [dossier(row, rows, base) for row in ledger],
        "lesion_minimum": plan["primary"]["minimum_donors"],
        "pair_minimum": plan["gates"]["min_treatment_pairs"],
        "missing_lesion_donors_at_ceiling": max(
            0, plan["primary"]["minimum_donors"] - selected["lesion"]
        ),
        "missing_pairs_at_ceiling": max(
            0, plan["gates"]["min_treatment_pairs"] - selected["lesion_week12_dupilumab_label"]
        ),
        "limitations": [
            "Published rows with no paired protein are inventory candidates only. The held-out baseline refers to frozen method maps.",
            "A concordant link requires the paired panel design, approved coordinate and barcode evidence, donor, time, site status and drug labels. Broad anatomical site agreement is not site matching.",
            "Single means one reported tissue section in a release region. Shared regions still need physical separation. All candidates lack independent registration, compartment and transfer QC for new use.",
            "No candidate is authorized for deployment. Independent validation, source recovery, donor exclusions, fold policy, batch checks and treatment verification precede any clinical estimate.",
            "Byte totals use the frozen Stage I inventory. They exclude new quality-control data and include shared region files once. Never sum the overlapping acquisition scenarios.",
        ],
    }


def main():
    report = collect()
    records.seal(SUMMARY, report)
    print("Metadata ceiling only", report["scenarios"]["add_shared_and_single"])


if __name__ == "__main__":
    main()
