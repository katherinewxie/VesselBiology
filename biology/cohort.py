"""Frozen metadata audit for both Stage II questions. No cell or outcome inputs."""

from __future__ import annotations

import csv
import html
import re
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import median

import pandas as pd

from arborst.common import (
    CFG,
    RES,
    RUN,
    hash_files,
    load_yaml,
    readj,
    require,
    sha,
    tsv,
    verify,
)
from refinement import records
from visual_review.extract import Frozen

from . import lock

OUT = RES / "biology"
PLAN = "cdc128d9b816f243b21f183661e53ed5ca501574492976154d0bd97fe878e294"
VISITS = {"lesion": "baseline_L", "nonlesion": "baseline_N", "week12": "week12"}
ATLAS = {
    "baseline_L": ("Lesional Baseline", "Lesional"),
    "baseline_N": ("Non-lesional Baseline", "Non-lesional"),
    "week12": ("Week 12", "Week 12"),
}
GENES = ("PECAM1", "CDH5", "CLDN5", "CCL19")
TABLES = {
    "coverage": "direction1/coverage.tsv",
    "panels": "direction1/panels.tsv",
    "candidates": "direction2/candidates.tsv",
    "inventory": "direction2/inventory.tsv",
    "overlap": "direction2/overlap.tsv",
}
# Positive column lists. Do not load cell tables, expression, marker counts,
# sampled field identities, raw tissue coordinates, results or patient outcomes.
INPUTS = {
    "published_sections": "table_id sample_raw path_raw site donor condition time panel preservation therapy replicate level block",
    "sections": "table_id donor condition time site panel_id software run slide scan section atlas_sample link_evidence level_conflict exclusion_reason",
    "section_map": "table_id donor condition time section bundle panel_id site preservation level_conflict replicate_label_conflict",
    "cohort": "donor block time condition site therapy_table2 therapy_atlas atlas_time_conflict block_conflict section_records n_table_rows n_replicates paired_site_verified stage2_eligible donor_label_conflict donor_hold",
    "therapy": "donor therapy_table2 therapy_atlas triad_present block_hold time_hold donor_hold drug_candidate eligible",
    "global_crosswalk": "bundle donor_atlas donor_raw consistent group_supported quarantine",
    "atlas_samples": "sample donor timepoint drug site_status",
    "bundles": "bundle run slide scan panel_id segmenter software experiment_status",
    "physical_sections": "section donor condition time bundle slide scan atlas_sample verified handoff role donor_conflict level_resolved tissue_um2 dermis_proxy_um2",
    "region_qc": "bundle panel_id pass_xy pitch_um",
    "panels": "panel_id gene_count PECAM1 CDH5 CLDN5 CCL19",
    "panel_gene_qc": "panel_id gene measured bundle scope",
    "classes": "group permitted_as_mask",
    "folds": "section donor time condition design role fold shared_scan shared_bundle",
    "field_frame": "section primary_eligible valid_um2 depth_basis depth_um",
    "results/registration_qc": "section donor condition time role scan status passing tissue_um2 dermis_um2 valid_um2 valid_dermis_um2 tre_p90_um n_manual n_audit",
    "results/field_coverage": "section donor role dermis_um2 domain_um2 frame_um2 frame_n primary_n challenge_n primary_um2",
    "results/metrics/frozen_predictions": "section donor role design fold method variant",
}


def flag(value):
    require(value in ("True", "False"), "Missing or invalid audit flag")
    return value == "True"


def unique(rows, key):
    indexed = {row[key]: row for row in rows}
    require(len(indexed) == len(rows) and "" not in indexed, f"Duplicate or empty {key}")
    return indexed


def joined(rows, key):
    return "|".join(sorted({r[key] for r in rows if r[key]}))


def match(rows, **values):
    return [r for r in rows if all(r[k] == v for k, v in values.items())]


def metadata(parent):
    tables = {}
    for name, columns in INPUTS.items():
        path = (name if "/" in name else "manifests/" + name) + ".tsv"
        with parent.source(path).open(encoding="utf-8", newline="") as stream:
            raw = csv.DictReader(stream, delimiter="\t")
            keys = columns.split()
            require(set(keys) <= set(raw.fieldnames), f"Unexpected schema {name}")
            tables[name.split("/")[-1]] = [{k: row[k] for k in keys} for row in raw]
    return tables


def confirm_publication(parent, published):
    """Recheck the treatment column and the sampling inventory in the pinned supplement."""
    import pymupdf

    hashes = readj(parent.source("manifests/sources.json"))
    paper = parent.source("data/raw/catalog/paper.html", hashes["paper.html"]["sha256"])
    supplement = parent.source("data/raw/catalog/supplement.pdf", hashes["supplement.pdf"]["sha256"])
    # Restrict the article check to processing metadata under these Methods headings.
    article = paper.read_text(encoding="utf-8")
    for heading, expected in (
        ("Human tissue samples", ("6-mm punch biopsies", "24 patients", "fresh-frozen")),
        ("Xenium", ("10-µm sections", "5-µm sections", "Xenium Multi-Tissue Stain Mix")),
    ):
        part = re.search(rf"<h[234][^>]*>{heading}</h[234]>(.*?)(?=<h[234])", article, flags=re.DOTALL)
        require(part is not None, "Missing Methods heading")
        text = " ".join(html.unescape(re.sub("<[^>]*>", "", part[1])).split())
        require(all(term in text for term in expected), "Methods tissue processing changed")
    published = unique(published, "table_id")

    def normalize(s):
        return "".join(s.split())

    seen = set()
    pymupdf._layout_enabled = False
    with pymupdf.open(supplement) as doc:
        page = doc[45]
        tabs = page.find_tables().tables
        require(len(tabs) == 1, "Wrong treatment table")
        # Read only the public donor and exposure columns from Table 2.
        rows = [
            tuple(normalize(page.get_text("text", clip=box)) for box in row.cells[:2])
            for row in tabs[0].rows
        ]
        require(rows[0] == ("SangerID", "Treatment"), "Unexpected treatment headings")
        drugs = dict(rows[1:])
        require(len(drugs) == len(rows) - 1, "Nonunique exposure records")
        for page_number in range(47, 56):
            page = doc[page_number - 1]
            tabs = page.find_tables().tables
            require(len(tabs) == 1, "Wrong sampling table")
            keys = ("sample_raw", "path_raw", "site", "donor", "condition", "panel", "preservation")
            for i, row in enumerate(tabs[0].extract(), 1):
                if normalize(row[0] or "") == "sample_id":
                    continue
                key = f"T3p{page_number}r{i:02}"
                ref = published[key]
                require(
                    all(
                        normalize(col or "") == normalize(ref[k])
                        for k, col in zip(keys, row, strict=True)
                    )
                    and normalize(ref["therapy"]) == drugs.get(ref["donor"], ""),
                    "Treatment or sampling record differs from supplement",
                )
                seen.add(key)
    require(len(seen) == 151 and seen == set(published), "Missing Table 3 rows")
    return drugs


def check_sections(tables):
    paper = unique(tables["published_sections"], "table_id")
    linked = unique(tables["sections"], "table_id")
    require(set(linked) == set(paper), "Missing publication links")
    for key, row in linked.items():
        require(
            all(row[k] == paper[key][k] for k in ("donor", "time", "condition", "site")),
            "Changed publication metadata",
        )
    covered = []
    for row in tables["cohort"]:
        ids = row["section_records"].split("|")
        covered.extend(ids)
        members = [paper[k] for k in ids]
        require(
            len(ids) == int(row["n_table_rows"])
            and sum(flag(p["replicate"]) for p in members) == int(row["n_replicates"])
            and joined(members, "site") == row["site"]
            and all(row[k] == p[k] for p in members for k in ("donor", "time", "condition", "block"))
            and not flag(row["paired_site_verified"])
            and not flag(row["stage2_eligible"]),
            "Unexpected biopsy or authorization state",
        )
    require(sorted(covered) == sorted(paper), "Table 3 is not partitioned by cohort keys")


def held_out(tables, physical, development):
    folds = match(tables["folds"], design="LODO")
    test = unique(match(folds, role="test"), "section")
    require(
        set(test) == {s for s, r in physical.items() if r["role"] == "outer_candidate"}
        and len(test) == 20
        and len({r["donor"] for r in test.values()}) == 8
        and all(r["role"] == "development" for r in folds if r["donor"] == development),
        "Wrong donor-excluded inventory",
    )
    for s, r in test.items():
        scoped = match(folds, fold=r["fold"], donor=r["donor"])
        require(
            all(r[k] == physical[s][k] for k in ("donor", "time", "condition"))
            and all(a["role"] == "test" for a in scoped)
            and {a["section"] for a in scoped}
            == {k for k, v in test.items() if v["donor"] == r["donor"]},
            "Donor split across selection and testing or across test folds",
        )
    for method in ("A", "B", "C"):
        maps = unique(
            match(
                tables["frozen_predictions"], design="LODO", role="test", variant="base", method=method
            ),
            "section",
        )
        require(
            set(maps) == set(test)
            and all(maps[s][k] == test[s][k] for s in test for k in ("donor", "fold")),
            "Missing a frozen comparator or mismatched test donor",
        )
    return test


def physical_inputs(tables, development):
    physical = unique(tables["physical_sections"], "section")
    registered = unique(tables["registration_qc"], "section")
    coverage = unique(tables["field_coverage"], "section")
    bundles = unique(tables["bundles"], "bundle")
    region = unique(tables["region_qc"], "bundle")
    atlas = unique(tables["atlas_samples"], "sample")
    excluded = {r["bundle"] for r in tables["global_crosswalk"] if flag(r["quarantine"])}
    test = held_out(tables, physical, development)
    require(
        len(physical) == 29
        and len(registered) == 28
        and set(registered) == set(coverage) == {s for s, r in physical.items() if flag(r["handoff"])}
        and {r["bundle"] for r in physical.values()} == set(region),
        "Physical and registered inventories disagree",
    )
    windows = defaultdict(list)
    for row in tables["field_frame"]:
        if flag(row["primary_eligible"]):
            require(row["depth_basis"] == "epithelial", "Unexpected depth basis")
            windows[row["section"]].append(row)
    require(set(windows) <= set(registered), "Out-of-scope sampling window")
    output = []
    for s, r in physical.items():
        bundle = r["bundle"]
        b, q = bundles[bundle], region[bundle]
        links = match(tables["section_map"], section=s)
        require(
            links
            and all(row[k] == r[k] for row in links for k in ("donor", "time", "condition", "bundle"))
            and b["scan"] == r["scan"]
            and b["slide"] == r["slide"]
            and b["experiment_status"] == "verified"
            and q["panel_id"] == b["panel_id"]
            and flag(q["pass_xy"])
            and flag(r["verified"])
            and flag(r["donor_conflict"]) == (bundle in excluded) == (s not in registered),
            "Physical identity or region quality check failed",
        )
        item = {**r, **{k: b[k] for k in ("run", "panel_id", "segmenter", "software")}}
        item.update(
            level_dispute=any(
                flag(l["level_conflict"]) or flag(l["replicate_label_conflict"]) for l in links
            ),
            preservation=joined(links, "preservation"),
            atlas_drug=atlas.get(r["atlas_sample"], {}).get("drug", ""),
            atlas_time=atlas.get(r["atlas_sample"], {}).get("timepoint", ""),
            outer=s in test,
            fold=test.get(s, {}).get("fold", ""),
            shared_scan=flag(test[s]["shared_scan"]) if s in test else False,
            shared_region=flag(test[s]["shared_bundle"]) if s in test else False,
        )
        if s in registered:
            g, f = registered[s], coverage[s]
            expected = "outer" if s in test else "development"
            require(
                all(r[k] == g[k] for k in ("donor", "time", "condition", "scan", "tissue_um2"))
                and g["status"] == "local_support"
                and flag(g["passing"])
                and g["role"] == expected
                and f["donor"] == r["donor"]
                and f["role"] == r["role"]
                and f["domain_um2"] == g["valid_dermis_um2"]
                and f["dermis_um2"] == g["dermis_um2"] == r["dermis_proxy_um2"]
                and len(windows[s]) == int(f["frame_n"])
                and sum(int(w["valid_um2"]) for w in windows[s]) == int(f["frame_um2"]),
                "Coverage or registration mismatch",
            )
            item.update(
                {
                    k: int(g[k])
                    for k in ("dermis_um2", "valid_um2", "valid_dermis_um2", "n_manual", "n_audit")
                }
            )
            item.update({k: int(f[k]) for k in ("frame_um2", "primary_n", "challenge_n", "primary_um2")})
            item.update(depth=[float(w["depth_um"]) for w in windows[s]], tre=float(g["tre_p90_um"]))
        output.append(item)
    return output


def registered(rows):
    return [r for r in rows if flag(r["handoff"])]


def outer(rows):
    return [r for r in rows if r["outer"]]


def donors(rows):
    return {r["donor"] for r in rows}


def technical(rows):
    """Technical counts on held-out sections only. Frame windows precede sampling."""
    valid = sum(r["valid_dermis_um2"] for r in rows)
    dermis = sum(r["dermis_um2"] for r in rows)
    depths = list(chain.from_iterable(r["depth"] for r in rows))
    return {
        "outer_sections": len(rows),
        "outer_donors": len(donors(rows)),
        "resolved_levels": sum(flag(r["level_resolved"]) for r in rows),
        "level_or_repeat_disputes": sum(r["level_dispute"] for r in rows),
        "direct_atlas_drug_sections": sum(bool(r["atlas_drug"]) for r in rows),
        "direct_atlas_time_sections": sum(bool(r["atlas_time"]) for r in rows),
        "slides": len({r["slide"] for r in rows}),
        "runs": len({r["run"] for r in rows}),
        "scans": len({r["scan"] for r in rows}),
        "panels": joined(rows, "panel_id"),
        "software": joined(rows, "software"),
        "preservation": joined(rows, "preservation"),
        "shared_scan_sections": sum(r["shared_scan"] for r in rows),
        "shared_region_sections": sum(r["shared_region"] for r in rows),
        "tissue_um2": sum(int(r["tissue_um2"]) for r in rows),
        "valid_tissue_um2": sum(r["valid_um2"] for r in rows),
        "dermis_um2": dermis,
        "registered_dermis_um2": valid,
        "supported_fraction": valid / dermis if dermis else None,
        "frame_um2": sum(r["frame_um2"] for r in rows),
        "frame_windows": len(depths),
        "median_field_depth_um": median(depths) if depths else None,
        "primary_fields": sum(r["primary_n"] for r in rows),
        "primary_um2": sum(r["primary_um2"] for r in rows),
        "challenge_fields": sum(r["challenge_n"] for r in rows),
        "max_section_p90_registration_um": max((r["tre"] for r in rows), default=None),
    }


def inventory(paper, sections):
    reg = registered(sections)
    nonempty = [r for r in paper if r["level"]]
    return {
        "published_rows": len(paper),
        "published_donors": len(donors(paper)),
        "provisional_biopsies": len({(r["block"], r["time"]) for r in paper}),
        "numbered_rows": len(nonempty),
        "distinct_numbered_levels": len({(r["block"], r["time"], r["level"]) for r in nonempty}),
        "unnumbered_rows": len(paper) - len(nonempty),
        "replicate_rows": sum(flag(r["replicate"]) for r in paper),
        "physical_sections": len(sections),
        "physical_donors": len(donors(sections)),
        "excluded_sections": len(sections) - len(reg),
        "registered_sections": len(reg),
        "registered_donors": len(donors(reg)),
        "development_sections": len(match(reg, role="development")),
        **technical(outer(sections)),
    }


def by_condition(tables, sections):
    paper = tables["published_sections"]
    rows = []
    for condition in sorted({p["condition"] for p in paper}):
        sample = match(paper, condition=condition)
        crop = match(sections, condition=condition)
        metrics = inventory(sample, crop)
        rows.append(
            {
                "condition": condition,
                "time": joined(sample, "time"),
                **metrics,
                "biological_eligibility": "not_qualified",
            }
        )
    require(
        sum(r["published_rows"] for r in rows) == len(paper)
        and sum(r["physical_sections"] for r in rows) == len(sections),
        "Unaccounted sampling condition",
    )
    return rows


def panel_support(tables, sections):
    panels = unique(tables["panels"], "panel_id")
    source = unique(tables["bundles"], "bundle")
    qc = tables["panel_gene_qc"]
    require(set(panels) == {r["panel_id"] for r in source.values()}, "Missing panel design")
    output = []
    for name, info in sorted(panels.items()):
        paired = {r["bundle"] for r in sections if r["panel_id"] == name}
        meta = match(tables["sections"], panel_id=name)
        controls = match(qc, panel_id=name)
        for gene in GENES:
            checks = match(controls, gene=gene)
            require(
                checks
                and all(flag(c["measured"]) == flag(info[gene]) for c in checks)
                and {r["bundle"] for r in checks if r["scope"] == "paired"} == paired,
                "Panel measurement status conflicts with frozen QC",
            )
        output.append(
            {
                "panel_id": name,
                "genes": int(info["gene_count"]),
                **{g: flag(info[g]) for g in GENES},
                "metadata_rows": len(meta),
                "candidate_visit_rows": sum(r["time"] in ATLAS for r in meta),
                "raw_regions": len(match(tables["bundles"], panel_id=name)),
                "qc_regions": len({c["bundle"] for c in controls}),
                "qc_scope": joined(controls, "scope"),
                "paired_regions": len(paired),
                "outer_sections": len(match(outer(sections), panel_id=name)),
                "registered_sections": len(match(registered(sections), panel_id=name)),
            }
        )
    return output


def conflict_flags(donor, tables):
    """Reconstruct broad donor holds independently of the disposition text."""
    paper = match(tables["published_sections"], donor=donor)
    linked = {r["block"] for r in paper}
    conflict_times = set()
    for key in linked:
        times = {r["time"] for r in paper if r["block"] == key}
        if len(times) > 1:
            conflict_times.update(times)
    atlas = match(tables["atlas_samples"], donor=donor)
    swapped = sum(
        (r["site_status"], r["timepoint"])
        in {("Lesional", "Non-lesional Baseline"), ("Non-lesional", "Lesional Baseline")}
        for r in atlas
    )
    conflicted = set()
    for r in tables["global_crosswalk"]:
        quarantine = flag(r["group_supported"]) and not flag(r["consistent"])
        require(flag(r["quarantine"]) == quarantine, "Changed crosswalk disposition")
        if quarantine:
            conflicted.update(r["donor_raw"].split(";"))
            conflicted.add(r["donor_atlas"])
    holds = []
    if conflict_times:
        holds.append("block_reuse")
    if swapped:
        holds.append("atlas_baseline_reversal")
    if donor in conflicted:
        holds.append("identity_quarantine")
    require(
        all(
            flag(r["donor_hold"]) == bool(holds)
            and flag(r["donor_label_conflict"]) == (donor in conflicted)
            and flag(r["atlas_time_conflict"]) == bool(swapped)
            for r in match(tables["cohort"], donor=donor)
        ),
        "Frozen donor conflict disagrees with reconstructed evidence",
    )
    return holds, sorted(conflict_times), swapped


def atlas_status(rows, visit):
    """Evaluate time and site status at donor level, without borrowing from another visit."""
    expected_time, expected_site = ATLAS[visit]
    target = [q for q in rows if q["timepoint"] == expected_time]
    if not target:
        return "missing_visit"
    if any(q["site_status"] != expected_site for q in target):
        return "site_status_mismatch"
    return "concordant_donor_label"


def candidates(tables, sections, treatment, plan):
    ledger = unique(tables["therapy"], "donor")
    ids = sorted([*plan["direction2"]["candidates"], *plan["direction2"]["other_therapy"]])
    require(len(ids) == 10 and ids == sorted(ledger), "Different Stage II candidate set")
    result, detail = [], []
    for d in ids:
        raw = ledger[d]
        paper = match(tables["published_sections"], donor=d)
        direct = match(tables["atlas_samples"], donor=d)
        crops = match(sections, donor=d)
        held = outer(crops)
        drug = treatment[d]
        atlas_drug = joined(direct, "drug")
        dupilumab = drug == atlas_drug == "Dupilumab"
        flags, times, swapped = conflict_flags(d, tables)
        visits = {r["time"] for r in paper}
        full = set(VISITS.values()) <= visits
        require(
            drug == raw["therapy_table2"]
            and atlas_drug == raw["therapy_atlas"]
            and flag(raw["drug_candidate"]) == dupilumab
            and (d in plan["direction2"]["candidates"]) == dupilumab
            and (dupilumab or drug.lower() == plan["direction2"]["other_therapy"][d])
            and flag(raw["triad_present"]) == full
            and flag(raw["block_hold"]) == bool(times)
            and flag(raw["time_hold"]) == bool(swapped)
            and flag(raw["donor_hold"]) == ("identity_quarantine" in flags)
            and not flag(raw["eligible"]),
            "Frozen treatment ledger and study metadata disagree",
        )
        counts = {}
        atlas = {}
        for key, visit in VISITS.items():
            survey = match(paper, time=visit)
            records = match(tables["sections"], donor=d, time=visit)
            local = match(crops, time=visit)
            status = atlas_status(direct, visit)
            atlas[key] = status
            current = inventory(survey, local)
            counts[key] = current["outer_sections"]
            detail.append(
                {
                    "donor": d,
                    "visit": key,
                    "published_site": joined(survey, "site"),
                    "published_panel_designs": joined(records, "panel_id"),
                    "atlas_donor_visit": status,
                    "published_no_protein_rows": len(
                        match(records, exclusion_reason="no_paired_protein")
                    ),
                    "ambiguous_release_rows": sum(
                        "ambiguous_release" in r["link_evidence"] for r in records
                    ),
                    "direct_atlas_timed_registered": sum(
                        bool(r["atlas_time"]) for r in registered(local)
                    ),
                    **current,
                }
            )
        main = [r for r in held if r["time"] in ("baseline_L", "week12")]
        live_pair = counts["lesion"] > 0 and counts["week12"] > 0

        def single(k, rows=main, paired=live_pair):
            return len({r[k] for r in rows}) == 1 if paired else None

        reasons = flags.copy()
        if not dupilumab:
            reasons.append("other_therapy")
        if d == plan["development"]:
            reasons.append("development_only")
        for key in ("lesion", "week12"):
            if not counts[key]:
                reasons.append("no_outer_" + key)
            if atlas[key] != "concordant_donor_label":
                reasons.append("atlas_" + key + "_" + atlas[key])
        reasons.extend(
            [
                "exposure_unverified",
                "site_match_unverified",
                "timing_unverified",
                "batch_effect_unresolved",
                "measurements_pending",
            ]
        )
        result.append(
            {
                "donor": d,
                "therapy_table2": drug,
                "therapy_atlas": atlas_drug,
                "dupilumab_label": dupilumab,
                "published_triad": full,
                "published_site": joined([r for r in paper if r["time"] in ATLAS], "site"),
                "other_published_times": "|".join(sorted(visits - set(ATLAS))),
                "metadata_holds": "|".join(flags) or "none_detected",
                "block_conflict_visits": "|".join(times),
                "reversed_atlas_baseline_rows": swapped,
                "atlas_week12": atlas["week12"],
                **{"outer_" + k: n for k, n in counts.items()},
                "outer_lesion_week12": live_pair,
                "outer_lesion_week12_dupilumab_label": live_pair and dupilumab,
                "same_fold": single("fold"),
                "same_run": single("run"),
                "same_slide": single("slide"),
                "same_scan": single("scan"),
                "same_panel": single("panel_id"),
                "same_software": single("software"),
                "same_preservation": single("preservation"),
                "paired_site_verified": False,
                "actual_exposure_verified": False,
                "timing_verified": False,
                "baseline_untreated_verified": False,
                "biological_eligibility": False,
                "primary_pair_holds": "|".join(reasons),
            }
        )
    return result, detail


def overlap(paper, sections, ledger):
    """Intersect records per contrast. The primary L/W pair never requires N."""
    conditions = {
        "lesion": ("baseline_L",),
        "nonlesion": ("baseline_N",),
        "week12": ("week12",),
        "lesion_week12": ("baseline_L", "week12"),
        "lesion_nonlesion": ("baseline_L", "baseline_N"),
        "nonlesion_week12": ("baseline_N", "week12"),
        "legacy_triad": ("baseline_L", "baseline_N", "week12"),
    }
    stages = {
        "published": paper,
        "physical": sections,
        "registered": registered(sections),
        "outer": outer(sections),
    }
    all_ids = donors(ledger)
    drug = donors(match(ledger, dupilumab_label=True))
    unflagged = donors(match(ledger, metadata_holds="none_detected"))
    rows = []
    for contrast, times in conditions.items():
        counts = {"contrast": contrast}
        for stage, inputs in stages.items():
            ids = set.intersection(all_ids, *(donors(match(inputs, time=visit)) for visit in times))
            counts[stage] = len(ids)
            counts[stage + "_dupilumab_label"] = len(ids & drug)
            counts[stage + "_without_donor_hold"] = len(ids & unflagged)
            counts[stage + "_dupilumab_label_without_donor_hold"] = len(ids & unflagged & drug)
        rows.append({**counts, "qualified_donors": 0})
    return rows


def summary(t, tables, sections, plan, decision, reader, atlas_source):
    roster = tables["candidates"]
    matrix = unique(tables["overlap"], "contrast")
    baseline = matrix["lesion"]
    pair = matrix["lesion_week12"]
    paired = match(roster, outer_lesion_week12=True)
    publication = t["published_sections"]
    require(
        len(paired) == pair["outer"]
        and len(match(paired, dupilumab_label=True)) == pair["outer_dupilumab_label"]
        and len(publication) == 151
        and len(donors(publication)) == 24
        and not any(r["biological_eligibility"] for r in roster),
        "Unexpected donor support",
    )
    outside = [r for r in publication if r["time"] not in ATLAS]
    primary = outer(match(sections, time="baseline_L"))
    counts = Counter(
        r["group"] for r in t["classes"] if r["group"] in {"T_cell", "dendritic", "fibroblast"}
    )
    require(
        counts.keys() == {"T_cell", "dendritic", "fibroblast"}
        and all(not flag(r["permitted_as_mask"]) for r in t["classes"] if r["group"] in counts),
        "Unexpected class dictionary",
    )
    return {
        "status": "verified",
        "scope": "stage_ii_metadata_and_technical_coverage_only",
        "stage_ii_allowed": False,
        "deployment_allowed": False,
        "biological_estimates": None,
        "outcome_data_accessed": False,
        "reader_status": reader["status"],
        "independent_reads": reader["verified_reads"],
        "policy_donors_selected": decision["policy_donors_selected"],
        "source_study": {
            "doi": "10.1038/s41591-026-04738-3",
            "archive": "S-BIAD3788",
            "supplement": "Table 2 exposure columns p. 46 and Table 3 sampling records pp. 47–55",
            "atlas_revision": atlas_source["portal_revision"],
            "atlas_metadata_rows": len(t["atlas_samples"]),
            "published_rows": len(publication),
            "published_donors": len(donors(publication)),
            "provisional_biopsies": len(t["cohort"]),
            "sampling": "6 mm punch. Fresh-frozen AD and psoriasis sections 10 µm thick. FFPE healthy sections 5 µm thick.",
            "outside_window_rows": len(outside),
            "outside_window_by_time": dict(Counter(r["time"] for r in outside)),
        },
        "technical": {
            "physical_sections": len(sections),
            "registered_sections": len(registered(sections)),
            "development_sections": len(match(sections, role="development")),
            "quarantined_sections": len(match(sections, role="exclude")),
            "registered_donors": len(donors(registered(sections))),
            "outer": technical(outer(sections)),
            "frozen_base_maps_per_method": len(outer(sections)),
            "methods": ["A", "B", "C"],
            "held_out_same_donor_across_visits": True,
            "manual_registration_anchors": sum(r["n_manual"] for r in registered(sections)),
            "segmenter": joined(outer(sections), "segmenter"),
            "class_dictionary_entries": dict(counts),
            "panel_availability": "Panel annotation and measured flags only. No gene abundance or cell identities examined.",
        },
        "direction1": {
            "baseline_lesion": technical(primary),
            "baseline_lesion_donors": baseline["outer"],
            "baseline_lesion_donors_without_donor_hold": baseline["outer_without_donor_hold"],
            "baseline_lesion_independently_untreated_verified": 0,
            "baseline_nonlesion_donors": matrix["nonlesion"]["outer"],
            "matched_baseline_donors": matrix["lesion_nonlesion"]["outer"],
            "minimum_donors": plan["primary"]["minimum_donors"],
            "qualified_donors": 0,
            "interpretation": "Baseline AD coverage counts all therapies. Independent evidence of untreated status is absent. Unknown exposure is not an exclusion based on subsequent drug choice.",
        },
        "direction2": {
            "published_triad_donors": matrix["legacy_triad"]["published"],
            "dupilumab_labels": len(match(roster, dupilumab_label=True)),
            "dupilumab_labels_without_donor_hold": pair["published_dupilumab_label_without_donor_hold"],
            "other_therapy": plan["direction2"]["other_therapy"],
            "identity_or_time_hold_donors": sorted(
                r["donor"] for r in roster if r["metadata_holds"] != "none_detected"
            ),
            "outer_week12_donors": matrix["week12"]["outer"],
            "outer_lesion_week12_donors": pair["outer"],
            "outer_lesion_week12_ids": sorted(donors(paired)),
            "outer_lesion_week12_dupilumab_label": pair["outer_dupilumab_label"],
            "outer_lesion_week12_dupilumab_ids": sorted(donors(match(paired, dupilumab_label=True))),
            "outer_legacy_triads": matrix["legacy_triad"]["outer"],
            "primary_requires_nonlesion": False,
            "same_slide_pairs": len(match(paired, same_slide=True)),
            "same_run_pairs": len(match(paired, same_run=True)),
            "same_scan_pairs": len(match(paired, same_scan=True)),
            "same_fold_pairs": len(match(paired, same_fold=True)),
            "minimum_pairs": plan["gates"]["min_treatment_pairs"],
            "verified_exposure_site_time_pairs": 0,
            "qualified_pairs": 0,
        },
        "limitations": [
            "The same broad site description does not establish matched lesional sites, delivered treatment, baseline washout, adherence or exact elapsed time.",
            "The atlas drug label is donor-level corroboration only. Validation samples lack direct drug and time annotations.",
            "Slides, scans and folds can coincide within a pair without establishing separable batch, collection and processing effects.",
            "A table entry, region, physical component, registered section and held-out map are different units. Crop availability outside the frozen inventory was not inferred.",
            "The Stage I cohort gate retained its matched triad scope. Stage II counts lesion and week 12 independently from non-lesional coverage. Neither inventory authorizes inference.",
            "Provisional tissue masks and proxy epithelial depths need independent QC. Registered area precedes vessel-interior and downstream eligibility exclusions.",
            "The class dictionary and gene panel cannot establish independent identities, measured expression, outcome support, or validated contrasts.",
        ],
    }


def collect():
    require(sha(lock.LOCK) == PLAN, "Changed Stage II plan receipt")
    plan = lock.check()
    original = load_yaml(CFG / "protocol.yaml")
    plan = {**plan, "development": original["design"]["development_donor"]}
    require(
        plan["direction2"]["primary"] == ["week12", "lesion"]
        and "non-lesional" in original["decision"]["treatment_scope"],
        "The pair and the historical qualification scope must remain separate",
    )
    parent = Frozen()
    decision = readj(parent.source("results/decision.json"))
    reader = readj(parent.source("results/reader_status.json"))
    atlas_source = readj(parent.source("manifests/atlas_source.json"))
    endpoints = set(plan["qualification"]["direction1"]) | set(plan["qualification"]["direction2"])
    require(
        not decision["stage_ii_allowed"]
        and not decision["deployment_allowed"]
        and reader["verified_reads"] == 0
        and reader["status"] == "pending"
        and all(decision["endpoints"][k]["status"] == "pending" for k in endpoints)
        and decision["policy_donors_selected"] == 0,
        "This audit describes the frozen unqualified release only",
    )
    src = {
        **readj(lock.LOCK)["inputs"],
        **hash_files(
            [
                lock.LOCK,
                Path("biology/cohort.py"),
                Path("refinement/records.py"),
                Path("visual_review/extract.py"),
                *(RUN / f"{j:02d}.json" for j in range(1, 8)),
            ]
        ),
    }
    t = metadata(parent)
    therapy = confirm_publication(parent, t["published_sections"])
    check_sections(t)
    physical = physical_inputs(t, plan["development"])
    selected, details = candidates(t, physical, therapy, plan)
    results = {
        "coverage": by_condition(t, physical),
        "panels": panel_support(t, physical),
        "candidates": selected,
        "inventory": details,
        "overlap": overlap(t["published_sections"], physical, selected),
    }
    report = summary(t, results, physical, plan, decision, reader, atlas_source)
    verify(src)
    verify(parent.inputs)
    report.update(sources=src, metadata_sources={k: v for k, v in parent.inputs.items() if k not in src})
    return report, results


def main():
    report, tables = collect()
    paths = []
    for name, relative in TABLES.items():
        path = OUT / relative
        rows = tables[name]
        require(rows and all(r.keys() == rows[0].keys() for r in rows), "Invalid public table")
        tsv(pd.DataFrame(rows, dtype=object), path)
        paths.append(path)
    records.seal(OUT / "coverage.json", {**report, "outputs": hash_files(paths)})
    print(
        "Verified metadata only",
        report["direction1"]["baseline_lesion_donors"],
        "lesional donors and",
        report["direction2"]["outer_lesion_week12_dupilumab_label"],
        "donor-labeled treatment pairs on held-out maps. No biological estimates.",
    )


if __name__ == "__main__":
    main()
