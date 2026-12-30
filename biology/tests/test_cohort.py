"""Independent checks on the portable cohort audit plus small synthetic metadata."""

import csv
import hashlib
import json
import re
from collections import Counter

import pytest

from biology import cohort


@pytest.fixture(scope="module")
def data():
    doc = json.loads((cohort.OUT / "coverage.json").read_bytes())
    seal = doc.pop("digest")
    assert hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest() == seal
    assert doc["outputs"].keys() == {str(cohort.OUT / p) for p in cohort.TABLES.values()}
    rows = {}
    for name, rel in cohort.TABLES.items():
        p = cohort.OUT / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == doc["outputs"][str(p)]
        with p.open(encoding="utf-8", newline="") as f:
            rows[name] = list(csv.DictReader(f, delimiter="\t"))
    return doc, rows


def test_primary_requires_lesion_and_week12_independently_of_nonlesion():
    subjects = [
        {"donor": d, "metadata_holds": "none_detected", "dupilumab_label": d != "C"} for d in "ABC"
    ]
    rows = [
        {"donor": donor, "time": t, "handoff": "True", "outer": True}
        for donor, times in [
            ("A", ["baseline_L", "baseline_L", "week12"]),
            ("B", ["baseline_L", "remission", "relapse", "postRx_other", "baseline_N"]),
            ("C", ["week12", "baseline_N", "baseline_L"]),
        ]
        for t in times
    ]
    matrix = cohort.unique(cohort.overlap(rows, rows, subjects), "contrast")
    assert matrix["lesion"]["outer"] == 3
    assert matrix["week12"]["outer"] == 2
    assert matrix["lesion_week12"]["outer"] == 2
    assert matrix["lesion_week12"]["outer_dupilumab_label"] == 1
    assert matrix["legacy_triad"]["outer_dupilumab_label"] == 0
    assert matrix["lesion_nonlesion"]["outer"] == 2


def test_visit_missingness_and_site_status_conflict():
    bad = [{"timepoint": "Lesional Baseline", "site_status": "Non-lesional"}]
    assert cohort.atlas_status(bad, "baseline_L") == "site_status_mismatch"
    assert cohort.atlas_status(bad, "baseline_N") == "missing_visit"
    assert cohort.atlas_status(bad, "week12") == "missing_visit"
    assert (
        cohort.atlas_status([{"timepoint": "Week 12", "site_status": "Week 12"}], "week12")
        == "concordant_donor_label"
    )
    assert (
        cohort.atlas_status([{"timepoint": "", "site_status": "3D_Week12"}], "week12") == "missing_visit"
    )
    with pytest.raises(ValueError, match="flag"):
        cohort.flag("")
    with pytest.raises(ValueError, match="Duplicate"):
        cohort.unique([{"section": "x"}, {"section": "x"}], "section")


def test_independent_conflicts_propagate_to_both_donors():
    tables = {
        "published_sections": [
            {"donor": "A", "time": v, "block": "same"} for v in ["baseline_L", "week12"]
        ],
        "atlas_samples": [
            {"donor": "B", "timepoint": "Non-lesional Baseline", "site_status": "Lesional"}
        ],
        "global_crosswalk": [
            {
                "donor_raw": "A",
                "donor_atlas": "B",
                "consistent": "False",
                "quarantine": "True",
                "group_supported": "True",
            }
        ],
        "cohort": [
            {
                "donor": d,
                "donor_label_conflict": "True",
                "donor_hold": "True",
                "atlas_time_conflict": str(d == "B"),
            }
            for d in "AB"
        ],
    }
    a, b = [cohort.conflict_flags(k, tables) for k in "AB"]
    assert a == (["block_reuse", "identity_quarantine"], ["baseline_L", "week12"], 0)
    assert b == (["atlas_baseline_reversal", "identity_quarantine"], [], 1)
    tables["global_crosswalk"][0]["quarantine"] = "False"
    with pytest.raises(ValueError, match="crosswalk"):
        cohort.conflict_flags("A", tables)


def test_held_out_release_and_metadata_only_scope(data):
    doc, tables = data
    assert doc["status"] == "verified" and doc["biological_estimates"] is None
    assert not any(
        doc[k]
        for k in (
            "stage_ii_allowed",
            "deployment_allowed",
            "outcome_data_accessed",
            "independent_reads",
            "policy_donors_selected",
        )
    )
    assert doc["sources"]["runs/biology/plan.json"] == cohort.PLAN
    private = doc["metadata_sources"]
    assert {
        "data/raw/catalog/supplement.pdf",
        "data/raw/catalog/paper.html",
        "manifests/atlas_samples.tsv",
        "manifests/field_frame.tsv",
        "results/registration_qc.tsv",
        "results/metrics/frozen_predictions.tsv",
    } <= private.keys()
    assert all("cells.parquet" not in k and "field_linkage" not in k for k in private)
    forbidden = {
        "section",
        "biopsy_id",
        "block",
        "region",
        "assay_id",
        "bundle",
        "atlas_sample",
        "cell_id",
        "sample",
        "sample_raw",
        "table_id",
        "path",
        "run",
        "scan",
        "slide",
        "field_id",
        "profile_id",
        "n_t",
        "n_immune",
        "n_ccl19",
        "gene_count",
    }
    for rows in tables.values():
        assert forbidden.isdisjoint(rows[0])
        assert not re.search(r"(?:R\d{5}C\d|X00\d{5}|BK\d+-[A-Z]\d)", json.dumps(rows))
    for name in ("atlas_samples", "panel_gene_qc", "field_frame"):
        assert not (
            {"n_cells", "n_q20", "hint_tear_like", "field_id", "challenge", "sample_id"}
            & set(cohort.INPUTS[name].split())
        )


def test_published_physical_registered_and_held_out_counts(data):
    doc, tables = data
    rows = cohort.unique(tables["coverage"], "condition")
    assert len(rows) == 11
    assert [
        sum(int(r[k]) for r in rows.values())
        for k in (
            "published_rows",
            "physical_sections",
            "registered_sections",
            "outer_sections",
            "primary_fields",
            "challenge_fields",
        )
    ] == [151, 29, 28, 20, 144, 64]
    assert (
        sum(int(r["registered_dermis_um2"]) for r in rows.values())
        == doc["technical"]["outer"]["registered_dermis_um2"]
        == 79332971
    )
    for key, expected in [
        ("AD_Lesional", (30, 16, 15, 7, 8, 5)),
        ("AD_Non-lesional", (15, 1, 1, 1, 0, 0)),
        ("AD_Week 12", (25, 2, 2, 0, 2, 2)),
        ("AD_Relapse", (8, 4, 4, 0, 4, 1)),
        ("PSO_Non-lesional", (38, 6, 6, 0, 6, 2)),
    ]:
        assert (
            tuple(
                int(rows[key][k])
                for k in (
                    "published_rows",
                    "physical_sections",
                    "registered_sections",
                    "development_sections",
                    "outer_sections",
                    "outer_donors",
                )
            )
            == expected
        )
    assert all(r["biological_eligibility"] == "not_qualified" for r in rows.values())
    assert rows["AD_Non-lesional"]["supported_fraction"] == ""
    assert rows["AD_Lesional"]["median_field_depth_um"] != ""
    assert doc["direction1"]["baseline_lesion_donors"] == 5 < doc["direction1"]["minimum_donors"]
    assert doc["direction1"]["baseline_lesion_donors_without_donor_hold"] == 3


def test_candidate_ledger_and_processing(data):
    doc, tables = data
    ledger = cohort.unique(tables["candidates"], "donor")
    assert len(ledger) == 10 and len(tables["inventory"]) == 30
    assert all(
        q["therapy_table2"] == q["therapy_atlas"] and q["published_triad"] == "True"
        for q in ledger.values()
    )
    assert Counter(q["therapy_table2"] for q in ledger.values()) == {"Methotrexate": 1, "Dupilumab": 9}
    assert ledger["BK27"]["therapy_table2"] == "Methotrexate"
    assert ledger["BK22"]["atlas_week12"] == "missing_visit"
    assert ledger["BK21"]["block_conflict_visits"] == "baseline_L|week12"
    assert ledger["BK30"]["reversed_atlas_baseline_rows"] == "2"
    assert ledger["BK22"]["metadata_holds"] == ledger["BK25"]["metadata_holds"] == "identity_quarantine"
    paired = {d for d, r in ledger.items() if r["outer_lesion_week12"] == "True"}
    assert paired == {"BK23", "BK27"}
    assert all(
        ledger[d][k] == "True"
        for d in paired
        for k in ("same_slide", "same_run", "same_fold", "same_scan")
    )
    assert doc["direction2"]["outer_lesion_week12_dupilumab_ids"] == ["BK23"]
    assert all(
        q["biological_eligibility"] == "False" and "no_outer_nonlesion" not in q["primary_pair_holds"]
        for q in ledger.values()
    )
    assert all(q["qualified_donors"] == "0" for q in tables["overlap"])
    assert [int(r["outer"]) for r in tables["overlap"]] == [5, 0, 2, 2, 0, 0, 0]
    assert all(r["direct_atlas_timed_registered"] == "0" for r in tables["inventory"])
    panels = cohort.unique(tables["panels"], "panel_id")
    assert panels["hSkin_v1"]["PECAM1"] == "False"
    assert panels["hAtlas_v1.1"]["outer_sections"] == "20"
    assert all(r["CCL19"] == "True" for r in panels.values())
    assert panels["hAtlas_v1.1"]["qc_regions"] == "23"
