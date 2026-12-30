"""Execute the two Stage II eligibility decisions without opening patient outcomes.

This command is specific to the pending Stage I release. New independent evidence,
unexpected qualification, or a changed cohort must trigger a fresh reviewed release.
No simulated result, technical geometry or exploratory fit can authorize inference.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from arborst import readers
from arborst.common import (
    CFG,
    MAN,
    RES,
    RUN,
    hash_files,
    label,
    now,
    readj,
    readtsv,
    require,
    resolve,
    sha,
    verify,
)
from refinement import records

from . import lock, profile_schema, stats

OUT = RES / "biology"
EVIDENCE = RUN / "biology" / "admissibility.json"
CURRENT = RES / "renewal"
TITLES = {"direction1": "excess_h20", "direction2": "week12_minus_lesion"}


def reader_check(declared):
    """Recheck the signed-return queue against every blinded packet."""
    manifest = MAN / "field_linkage.tsv"
    require(
        sha(manifest) == readj(RUN / "03.json")["output_hashes"][label(manifest)],
        "Unreleased reader linkage",
    )
    df = readtsv(manifest, dtype={"field_id": str}, keep_default_na=False)
    actual = readers.validate_returns(df, "full")
    actual.pop("fields")
    require(
        actual == declared
        and actual["verified_reads"] == actual["resolved_fields"] == 0
        and actual["status"] == "pending",
        "New or changed reader evidence. Reassess the frozen release before use.",
    )
    return actual


def adjudicate(plan, decision, coverage, reader):
    """Record independent failures for each question. No permissive default."""
    require(
        decision["stage_ii_allowed"] is False
        and decision["deployment_allowed"] is False
        and decision["reference_type"] == "registered_protein_proxy"
        and decision["reader"] == reader
        and reader["verified_reads"] == 0
        and decision["policy_donors_selected"] == 0
        and decision["supported_cohorts"] == []
        and decision["independent_estimates"] is None,
        "Unexpected prior decision",
    )
    require(
        coverage["status"] == "verified"
        and coverage["stage_ii_allowed"] is False
        and coverage["outcome_data_accessed"] is False
        and coverage["biological_estimates"] is None
        and coverage["independent_reads"] == reader["verified_reads"],
        "Unrecognized cohort record",
    )
    a, b = coverage["direction1"], coverage["direction2"]
    require(
        a["qualified_donors"] == b["qualified_pairs"] == 0
        and b["verified_exposure_site_time_pairs"] == 0
        and a["minimum_donors"] == plan["primary"]["minimum_donors"]
        and b["minimum_pairs"] == plan["gates"]["min_treatment_pairs"],
        "Cohort qualifications changed",
    )
    require(
        a["baseline_lesion_donors"] < a["minimum_donors"]
        and b["outer_lesion_week12_dupilumab_label"] < b["minimum_pairs"]
        and b["other_therapy"] == plan["direction2"]["other_therapy"]
        and not set(b["outer_lesion_week12_dupilumab_ids"]) & set(b["other_therapy"])
        and b["primary_requires_nonlesion"] is False,
        "Reassess condition support",
    )
    multiplicity = stats.multiplicity(plan, None, None, {})
    results = {}
    for direction, key in TITLES.items():
        criteria = plan["qualification"][direction]
        endpoints = {k: decision["endpoints"][k] for k in criteria}
        require(
            all(
                e["status"] == "pending"
                and not e["deployment_allowed"]
                and e["supported_cohorts"] == []
                and e["independent_estimates"] is None
                for e in endpoints.values()
            ),
            "Measurement decision changed",
        )
        common = [
            "Independent blinded wall readings, signed negatives, adjudication and agreement estimates are missing.",
            "The frozen selection policy supplied no qualified donor-excluded predictor. Revised weak supervision cannot qualify an endpoint.",
            "Tissue QC, contour support and signed measurement errors by condition remain unverified.",
        ]
        if direction == "direction1":
            specifics = [
                f"Only {a['baseline_lesion_donors']} baseline lesion donors have evaluation maps. At least {a['minimum_donors']} are needed before spatial and sparse-count screens.",
                f"{a['baseline_lesion_donors_without_donor_hold']} remain without metadata conflicts. No independent baseline treatment checks are available.",
                f"{a['matched_baseline_donors']} matched baseline non-lesional comparators are available on held-out maps.",
            ]
            units = "H20 share above its conditional permutation mean"
            endpoints_unavailable = [
                "excess_h20",
                "immune_and_block_controls",
                "CCL19_adjusted_rate_ratio",
                "within_wall_arcs",
                "subtype",
                "dendritic",
                "matched_baseline",
            ]
        else:
            specifics = [
                f"Of {b['outer_lesion_week12_donors']} donor pairs with held-out maps, {b['outer_lesion_week12_dupilumab_label']} carries a dupilumab label. At least {b['minimum_pairs']} verified pairs are required.",
                "Table 2 and the atlas label BK27 as methotrexate. No pair has independently verified exposure, matched biopsy site and visit timing.",
                "Technical comparability and condition-specific measurement bias remain unresolved. The primary pair does not require a non-lesional visit.",
            ]
            units = "week 12 minus baseline lesion, T cells per mm of outer blood wall"
            endpoints_unavailable = [
                "paired_N_over_L",
                "paired_L_over_A",
                "paired_N_over_A",
                "log_component_difference",
                "offset_model",
                "residual_CCL19",
                "residual_H20",
            ]
        results[direction] = {
            "question": plan["primary"][direction],
            "status": "unavailable",
            "technical_work": "verified",
            "patient_inference": False,
            "deployment_allowed": False,
            "direction": direction,
            "required_endpoints": {k: v["status"] for k, v in endpoints.items()},
            "coverage": coverage[direction],
            "included_donors": 0,
            "effect": None,
            "interval": None,
            "units": units,
            "primary": dict(test=key, **multiplicity["holm"][key]),
            "reasons": common + specifics,
            "withheld": endpoints_unavailable,
            "next": "Obtain independently verified contours and signed negative fields, repeat qualification on fresh donors, and verify the required cohort and condition-specific error limits before reading outcomes.",
        }
    return results, multiplicity


def checks(plan):
    release = readj(RES / "stage1_release.json")
    d = readj(RES / "decision.json")
    require(
        release["protocol_sha256"] == d["protocol_sha256"] == sha(CFG / "protocol.yaml")
        and release["decision_sha256"] == sha(RES / "decision.json")
        and release["deployment_allowed"] is release["stage_ii_allowed"] is False
        and release["qualified"] == release["verified_readings"] == 0
        and release["supported_cohorts"] == [],
        "Inconsistent release",
    )
    report = resolve(release["report"])
    require(sha(report) == release["report_sha256"], "Stage I methods report changed")
    reader = reader_check(d["reader"])
    p = OUT / "coverage.json"
    coverage = records.receipt(p)
    verify(coverage["metadata_sources"])
    paths = [
        lock.LOCK,
        report,
        RES / "stage1_release.json",
        RES / "decision.json",
        CFG / "biology.yaml",
        Path(__file__),
        Path(profile_schema.__file__),
        Path(readers.__file__),
        Path(stats.__file__),
    ]
    for path in (
        p,
        OUT / "extension.json",
        OUT / "separation.json",
        OUT / "technical" / "allocation.json",
        OUT / "technical" / "geometry_qc.json",
    ):
        item = records.receipt(path)
        require(
            item["status"] == "verified" and item["stage_ii_allowed"] is False,
            "Invalid technical inputs",
        )
        verify(item["sources"])
        verify(item.get("outputs", {}))
        verify(item.get("metadata_sources", {}))
        paths.append(path)
    for filename in ("calibration", "validation", "diagnostics"):
        path = OUT / "synthetic" / (filename + ".json")
        item = readj(path)
        require(
            item["status"] == "verified"
            and item["synthetic_only"]
            and item["patient_inference"] is False
            and item["plan_sha256"] == sha(CFG / "biology.yaml"),
            "Unexpected simulation input",
        )
        verify(item["sources"])
        verify(item.get("arc_sources", {}))
        paths.append(path)
    outputs, multiplicity = adjudicate(plan, d, coverage, reader)
    return outputs, multiplicity, reader, hash_files(paths)


def review_method_study():
    paths = [
        RUN / "renewal" / "evaluation.json",
        CURRENT / "verified_proxy.json",
        CURRENT / "verified_scores.json",
        CURRENT / "discordance.json",
        CURRENT / "bands.json",
    ]
    for path in paths:
        item = records.receipt(path)
        require(
            item["status"] == "verified" and item["stage_ii_allowed"] is False, "Unverified follow-up"
        )
        verify(item["sources"])
        verify(item.get("outputs", {}))
    return hash_files(paths)


def run(preflight=False):
    start, instant = time.monotonic(), now()
    plan = lock.check()
    outputs, adjusted, reader, inputs = checks(plan)
    print(
        "Validated frozen decision, technical studies and",
        reader["packet_count"],
        "blinded packets. Verified reads",
        reader["verified_reads"],
        flush=True,
    )
    if preflight:
        print("Eligibility preflight only. No outputs written.")
        return
    inputs.update(review_method_study())
    if EVIDENCE.exists():
        locked = records.receipt(EVIDENCE)
        require(
            locked["sources"] == inputs
            and locked["reader"] == reader
            and locked["multiplicity"] == adjusted
            and locked["status"] == "verified",
            "Admissibility inputs changed",
        )
        verify(locked["outputs"])
        require(
            sha(OUT / "profiles.parquet")
            == readj(OUT / "profile_schema.json")["private_empty_file_sha256"],
            "Schema changed",
        )
        print("Eligibility decisions already verified")
        return
    files = [profile_schema.publish(OUT)]
    for number, (direction, output) in enumerate(outputs.items(), 8):
        path = OUT / direction / "decision.json"
        records.seal(path, output)
        files.append(path)
        log = RUN / f"{number:02}.json"
        require(
            not log.exists() or records.receipt(log).get("inputs") == inputs,
            "Refusing to overwrite a different analysis",
        )
        records.seal(
            log,
            {
                "step": number,
                "stage": "II",
                "status": "partial",
                "technical_status": "verified",
                "biological_status": "blocked",
                "patient_inference": False,
                "started": instant,
                "commands": [
                    "python -B -m biology.lock",
                    "python -B -m biology.sim calibrate",
                    "python -B -m biology.sim validate",
                    "python -B -m biology.sim_checks",
                    "python -B -m biology.allocation --index INDEX for INDEX in 0..19",
                    "python -B -m biology.allocation_tile",
                    "python -B -m biology.geometry_qc",
                    "python -B -m biology.cohort",
                    "python -B -m biology.extension",
                    "python -B -m biology.separation",
                    "python -B -m biology.gate",
                ],
                "test_record": "runs/biology/status.md",
                "inputs": inputs,
                "outputs": hash_files([path, files[0]]),
                "unresolved": output["reasons"],
                "next": output["next"],
                "deviations": [
                    "HTML only by investigator request.",
                    "Technical allocation and synthetic tests only. No patient outcome estimates. See runs/biology/status.md for current status. The original runs/status.md remains part of the archived Stage I release.",
                ],
                **records.usage(start),
            },
        )
        files.append(log)
    verify(inputs)
    records.seal(
        EVIDENCE,
        {
            "study": plan["study"],
            "status": "verified",
            "stage_ii_allowed": False,
            "deployment_allowed": False,
            "patient_inference": False,
            "status_scope": "Two evidence decisions. Stage II technical analyses complete. Both patient questions untested.",
            "reader": reader,
            "started": instant,
            "multiplicity": adjusted,
            "sources": inputs,
            "outputs": hash_files(files),
            **records.usage(start),
        },
    )
    print("Two withheld tests. No outcome files opened. Profile file contains a schema only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args().preflight)
