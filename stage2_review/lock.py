"""Freeze the post-screen audit, verify human study exclusions and copy no clinical data."""

import argparse
import os
from collections import Counter
from pathlib import Path

from arborst.common import digest, now, readj, require, sha, writej
from visual_review.extract import Frozen

from .sources import CACHE, LOG, REV, inventory, roster, snapshot

PLAN = Path("stage2_review/plan.json")
RECORD = LOG / "plan.json"
PREVIOUS = "684b413ffeb34845cb5438697c70a984f99b202a"
FIXED = {
    "configs/biology.yaml": "8fd4de8e4451e544c5a1701c150a66f4103990e0c42c4c050ed011b14e02ee1b",
    "runs/biology/admissibility.json": "cc6f567db3a5ef2816ee599ebd62843a9cfca5b5b5db2f434b780a517e863601",
    "results/decision.json": "e44ecf50c6ebe5bb109788cc5b3b28b54f554a19554dcf9d2abdc0ae43a7410d",
    "results/stage1_release.json": "a1721d5d701c35298a48a2ea63d5ca9c6d1ac9c2dd648213adacfa0a5c4b3398",
    "runs/verification.sha256": "0979e5e51ba405bd2a3a3c885e0f0b92873357ed81fb2d375168b9c151eb1c22",
}
ROSTER = CACHE / "selection.json"


def verify():
    require(all(sha(k) == v for k, v in FIXED.items()), "Review eligibility and prior measurements")
    p = readj(PLAN)
    require(
        p["commit"] == REV
        and p["baseline"] == PREVIOUS
        and sha(PLAN) == "450d96d613c8abb77f3ac3ea735c23b64d9d20d72ea5c923a694ff7cdf535271",
        "Changed audit plan",
    )
    gates = readj("runs/biology/admissibility.json")
    require(
        not gates["patient_inference"]
        and not gates["stage_ii_allowed"]
        and not gates["deployment_allowed"]
        and all(
            not r["tested"] and r["adjusted"] is None and r["p_raw"] is None
            for r in gates["multiplicity"]["holm"].values()
        ),
        "Recheck clinical scope",
    )
    return p


def select():
    src = Frozen()
    blocks = {r["biopsy_id"]: r for r in src.rows("manifests/cohort.tsv")}
    bundle = {r["bundle"]: r for r in src.rows("manifests/bundles.tsv")}
    cross = {(r["sample"], r["bundle"]): r for r in src.rows("manifests/global_crosswalk.tsv")}
    records = src.rows("manifests/section_map.tsv")
    out = []
    for r in roster():
        b, s, d = r["bundle"], r["sample"], r["donor"]
        x = cross[s, b]
        g = bundle[b]
        require(
            x["group_supported"] == "True"
            and x["consistent"] == "True"
            and x["quarantine"] == "False"
            and x["donor_atlas"] == d
            and x["n_exact"] == r["n_cells"],
            "Ineligible sample",
        )
        require(
            g["panel_id"] == "hAtlas_v1.1" and g["experiment_status"] == "verified", "Unverified panel"
        )
        reason = "reuse"
        if r["cohort"] == "primary":
            hits = [rec for rec in records if rec["bundle"] == b and rec["atlas_sample"] == s]
            require(len(hits) == 1 and hits[0]["donor"] == d, "Ambiguous section")
            m = hits[0]
            block = blocks[m["biopsy_id"]]
            reason = (
                "hold"
                if block["donor_hold"] == "True"
                else "stem"
                if block["psoriasis_stem_conflict"] == "True"
                else "eligible"
            )
            if reason == "eligible":
                require(
                    all(
                        m[k] == "False"
                        for k in ("level_conflict", "replicate", "replicate_label_conflict")
                    ),
                    "Unresolved level",
                )
        out.append(
            {
                "sid": int(r["sid"]),
                "donor": d,
                "bundle": b,
                "sample": s,
                "cohort": r["cohort"],
                "state": r["state"],
                "panel_mismatch": r["panel"] != g["panel_id"],
                "cells": int(r["n_cells"]),
                "reason": reason,
                "slide": g["slide"],
            }
        )
    elig = [r for r in out if r["reason"] == "eligible"]
    require(
        Counter(r["reason"] for r in out) == {"reuse": 48, "eligible": 47, "hold": 10, "stem": 3}
        and len({r["donor"] for r in elig}) == 15
        and sum(r["cells"] for r in elig) == 628646,
        "Review the source roster",
    )
    return out, src.inputs


def freeze(check=False):
    verify()
    out, manifests = select()
    files = inventory()
    import hashlib

    hashes = {
        f: hashlib.sha256(snapshot(f)).hexdigest()
        for f in files
        if "a2_" not in f and "a_links" not in f
    }
    state = {
        "source": REV,
        "source_sha256": hashes,
        "frozen": FIXED,
        "manifests": manifests,
        "scope": "Post-screen tissue review. No patient inference.",
        "plan": sha(PLAN),
        "selection": digest(out),
        "source_rows": len(out),
        "patient_inference": False,
    }
    if check or RECORD.exists():
        recorded = readj(RECORD)
        require(all(recorded[k] == v for k, v in state.items()), "Changed plan or source records")
    else:
        writej(RECORD, dict(state, job=os.getenv("SLURM_JOB_ID"), locked_at=now()))
    if not check:
        CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
        writej(ROSTER, out)
    require(readj(ROSTER) == out, "Stale private selection")
    print(
        "Verified plan and source", REV, "eligible", len([r for r in out if r["reason"] == "eligible"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    freeze(p.parse_args().check)
