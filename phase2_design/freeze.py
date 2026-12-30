"""Record technical choices and authenticate existing evidence before computing support."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "runs/phase2_design/v1"
OUT = ROOT / "results/phase2_design"
CACHE = ROOT / "runs/cache/phase2_design/v1"
ATLAS = ROOT / "runs/cache/stage2_review/v1"
SOURCES = ROOT / "runs/stage2_review/v1"
PLAN = ROOT / "phase2_design/plan.json"
AUDIT = SOURCES / "audit.json"
LOCK = LOG / "design.json"


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    with open(p, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test, why):
    if not test:
        raise ValueError(why)


def record():
    require(
        sha(AUDIT) == "cc59874d9c048d4db77fd3667f43b3eb4e1253ef15d7cc34bc1601d735e3dba2",
        "Review changed source evidence",
    )
    prior = read(AUDIT)
    pins = {
        p: prior["inputs"][p]
        for p in (
            "configs/biology.yaml",
            "results/decision.json",
            "results/stage1_release.json",
            "runs/verification.sha256",
            "runs/biology/admissibility.json",
            "runs/stage2_review/v1/atlas.json",
            "runs/stage2_review/v1/nuclei.json",
            "stage2_review/regions.py",
        )
    }
    require(all(sha(ROOT / k) == v for k, v in pins.items()), "Changed eligibility or archive")
    gates = read(ROOT / "runs/biology/admissibility.json")
    require(
        not any(gates[k] for k in ("patient_inference", "deployment_allowed", "stage_ii_allowed"))
        and all(not v["tested"] for v in gates["multiplicity"]["holm"].values()),
        "Review new clinical decision",
    )
    return {
        "inputs": pins,
        "prior_audit": sha(AUDIT),
        "plan": sha(PLAN),
        "patient_inference": False,
        "status": "technical feasibility only",
    }


def check():
    state = record()
    receipt = read(LOCK)
    require(all(v == receipt[k] for k, v in state.items()), "Different audit specification")
    return read(PLAN)


if __name__ == "__main__":
    if not LOCK.exists():
        LOG.mkdir(exist_ok=True, parents=True)
        obj = {**record(), "utc": datetime.now(UTC).isoformat()}
        with LOCK.open("x") as handle:
            json.dump(obj, handle, sort_keys=True, indent=2)
            handle.write("\n")
    check()
    print("Verified", sha(LOCK))
