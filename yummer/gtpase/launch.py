"""Execute one analysis step. Reject Slurm exits that did not create a new receipt."""

import os
import runpy
import sys

from arborst.common import readj, require, sha

from .base import DEST, HERE, WORK, before

BASE = [
    "skin_intake",
    "provenance",
    "references",
    "skin",
    "common_matrix",
    "papilla",
    "atlas_model",
    "wound_source",
    "native_S",
    "native_R",
    "knockout",
    "clones",
    "spatial",
    "nearness",
    "association",
    "panel_S",
    "panel_R",
    "gradient_screen",
    "comparators",
    "culture_test",
    "replicate",
    "repair",
    "external_repair",
    "context",
    *(f"melanoma_{i}" for i in range(6)),
    *(f"heldout_{i}" for i in range(20)),
    *(f"context_{i}" for i in range(21)),
]


def receipt(stage):
    index = os.getenv("SLURM_ARRAY_TASK_ID")
    if stage == "panel_map" and index is None:
        return "gradient_screen"
    if stage in ("panel_map", "native"):
        return ("panel" if stage == "panel_map" else stage) + "_" + "SR"[int(index)]
    if stage in ("heldout", "context_cells", "melanoma"):
        return ("context" if stage == "context_cells" else stage) + "_" + index
    return "skin_intake" if stage == "intake" else stage


def confirm_completion(step):
    # A failed dependency can cancel a waiting Slurm job without a nonzero sbatch status.
    job = os.getenv("SLURM_JOB_ID")
    if job and step in {"check", "verify"}:
        (WORK / f".{step}-{job}.ok").write_text(f"{step} {job}\n")


def main():
    step = sys.argv.pop(1)
    if step == "check":
        for k in BASE:
            before(k)
        print("Verified", len(BASE), "records")
        confirm_completion(step)
        return
    path = HERE / f"{step}.py"
    require(step.isidentifier() and path.is_file(), "Unknown module")
    key = receipt(step)
    code = sha(path)
    print(step, key, code, flush=True)
    runpy.run_module(f"yummer.gtpase.{step}", run_name="__main__")
    r = readj(DEST / (key + ".json"))
    require(
        r["status"] == "verified"
        and code == sha(path)
        and r["job"] == os.getenv("SLURM_JOB_ID", "local"),
        f"Missing or stale {key} run",
    )
    confirm_completion(step)


if __name__ == "__main__":
    main()
