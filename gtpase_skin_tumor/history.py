"""Reproduce the worktree-only study, compare the two Git parents, and document corrections.

The recovered copy stays outside the working tree's analysis paths. Never switch branches
or overwrite any archived report. Requires the original local Git objects and private inputs.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from arborst.common import require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TUMOR = "b24e3debb1874ac394a7a6f6b15dcd36c271182d"
FOCUSED = "8255f1d3d146794943c3f150258ec8259f5f9330"
MERGE = "1603093f62e766c2a280d1ad2eb3f7a4060ea084"
OUTPUT = Path("results/gtpase_skin_tumor")
HTML = "reports/cdc42_rhoj.html"
HISTORY = ROOT / OUTPUT / "history.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def old(rev, name):
    return hashlib.sha256(git("show", f"{rev}:{name}")).hexdigest()


def restore(path):
    """Extract only executable sources and the previously pinned offline Plotly library."""
    included = ["gtpase_skin_tumor", "reporting/vendor/plotly-basic-2.35.2.min.js"]
    for name in git("ls-tree", "-r", "--name-only", TUMOR, *included).decode().splitlines():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git("show", f"{TUMOR}:{name}"))
    (path / "reports").mkdir()
    for stage in (
        "extract",
        "typing_cells",
        "stats",
        "robustness",
        "within",
        "states",
        "pathways",
        "report",
        "browser_check",
    ):
        print("Replaying", stage, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", f"gtpase_skin_tumor/{stage}.py"], cwd=path, check=True
        )


def archived(study):
    require(
        git("show", "-s", "--format=%P", MERGE).decode().strip().split() == [TUMOR, FOCUSED],
        "Unexpected merge parents",
    )
    for p in (study / "gtpase_skin_tumor").glob("*"):
        require(sha(p) == old(TUMOR, p.relative_to(study)), "Changed replay source")
    docs = {}
    for name, source in (
        ("reports/yummer.html", FOCUSED),
        ("reports/index.html", FOCUSED),
        (HTML, TUMOR),
    ):
        selected = old(source, name)
        require(selected == old(MERGE, name), f"Unexpected merge choice for {name}")
        docs[name] = {"source": source, "sha256": selected}
        if source == FOCUSED:
            other = old(TUMOR, name)
            require(
                other == old(TUMOR + "^", name) and other != selected, "Unexpected earlier mouse edition"
            )
            docs[name]["inherited_worktree_sha256"] = other
    original = git("ls-tree", "-r", "--name-only", TUMOR, str(OUTPUT)).decode().splitlines()
    require(
        len(original) == 17 and all(k.endswith(".tsv") for k in original), "Missing historical results"
    )
    digests = {k: old(TUMOR, k) for k in original}
    require(
        all(sha(study / k) == v for k, v in digests.items())
        and sha(study / HTML) == docs[HTML]["sha256"],
        "Replay differed from the worktree",
    )
    result = json.loads((study / "runs/gtpase_skin_tumor_browser.json").read_text())
    require(
        result["report_sha256"] == sha(study / HTML) and len(result["runs"]) == 2,
        "Historical browser receipt",
    )
    return {
        "merge": MERGE,
        "worktree": TUMOR,
        "mouse": FOCUSED,
        "reports": docs,
        "reproduced": digests,
        "state_button_old_check": [r["checks"]["states_toggle"] for r in result["runs"]],
    }


def corrections(study):
    """Compare raw archived estimates and reference tails independently of the page code."""
    report = {}
    for label, keys, metric in (
        ("module_levels", ["region", "type", "module"], "cpm"),
        ("module_contrasts", ["contrast", "type", "module", "variant"], "log2fc"),
        ("module_association", ["region", "type", "gene", "module", "variant"], "legacy_log2fc"),
    ):
        name = OUTPUT / (label + ".tsv")
        a, b = [
            pd.read_csv(p / name, sep="\t").set_index(keys, verify_integrity=True) for p in (study, ROOT)
        ]
        old_metric = "log2fc" if "log2fc" in metric else metric
        require(
            b.index.isin(a.index).all()
            and np.allclose(b[metric], a.loc[b.index, old_metric], rtol=5.1e-6, atol=1e-12),
            "Archived estimates changed unexpectedly",
        )
        row = {"original": len(a), "retained": len(b), "current_sha256": sha(ROOT / name)}
        if label != "module_levels":
            correct = false_discovery_control(a.p.to_numpy(), method="bh")
            row.update(
                old_above_one=int((a.padj > 1).sum()),
                old_decisions_changed=int(((a.padj < 0.05) != (correct < 0.05)).sum()),
                empirical_below_05=int((b.padj_empirical < 0.05).sum()),
                min_adjusted_empirical=float(b.padj_empirical.min()),
            )
        report[label] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replayed", type=Path, help="Existing unmodified raw replay directory, if already run"
    )
    parser.add_argument(
        "--check", action="store_true", help="Compare to the installed historical record"
    )
    args = parser.parse_args()
    os.umask(0o077)
    cache = ROOT / "runs/cache/gtpase_skin_tumor"
    cache.mkdir(parents=True, exist_ok=True)
    if args.replayed:
        study = args.replayed.resolve()
    else:
        study = Path(tempfile.mkdtemp(prefix="replay-", dir=cache))
        print("Isolated replay under", study.relative_to(ROOT), flush=True)
        restore(study)
    record = archived(study)
    record["modules"] = corrections(study)
    record["generator_sha256"] = sha(Path(__file__))
    record["status"] = "verified"
    if args.check:
        require(json.loads(HISTORY.read_text()) == record, "Stale archive comparison")
    else:
        HISTORY.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Verified 17 archived tables and report", record["modules"])


if __name__ == "__main__":
    main()
