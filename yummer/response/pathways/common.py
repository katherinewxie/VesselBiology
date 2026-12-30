"""Input checks and local paths for the Reactome screen."""

from pathlib import Path

from arborst.common import readj, require, sha

from ...core import CACHE, OUT, ROOT, SAMPLES, private

HERE = Path(__file__).resolve().parent
BASE = CACHE / "response"
CACHE_DIR = BASE / "pathways"
DEST = OUT / "response/pathways"
P = readj(HERE / "plan.json")
PARENT = HERE.parent / "plan.json"
TUMOR = OUT / "tumor"
SOURCE = CACHE_DIR / Path(P["source"]).name


def directories():
    private(CACHE_DIR)
    private(DEST)


def relative(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def check_upstream():
    r = readj(TUMOR / "verification.json")
    require(r["status"] == "verified", "Unverified tumor territory")
    for name in ["boundary.json", "reference.json", "localization.tsv"]:
        require(sha(TUMOR / name) == r["inputs"][name], f"Changed territory source {name}")
    for sample in SAMPLES:
        key = f"{sample}/regions.npz"
        require(sha(TUMOR / key) == r["local"][key], "Stale region mask")
    return r


def exclusions():
    p = readj(PARENT)
    boundary = readj(TUMOR / "boundary.json")
    omit = {g for row in p["gates"].values() for g in row["genes"].split()}
    omit |= set(boundary["positive"] + boundary["second"])
    requested = {g for genes in p["modules"].values() for g in genes.split()}
    requested |= set(p["individual"].split())
    return omit, requested
