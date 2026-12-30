"""RNA positions around the frozen Method A wall rasters in the YUMMER pair."""

from pathlib import Path

import numpy as np

from arborst.common import readj, require

from ...core import CACHE, CALL_GENES, CHECKS, OUT, ROOT
from ...tumor.domains import A

HERE = Path(__file__).resolve().parent
TMP = CACHE / "perivascular/molecules"
DEST = OUT / "perivascular/molecules"
PREVIOUS = OUT / "response/coordinates"
PLAN = readj(HERE / "plan.json")
RESPONSE = readj(ROOT / "yummer/response/plan.json")["modules"]
MODULES = {
    key: val.split()
    for key, val in {
        **{k: RESPONSE[k] for k in PLAN["modules_from_response"]},
        **PLAN["extra_modules"],
    }.items()
}
INDIVIDUAL = PLAN["individual"].split()
MARKERS = {**MODULES, **{key: [key] for key in INDIVIDUAL}, "tumor12": A}
CONTROLS = ["negative_control_probe", "negative_control_codeword", "genomic_control_probe"]
SUBSETS = {"Q30": 1, "assigned": 2, "nuclear": 4}
WALL_GENES = set(CALL_GENES + CHECKS["held"] + CHECKS["auxiliary"])
SYMBOLS = sorted({g for panel in MARKERS.values() for g in panel})
require(
    len(MARKERS) == len(MODULES) + len(INDIVIDUAL) + 1
    and not WALL_GENES.intersection(SYMBOLS)
    and all(len(set(v)) == len(v) for v in MARKERS.values()),
    "Duplicated or blood-call gene in endpoints",
)
require(PLAN["bands_um"] == [0, 10, 25, 50, 100], "Band definitions changed")
COMMON = [
    HERE / "__init__.py",
    HERE / "plan.json",
    ROOT / "src/arborst/common.py",
    ROOT / "yummer/core.py",
    ROOT / "yummer/plan.json",
    ROOT / "yummer/run.sbatch",
    ROOT / "scripts/env.sh",
    ROOT / "yummer/response/plan.json",
    ROOT / "yummer/tumor/plan.json",
    ROOT / "yummer/tumor/domains.py",
]


def relative(paths):
    return [str(p.relative_to(ROOT)) for p in paths]


def projection(genes):
    """Collapse any last-axis gene count vector into all fixed RNA panels."""
    ids = {g: i for i, g in enumerate(genes)}
    require(len(ids) == len(genes) and set(SYMBOLS) <= ids.keys(), "Panel coverage")
    mat = np.zeros((len(genes), len(MARKERS)), np.int64)
    for j, group in enumerate(MARKERS.values()):
        mat[[ids[g] for g in group], j] = 1
    return mat
