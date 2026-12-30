"""Technical sensitivities for post hoc YUMMER candidates using the unchanged primary mask."""

from pathlib import Path

from arborst.common import readj

from .. import RAW_CACHE, RESULTS

HERE = Path(__file__).resolve().parent
PLAN = readj(HERE / "plan.json")
FOCUS = PLAN["lead"]
GENES = [FOCUS, *PLAN["secondary"]]
CONTROLS = ["negative_control_probe", "negative_control_codeword", "genomic_control_probe"]
PRIVATE = RAW_CACHE / "artifacts"
DEST = RESULTS / "artifacts"
