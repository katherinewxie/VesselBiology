"""Independent accounting at raw Xenium molecule positions in the locked YUMMER domains."""

from pathlib import Path

from ...core import CACHE, OUT

HERE = Path(__file__).resolve().parent
RAW_CACHE = CACHE / "response/coordinates"
RESULTS = OUT / "response/coordinates"
MODES = ("Q20", "assigned", "Q30", "nuclear")
