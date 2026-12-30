"""The UCI analysis scripts also import helpers from their original renderer."""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[1] / "archive/uci/reporting"))
