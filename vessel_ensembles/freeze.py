"""SHA-256 records.   python -m vessel_ensembles.freeze write|check plan|claims"""
import json
import sys
from datetime import datetime, timezone

from vessel_biology.inputs import ROOT, commit
from vessel_biology.inputs import digest

HERE, OUT = ROOT / "vessel_ensembles", ROOT / "outputs/vessel_ensembles"
SETS = {"plan": lambda: [HERE / "PLAN.md"],
        "claims": lambda: sorted(q for q in HERE.glob("*.py") if q.name not in ("fresh.py", "audit.py")) + sorted(HERE.glob("*.md")) + sorted(p for p in (OUT / "atlas").rglob("*") if p.is_file())}

if __name__ == "__main__":
    how, k = sys.argv[1:3]
    dst, files = OUT / f"frozen_{k}.json", {str(p.relative_to(ROOT)): digest(p) for p in SETS[k]()}
    if how == "write":
        if dst.exists():
            raise SystemExit(f"{dst} exists: already frozen")
        dst.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), commit=commit(), files=files), indent=1))
        print("froze", len(files), "files")
    else:
        old = json.loads(dst.read_text())["files"]
        bad = sorted(p for p in old if old[p] != files.get(p))
        if bad:
            raise SystemExit(f"changed: {bad}")
        print("unchanged", len(old), "files")
