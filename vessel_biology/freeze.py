"""SHA-256 records.   python -m vessel_biology.freeze write|check plan|amendment1|amendment2|maps|discovery"""
import json
import sys
from datetime import datetime, timezone

from vessel_biology.inputs import ROOT, commit
from vessel_biology.inputs import digest

from .data import CACHE, OUT

HERE = ROOT / "vessel_biology"
SETS = {"plan": lambda: [HERE / k for k in ("PLAN.md", "plan.yaml", "data.py", "maps.py", "measure.py", "donor_stats.py", "analyze.py", "screens.py")],
        "amendment1": lambda: SETS["plan"]() + [HERE / k for k in ("AMENDMENT1.md", "controls.py")],
        "amendment2": lambda: SETS["amendment1"]() + [HERE / "AMENDMENT2.md"],
        "amendment4": lambda: [HERE / k for k in ("AMENDMENT4.md", "width.py", "analyze.py", "measure.py", "maps.py", "donor_stats.py", "plan.yaml")],
        "maps": lambda: sorted((CACHE / "maps").glob("*.npz")),
        "discovery": lambda: SETS["amendment2"]() + [HERE / k for k in ("AMENDMENT3.md", "followup.py", "partners.py", "zones.py", "programs.py")] + sorted(p for p in (OUT / "atlas").rglob("*") if p.is_file())}

if __name__ == "__main__":
    how, k = sys.argv[1:3]
    dst = OUT / f"frozen_{k}.json"
    files = {str(p.relative_to(ROOT)): digest(p) for p in SETS[k]()}
    assert files, "nothing to freeze"
    if how == "write":
        if dst.exists():
            raise SystemExit(f"{dst} exists: already frozen")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), commit=commit(), files=files), indent=1))
        print("froze", len(files), "files")
    else:
        old = json.loads(dst.read_text())["files"]
        bad = sorted(p for p in set(old) | set(files) if old.get(p) != files.get(p))
        if bad:
            raise SystemExit(f"changed: {bad}")
        print("unchanged", len(files), "files")
