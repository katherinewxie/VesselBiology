"""Offline Firefox audit for the 15-section report. Keep Stage I browser code intact."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from reporting import browser_check as base
from reporting import reconciliation as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHOTS = ROOT / "runs/cache/illustrated/browser/cdc42_rhoj"
LOG = ROOT / "runs/illustrated/reconciliation_browser.json"
TARGETS = (
    "top",
    "top-heat",
    "gt-compare",
    "xr-expression",
    "xr-origin",
    "xr-programs",
    "xr-skin",
    "xr-skinfigure",
    "xr-evidence",
    "celltypes",
    "c1",
    "c2",
    "states",
    "c8",
    "quality",
    "qt",
    "maps",
    "mp",
    "compare",
    "c5",
    "pathways",
    "c9",
    "atitle",
    "robust",
    "c6",
    "methods",
    "limits",
)


def check(source, payload, sources, full=True):
    """Exercise state changes and read back actual chart values at each viewport."""
    exe = shutil.which("firefox")
    xr.check(exe is not None, "Firefox unavailable")
    probe = "\n".join(
        (
            "(() => { 'use strict';",
            (ROOT / "reporting/reconciliation_probe.js").read_text(),
            (HERE / "browser_probe.js").read_text(),
            "})();",
        )
    )
    retries = []
    receipt = {
        "status": "verified",
        "report_sha256": xr.sha(source),
        "payload_sha256": payload,
        "sources": sources,
        "full_screenshots": full,
        "sizes": {},
        "retries": retries,
    }

    def test(size):
        width, height = size
        record = base.capture(retries, f"{width}-controls", exe, source, size, 280)
        print("Firefox", width, json.dumps(record, ensure_ascii=False)[:1700], flush=True)
        xr.check(not record["errors"], "15-section browser failure " + repr(record["errors"]))
        xr.check(
            record["viewport"] == [width, height]
            and record["overflow"] <= 1
            and record["plots"] == record["hovers"] == 12
            and record["states"] == 12
            and record["stateViews"] == 56
            and record["contrasts"] == 16
            and record["lineages"] == 13
            and record["ratios"] == 8
            and record["modules"] == 43
            and record["associations"] == 416
            and record["cells"] == 1300
            and record["tiles"] == 30
            and record["toggles"] == 7
            and record["comparison"]["downloads"] == 30
            and record["comparison"]["skinViews"] == 7
            and record["comparison"]["scopeViews"] == 36
            and record["comparison"]["details"] == 9
            and record["comparison"]["payload"] == payload
            and record["comparison"]["version"] == xr.sha(ROOT / xr.DIR / "verify.json"),
            "Incomplete offline interaction checks",
        )
        return str(width), {"interactive": record, "screenshots": {}}

    with patch.object(base, "PROBE", probe), ThreadPoolExecutor(2) as pool:
        receipt["sizes"].update(pool.map(test, base.SIZES))

    def snapshot(pair):
        size, target = pair
        name = f"{size[0]}-{target}"
        data = base.capture(
            retries,
            name,
            exe,
            source,
            size,
            125,
            SHOTS / (name + ".png"),
            ("#" + target) if target != "top" else "",
        )
        return str(size[0]), target, data

    requests = [(size, target) for size in base.SIZES for target in (TARGETS if full else ("top",))]
    workers = max(1, min(7, int(os.getenv("ARBOR_SCREEN_WORKERS", "4"))))
    with ThreadPoolExecutor(workers) as pool:
        for width, name, shot in pool.map(snapshot, requests):
            receipt["sizes"][width]["screenshots"][name] = shot
    return receipt


def save(receipt):
    text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    for p in (ROOT / xr.RECEIPT, LOG):
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False) as out:
            out.write(text)
        os.replace(out.name, p)
