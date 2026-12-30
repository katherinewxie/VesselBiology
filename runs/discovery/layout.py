"""Extra Firefox checks between the two reference viewports and on a small phone."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from reporting import browser_check as browser
from reporting import build

SIZES = ((360, 800), (768, 1024), (1024, 768), (1060, 830), (1280, 800))
OUT = Path("runs/cache/discovery/layout")
CANDIDATE = OUT / "index.html"


def render():
    OUT.mkdir(exist_ok=True, parents=True)
    html, _ = build.render()
    CANDIDATE.write_bytes(html)
    print("Extra layout check", browser.sha(CANDIDATE))


def probe(i):
    size = SIZES[i]
    w = str(size[0])
    engine = shutil.which("firefox")
    build.require(engine is not None, "Missing Firefox")
    retries = []
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        source = Path(tmp) / "index.html"
        shutil.copyfile(CANDIDATE, source)
        sha = browser.sha(source)
        build.require(sha == browser.sha(CANDIDATE), "Different layout candidate")
        views = {}
        for anchor in ("top", "dx-immune", "dx-context"):
            views[anchor] = browser.capture(
                retries,
                w + " " + anchor,
                engine,
                source,
                size,
                300,
                OUT / f"{w}-{anchor}.png",
                "#" + anchor if anchor != "top" else "",
            )
        proof = browser.capture(retries, w + " interactive", engine, source, size, 300)
        build.require(browser.sha(source) == sha, "Modified layout candidate")
        record = {
            "job": os.getenv("SLURM_ARRAY_JOB_ID"),
            "sha256": sha,
            "interactive": proof,
            "screenshots": views,
            "retries": retries,
        }
        build.save_receipt(OUT / (w + ".json"), record)
        print("Viewport", size, proof.get("anatomy"), proof.get("errors"))
        build.require(
            not proof["errors"] and proof["requests"] == 0 and proof["viewport"] == list(size),
            "Layout errors",
        )


def collect():
    checks = {}
    report = build.read(build.LOG / "report.json")
    sha = browser.sha(build.INDEX)
    build.require(sha == report["sha256"] == browser.sha(CANDIDATE), "Unverified layout target")
    for width, height in SIZES:
        record = json.loads((OUT / f"{width}.json").read_bytes())
        p = record["interactive"]
        build.require(
            record["sha256"] == sha
            and p["viewport"] == [width, height]
            and not p["errors"]
            and p["anatomy"] == report["anatomy_per_width"]
            and p["requests"] == 0,
            "Inconsistent layout proof",
        )
        for anchor, data in record["screenshots"].items():
            build.require(
                browser.sha(OUT / f"{width}-{anchor}.png") == data["sha256"], "Screenshot mismatch"
            )
        checks[str(width)] = {
            k: p[k]
            for k in ("viewport", "requests", "errors", "anatomy", "details", "navigation", "browser")
        }
        checks[str(width)].update({k: record[k] for k in ("job", "screenshots", "retries")})
    build.save_receipt(
        Path("runs/discovery/layout.json"),
        {
            "sha256": sha,
            "script": browser.sha(Path(__file__)),
            "status": "verified",
            "viewports": checks,
        },
    )
    print("Additional viewports verified", list(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.render:
        render()
    elif args.collect:
        collect()
    else:
        probe(int(os.environ["SLURM_ARRAY_TASK_ID"]))
