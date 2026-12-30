"""Read-only final integrity check for the Stage II exploration.

From the repository root run python3 -B runs/discovery/check.py. The optional
--screenshots flag checks local caches, which are deliberately absent from Git.
No web service, source images, patient linkages or training weights are needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_bytes())


@cache
def fingerprint(path):
    filename = ROOT / path
    require(
        filename.resolve() == filename and filename.is_relative_to(ROOT) and filename.is_file(),
        f"Invalid file {path}",
    )
    h = hashlib.sha256()
    with filename.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify(entries):
    for name, sha in entries.items():
        require(fingerprint(name) == sha, f"File changed after verification: {name}")


def check(screenshots=False):
    fingerprint.cache_clear()
    # Several identical files can legitimately have the same checksum.
    locked = {
        name: sha
        for sha, name in (
            line.split("  ", 1) for line in (ROOT / "runs/verification.sha256").read_text().splitlines()
        )
    }
    require(len(locked) == 205, "Unexpected frozen file count")
    verify(locked)
    evidence = read("runs/illustrated/report.json")
    browser = read("runs/illustrated/browser.json")
    link = read("runs/illustrated/loopback.json")
    clean = read("runs/discovery/portable.json")
    replay = read("runs/discovery/replay.json")
    layout = read("runs/discovery/layout.json")
    require(
        all(x["status"] == "verified" for x in (evidence, browser, link, clean, replay, layout)),
        "A release check failed",
    )
    require(
        evidence["full_screenshots"] and evidence["html"] == "reports/index.html", "Incomplete build"
    )
    sha = fingerprint("reports/index.html")
    require(
        sha
        == evidence["sha256"]
        == browser["html_sha256"]
        == browser["local_copy_sha256"]
        == link["served_sha256"]
        == layout["sha256"]
        == clean["html_sha256"],
        "Different HTML copies",
    )
    require((ROOT / evidence["html"]).stat().st_size == evidence["bytes"], "Changed HTML size")
    require(
        evidence["browser_sha256"] == fingerprint("runs/illustrated/browser.json"),
        "Browser record mismatch",
    )
    require(
        link == clean["loopback"] and link["loopback"] == "127.0.0.1" and link["denied_paths"] == 5,
        "Loopback checks differ",
    )
    require(
        clean["input_count"] == len(clean["files"])
        and clean["script_sha256"] == fingerprint("reporting/portable.py")
        and clean["browser_status"] == "verified",
        "Incomplete clean rebuild",
    )
    verify(clean["files"])
    for key in ("generator", "inputs"):
        verify(evidence[key])
        require(evidence[key].items() <= clean["files"].items(), "Missing dependency in clean delivery")
    require(
        set(browser["sizes"]) == {"390", "1440"} == set(clean["widths"]) and not browser["errors"],
        "Invalid viewport",
    )
    screens = {}
    for w, results in browser["sizes"].items():
        proof = results["interactive"]
        require(
            proof["anatomy"] == evidence["anatomy_per_width"]
            and not proof["errors"]
            and proof["requests"] == 0,
            "Unverified interactivity",
        )
        images = results["screenshots"]
        require(
            {
                "top",
                "biology",
                "dx-order",
                "dx-balance",
                "dx-context",
                "dx-tissue",
                "dx-images",
                "dx-checks",
                "dx-family",
                "dx-transcript",
            }
            <= images.keys(),
            "Missing primary screenshot",
        )
        if screenshots:
            verify(
                {
                    f"runs/cache/illustrated/browser/{w}-{tag}.png": row["sha256"]
                    for tag, row in images.items()
                }
            )
        screens[w] = len(images)
    require(layout["script"] == fingerprint("runs/discovery/layout.py"), "Layout script changed")
    require(set(layout["viewports"]) == {"360", "768", "1024", "1060", "1280"}, "Missing viewport")
    for w, proof in layout["viewports"].items():
        require(
            proof["viewport"][0] == int(w)
            and proof["anatomy"] == evidence["anatomy_per_width"]
            and proof["requests"] == 0
            and not proof["errors"],
            "Unverified extra viewport",
        )
        if screenshots:
            verify(
                {
                    f"runs/cache/discovery/layout/{w}-{k}.png": v["sha256"]
                    for k, v in proof["screenshots"].items()
                }
            )
        screens[w] = len(proof["screenshots"])
    verify(replay["signed_inputs"])
    require(replay["script"] == fingerprint("runs/discovery/replay.py"), "Replay code changed")
    require(
        all(f"results/discovery/{name}" in evidence["inputs"] for name in replay["identical_files"]),
        "A repeated study is missing from the report",
    )
    return {
        "status": "verified",
        "sha256": sha,
        "bytes": evidence["bytes"],
        "frozen": len(locked),
        "inputs": len(evidence["inputs"]),
        "generator": len(evidence["generator"]),
        "screenshots": screens,
        "checked_local_pngs": screenshots,
        "anatomy": evidence["anatomy_per_width"],
        "links": link["linked_files_checked"],
        "clean_copy": clean["input_count"],
        "replay": replay["job"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--screenshots", action="store_true")
    print(json.dumps(check(cli.parse_args().screenshots), indent=2))
