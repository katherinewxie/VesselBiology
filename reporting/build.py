"""Build an offline report, test a private candidate, then promote the verified files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

if __package__:
    from . import browser_check as browser
    from . import findings, study
else:
    import browser_check as browser
    import findings
    import study

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAGE = ROOT / "reports/index.html"
RUN = ROOT / "runs/illustrated"
SHOTS = ROOT / "runs/cache/illustrated/browser"
PLOTLY = HERE / "vendor/plotly-basic-2.35.2.min.js"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            if a["id"] in self.ids:
                raise ValueError(f"Duplicate id {a['id']}")
            self.ids.add(a["id"])
        if tag == "a" and a.get("href"):
            self.targets.add(a["href"])
        if tag in {"iframe", "link", "object", "embed"} or ("src" in a and not a["src"].startswith("data:")):
            raise ValueError(f"Non-embedded resource in {tag}")

    def check(self):
        paths = set()
        for href in self.targets:
            u = urlsplit(href)
            if u.scheme == "https" and u.hostname:
                continue
            if href.startswith("#") and u.fragment in self.ids:
                continue
            p = (PAGE.parent / unquote(u.path)).resolve()
            if u.scheme or u.netloc or not p.is_relative_to(ROOT) or not p.is_file():
                raise ValueError(f"Invalid link {href}")
            if u.fragment:
                target = Links()
                target.feed(p.read_text())
                if u.fragment not in target.ids:
                    raise ValueError(f"Missing anchor {href}")
            paths.add(p)
        return paths


def render():
    if browser.sha(PLOTLY) != "138c2e81014b979dc00867a93da55b7605a17495ee78dd7afb433b7f021dfcfa":
        raise ValueError("Plotly source changed")
    contents = "".join(m.render(ROOT) for m in study.PARTS)
    # Keep the bundled library's notice with its source, outside the reading view.
    notice = (HERE / "vendor/LICENSE.plotly").read_text()
    result = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>{study.TITLE}</title>
<style>{(HERE/'theme.css').read_text()}
{(HERE/'mouse.css').read_text()}</style>
<script>/*! {notice} */
{PLOTLY.read_text()}</script>
<script>{(HERE/'charts.js').read_text()}</script></head>
<body id="top">{study.HEADER}
<noscript>Enable JavaScript for interactive figures and tab navigation. All findings are listed below.</noscript>
<div class="layout">{findings.navigation()}
<main>{contents}
<footer>{study.summary(ROOT)}{study.SOURCES}
<div class="endnote">Stage II · Internal research · Restricted images<a href="#top">Back to top ↑</a></div>
</footer></main></div>
<script>{(HERE/'tabs.js').read_text()}</script></body></html>"""
    doc = Links()
    doc.feed(result)
    doc.close()
    links = doc.check()
    for key in study.SHOTS:
        if key not in doc.ids:
            raise ValueError(f"Missing screenshot target {key}")
    files = {p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    for part in study.PARTS:
        files.update(part.inputs(ROOT))
    files.update(links)
    data = result.encode()
    info = {
        "title": study.TITLE,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "links": sorted(p.relative_to(ROOT).as_posix() for p in links),
        "inputs": {p.relative_to(ROOT).as_posix(): browser.sha(p) for p in sorted(files)},
    }
    return data, info


def check(info, require_images):
    if json.loads((RUN / "report.json").read_text()) != info or browser.sha(PAGE) != info["sha256"]:
        raise ValueError("Page or input digest mismatch")
    audit = json.loads((RUN / "browser.json").read_text())
    if audit["sha256"] != info["sha256"] or browser.sha(RUN / "browser.json") != info["browser_sha256"]:
        raise ValueError("Browser record mismatch")
    if not require_images:
        return
    for name, details in audit["screenshots"].items():
        if browser.sha(SHOTS / name) != details["sha256"]:
            raise ValueError(f"Screenshot mismatch {name}")


def browser_probe():
    scripts = []
    for module in study.PARTS:
        name = module.__name__.split(".")[-1]
        body = (HERE / f"{name}_probe.js").read_text()
        scripts.append(f"report.interactions.{name}=await (async()=>{{\n{body}\n}})();")
    probe = (HERE / "check.js").read_text().replace("__STUDIES__", "\n".join(scripts))
    return probe.replace("__FINDINGS__", json.dumps(list(findings.TABS)))


def review(candidate, info, folder):
    exe = shutil.which(os.environ.get("FIREFOX", "firefox"))
    if not exe:
        raise RuntimeError("Firefox required")
    probe = browser_probe()
    audit = {
        "sha256": info["sha256"],
        "firefox": subprocess.check_output([exe, "--version"], text=True).strip(),
        "viewports": [],
        "screenshots": {},
        "retries": [],
    }
    for size in (*browser.SIZES, (1280, 800), (1024, 768)):
        width = str(size[0])
        result = browser.capture(audit["retries"], width, exe, candidate, size, 200, None, "", probe)
        print(width, result, flush=True)
        if result["errors"] or result.get("viewport") != list(size) or result["resourceRequests"] != 0:
            raise RuntimeError(f"Browser validation failed at {size}")
        audit["viewports"].append(result)
    for size in browser.SIZES:
        for key in ("top", *study.SHOTS):
            name = f"{size[0]}-{key}.png"
            audit["screenshots"][name] = browser.capture(
                audit["retries"], name, exe, candidate, size, 120, folder / name, "#" + key)
    return audit


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def encoded(d):
    return (json.dumps(d, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true", help="recompute the page and check existing receipts")
    args.add_argument("--screenshots", action="store_true", help="also require private screenshot files with --check")
    options = args.parse_args()
    data, info = render()
    if not options.check:
        executable = shutil.which(os.environ.get("FIREFOX", "firefox"))
        if not executable:
            raise RuntimeError("Firefox required")
        with tempfile.TemporaryDirectory(dir=browser.scratch(executable), prefix="vessel-report-") as folder:
            folder = Path(folder)
            candidate = folder / "index.html"
            candidate.write_bytes(data)
            audit = review(candidate, info, folder)
            if browser.sha(candidate) != info["sha256"]:
                raise RuntimeError("Candidate changed")
            for name in audit["screenshots"]:
                write(SHOTS / name, (folder / name).read_bytes())
            write(RUN / "browser.json", encoded(audit))
            info["browser_sha256"] = browser.sha(RUN / "browser.json")
            write(RUN / "report.json", encoded(info))
            write(PAGE, data)
    else:
        info["browser_sha256"] = browser.sha(RUN / "browser.json")
    check(info, options.screenshots or not options.check)
    print(PAGE, info["sha256"], len(info["inputs"]), "verified inputs,", len(info["links"]), "local sources")


if __name__ == "__main__":
    main()
