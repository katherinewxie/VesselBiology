"""Read back the installed HTML, source hashes, downloads, numbers and Firefox evidence.

Run with -m gtpase_skin_tumor.check_pages from the authorized checkout after the
full reporting/build.py. This check uses only aggregate tables and local browser
artifacts. It never marks a quick build as the complete report.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from arborst.common import require, sha, writej
from reporting import browser_check, mouse_browser, reconciliation, serve

from .browser_check import LOG as TUMOR_LOG
from .browser_check import TARGETS

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "runs/illustrated"
SCREENS = ROOT / "runs/cache/illustrated/browser"
RESULTS = ROOT / reconciliation.DIR
PAGES = (serve.TUMOR_INDEX, serve.MOUSE_INDEX, serve.INDEX)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def script(page, name):
    """Locate a single JSON block without parsing arbitrary JavaScript."""
    pattern = rb'<script type="application/json" id="' + name.encode() + rb'">'
    require(page.count(pattern) == 1, "Missing or duplicate block " + name)
    start = page.index(pattern) + len(pattern)
    return page[start : page.index(b"</script>", start)]


def close(x, y, *, tol=1e-8):
    return math.isclose(float(x), float(y), rel_tol=tol, abs_tol=tol)


def bh(p):
    """Independent bounded step-up calculation on the saved, ordered empirical tails."""
    result = [0.0] * len(p)
    m = 1.0
    for i, j in reversed(list(enumerate(sorted(range(len(p)), key=p.__getitem__), 1))):
        require(0.0 <= p[j] <= 1.0, "Tail outside [0, 1]")
        m = min(m, p[j] * len(p) / i)
        result[j] = m
    return result


def verify_tables(payload):
    tables = {}
    for item in payload["files"]:
        k = item["name"]
        require(k in reconciliation.FILES and k not in tables, "Unknown or repeated table")
        raw = base64.b64decode(item["data"], validate=True)
        require(
            raw == (RESULTS / (k + ".tsv")).read_bytes() and digest(raw) == item["sha"],
            "Changed embedded data in " + k,
        )
        tables[k] = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
        require(len(tables[k]) == item["rows"] > 0, "Incomplete table " + k)
    require(tables.keys() == reconciliation.FILES.keys(), "Missing embedded data")
    return tables


def verify_skin(rows, chart):
    """Recompute plotted comparisons from the cell, molecule and RNA counts."""
    points = {(r["assay"], r["unit"], r["gene"]): r for r in chart}
    require(len(points) == len(chart) == 47, "Eligible skin comparisons")
    eligible = set()
    for row in rows:
        key = row["assay"], row["unit"], row["gene"]
        require(row["gene"] != "Rhoq" or row["assay"] == "atlas", "Rhoq probe improperly imputed")
        keep = row["batch"] != "C" and all(
            int(row[f + "_cells"]) >= 40 and int(row[f + "_shared"]) >= 5000 for f in ("fib", "epi")
        )
        require(row["eligible"] == str(keep) and (key in points) == keep, "Changed skin eligibility")
        if not keep:
            continue
        eligible.add(key)
        pt = points[key]
        require(
            pt["eligible"] and pt["batch"] == row["batch"] and pt["sample"] == row["sample"],
            "Skin label",
        )
        for f in ("fib_", "epi_"):
            for col in ("cells", "n", "total", "shared", "collagen", "without_pair"):
                require(pt[f + col] == int(row[f + col]), "Skin count " + f + col)
            require(pt[f + "without_pair"] == pt[f + "shared"] - pt[f + "collagen"], "Skin exposure")
            for den, value in (
                ("total", "cpm"),
                ("shared", "shared_cpm"),
                ("without_pair", "without_pair_cpm"),
            ):
                field = f + value
                if pt["gene"] == "Rhoq" and den != "total":
                    require(pt[field] is None and not row[field], "Rhoq shared denominator")
                else:
                    rate = pt[f + "n"] * 1e6 / pt[f + den]
                    require(close(pt[field], rate) and close(row[field], rate), "Skin rate " + field)
    require(eligible == points.keys(), "Unmatched skin points")


def verify_detection(tables):
    """Rebuild the section expectation from every cell class in the offline downloads."""
    strata = {}
    for v in tables["lineages"]:
        p = float(v["det50"])
        n, cells = int(v["n"]), int(v["cells"])
        require(
            cells > 0 and n >= 0 and 0 <= p <= 1 and (n == 0) == (p == 0),
            "Lineage detection bounds",
        )
        row = strata.setdefault((v["region"], v["gene"]), {})
        require(v["type"] not in row, "Duplicate lineage")
        row[v["type"]] = (cells, p)
    for v in tables["sections"]:
        for g in ("Cdc42", "Rhoj"):
            parts = strata.pop((v["region"], g))
            size = sum(n for n, _ in parts.values())
            weighted = sum(n * y for n, y in parts.values()) / size
            p = float(v[g + "_det50"])
            # Both the section and the individual lineages have six significant figures.
            require(
                size == int(v["cells50"]) and 0 <= p <= 1 and math.isclose(weighted, p, rel_tol=1.02e-5),
                "Section detection",
            )
    require(not strata, "Extra lineage groups")


def verify_rates(tables, payload):
    verify_detection(tables)
    scope = {(v["side"], v["scope"], v["gene"]): v for v in tables["scopes"]}
    require(len(scope) == len(payload["scopes"]) == len(tables["scopes"]) == 444, "Scope count")
    for x in payload["scopes"]:
        key = x["side"], x["scope"], x["gene"]
        r = scope[key]
        require(
            int(r["molecules"]) == x["molecules"]
            and int(r["denominator"]) == x["denominator"]
            and (int(r["cells"]) if r["cells"] else None) == x["cells"]
            and (
                (
                    close(r["cpm"], 1e6 * x["molecules"] / x["denominator"])
                    and close(x["cpm"], r["cpm"])
                    and close(x["per10k"] * 100, r["cpm"])
                )
                if x["denominator"]
                else (
                    x["molecules"] == 0
                    and r["cpm"] == r["per10k"] == ""
                    and x["cpm"] is None
                    and x["per10k"] is None
                )
            ),
            "Chart rate " + str(key),
        )

    def rate(side, name, g):
        r = scope[side, name, g]
        return 1e6 * int(r["molecules"]) / int(r["denominator"])

    ranges = {(r["scope"], r["gene"]): r for r in payload["intervals"]}
    require(
        len(ranges) == len(payload["intervals"]) == len(tables["block_sensitivity"]), "Spatial draws"
    )
    for row in tables["block_sensitivity"]:
        v, g = row["scope"], row["gene"]
        window = ranges[v, g]
        require(
            close(row["fold"], rate("R", v, g) / rate("S", v, g))
            and all(close(row[k], window[k]) for k in row if k not in ("scope", "gene"))
            and 0 < window["finite"] <= window["draws"] == 5000
            and window["low"] <= window["high"],
            "Spatial draws or point estimate changed " + g,
        )
        if v == "intersection" and g in ("Cdc42", "Rhoj"):
            require(window["finite"] == 5000, "Missing main comparison draws")
    ratios = {}
    for gene in ("Rhoj", "Cdc42"):
        a, b = [rate(k, "intersection", gene) for k in "SR"]
        ratios[gene] = {"s": a, "r": b, "fold": b / a}
        states = [r for r in tables["shared_states"] if r["gene"] == gene]
        for side, n in (("S", 55598), ("R", 31528)):
            target = scope[side, "intersection", gene]
            key = side.lower()
            require(
                sum(int(r["cells_" + key]) for r in states) == int(target["cells"]) == n
                and sum(int(r["n_" + key]) for r in states) == int(target["molecules"])
                and sum(int(r["exposure_" + key]) for r in states) == int(target["denominator"]),
                "State partition",
            )
        require(
            close(sum(float(r["composition"]) + float(r["within"]) for r in states), b - a),
            "State shift",
        )
    for field in ("module_contrasts", "module_association"):
        t = tables[field]
        p = [(int(r["extreme"]) + 1) / (int(r["draws"]) + 1) for r in t]
        adj = bh(p)
        require(
            min(adj) > 0.05
            and all(
                close(a, r["p_empirical"]) and close(b, r["padj_empirical"])
                for a, b, r in zip(p, adj, t, strict=True)
            ),
            "Module reference " + field,
        )
    verify_skin(tables["skin_labels"], payload["skin"])
    return ratios


def verify_figures(page, tables):
    """Check the atlas maps and both filtered and unfiltered screens from the downloads."""
    d = json.loads(script(page, "st-data"))
    for s in d["sections"]:
        region = s["region"]
        t = [r for r in tables["map_bins"] if r["region"] == region]
        for field, col in zip("xytcr", ("bx", "by", "total", "Cdc42", "Rhoj"), strict=True):
            require(d["maps"][region][field] == [int(r[col]) for r in t], "Map count " + region)
    require(len(d["maps"]) == len(d["sections"]) == 15, "Missing section")
    for short, long, keys, suffix in (
        ("modcon", "module_contrasts", ("contrast", "type", "module"), "_depth"),
        ("modass", "module_association", ("region", "type", "gene", "module"), "_far"),
    ):
        t = tables[long]

        def index(r, keys=keys):
            return tuple(r[k] for k in keys)

        main = {index(r): r for r in t if r["variant"] == "all cells"}
        other = {index(r): r for r in t if r["variant"] != "all cells"}
        require(len(main) + len(other) == len(t) and len(main) == len(d[short]), "Screen inventory")
        for row in d[short]:
            k = index(row)
            r = main.pop(k)
            require(all(close(row[u], r[u]) for u in ("z", "log2fc", "padj_empirical")), "Screen value")
            for u in ("z", "log2fc"):
                value = row[u + suffix]
                require(close(value, other[k][u]) if k in other else value is None, "Sensitivity row")
        require(not main, "Missing screen row")
    return {name: len(d[name]) for name in ("sections", "maps", "states", "modcon", "modass")}


def audit_links(page, name, ids, targets):
    markup = re.sub(rb"<script\b[^>]*>.*?</script>", b"", page, flags=re.DOTALL)
    ids[name] = {x.decode() for x in re.findall(rb'\bid="([^"]+)"', markup)}
    require(b"@@XR_" not in markup and b"@@DATA@@" not in markup, "Template fragment")
    for raw in re.findall(rb'<a\b[^>]*\bhref="([^"]*)"', markup):
        link = urlsplit(raw.decode())
        if link.scheme:
            require(link.scheme == "https" and link.hostname, "Unexpected external scheme")
            continue
        require(not link.netloc, "External relative link")
        target = (
            ((ROOT / name).parent / unquote(link.path)).resolve().relative_to(ROOT).as_posix()
            if link.path
            else name
        )
        require(target in serve.ALLOWED and (ROOT / target).is_file(), "Unserved link " + target)
        if target in PAGES and link.fragment:
            targets.add((target, unquote(link.fragment)))


def verify_browser(name, proof, payload, signatures):
    st = name == serve.TUMOR_INDEX
    prefix = "yummer_" if name == serve.MOUSE_INDEX else ""
    path = ROOT / name
    log = TUMOR_LOG if st else LOG / (prefix + "browser.json")
    b = read(log)
    h = sha(path)
    if st:
        require(
            b == proof and h == b["report_sha256"] and payload == b["payload_sha256"], "Tissue proof"
        )
        directory = SCREENS / "cdc42_rhoj"
        sources = proof["sources"]
        expected = set(TARGETS)
    else:
        require(
            b["status"] == "verified"
            and not b["errors"]
            and h == proof["sha256"] == b["html_sha256"] == b["local_copy_sha256"]
            and proof["html"] == name
            and proof["bytes"] == path.stat().st_size
            and proof["browser_sha256"] == sha(log),
            "Report or browser evidence differs " + name,
        )
        directory = SCREENS / ("yummer" if prefix else "")
        sources = proof["inputs"] | proof["generator"]
        expected = {"top", *mouse_browser.SHOTS}
        if not prefix:
            expected.update(browser_check.REPORT_SHOTS)
    require(proof["full_screenshots"] and proof["status"] == "verified", "Only a partial build " + name)
    for k, v in sources.items():
        require(signatures.setdefault(k, v) == v, "Conflicting report source " + k)
    displays = {}
    require(set(b["sizes"]) == {"390", "1440"}, "Viewport inventory")
    for width, data in b["sizes"].items():
        it = data["interactive"]
        require(
            not it["errors"] and it["viewport"] == [int(width), 844 if width == "390" else 960],
            "Browser errors",
        )
        c = it["comparison"] if st else it["mouse"]["comparison"]
        require(
            c
            == {
                "scopeViews": 36,
                "skinViews": 7,
                "hovers": 2,
                "details": 9,
                "downloads": 30,
                "payload": payload,
                "version": sha(RESULTS / "verify.json"),
            },
            "Browser did not exercise shared evidence",
        )
        require(expected == set(data["screenshots"]), "Screenshot inventory " + name)
        for fragment, record in data["screenshots"].items():
            png = directory / f"{width}-{fragment}.png"
            require(
                sha(png) == record["sha256"] and record["size"] == it["viewport"],
                "Screenshot " + str(png),
            )
        displays[width] = len(data["screenshots"])
    return {"html_sha256": h, "browser_sha256": sha(log), "screenshots": displays}


def main():
    os.umask(0o077)
    reports, ids, targets, inputs = {}, {}, set(), {}
    payload = None
    graph = {}
    for name, log in zip(
        PAGES,
        (ROOT / reconciliation.RECEIPT, LOG / "yummer_report.json", LOG / "report.json"),
        strict=True,
    ):
        html = (ROOT / name).read_bytes()
        block = script(html, "xr-data")
        if payload is None:
            payload = digest(block)
            packet = json.loads(block)
            tables = verify_tables(packet)
            graph = verify_figures(html, tables)
            ratios = verify_rates(tables, packet)
            for k, key in (
                ("version", "verify"),
                ("history", "history"),
                ("portability", "portability"),
            ):
                require(packet[k] == sha(RESULTS / (key + ".json")), "Changed study receipt " + key)
        require(
            payload == digest(block) and html.count(b'id="gt-compare"') == 1,
            "Mismatched payload " + name,
        )
        audit_links(html, name, ids, targets)
        proof = read(log)
        if name == serve.TUMOR_INDEX:
            atlas = proof["sources"] | {name: proof["report_sha256"]}
        else:
            require(
                atlas.items() <= proof["inputs"].items()
                and reconciliation.RECEIPT not in proof["inputs"],
                "Incomplete or non-replayable atlas inputs " + name,
            )
        reports[name] = verify_browser(name, proof, payload, inputs)
        reports[name]["report_receipt_sha256"] = sha(log)
        print("Verified", name, reports[name], flush=True)
    for page, target in targets:
        require(target in ids[page], "Unresolved target " + page + "#" + target)
    for k, v in inputs.items():
        p = ROOT / k
        require(p.resolve().is_relative_to(ROOT) and sha(p) == v, "Stale source " + k)
    result = {
        "status": "verified",
        "pages": reports,
        "payload_sha256": payload,
        "downloads": len(tables),
        "fragments": len(targets),
        "sources": len(inputs),
        "tissue": graph,
        "shared_tumor_calls": ratios,
        "checker_sha256": sha(Path(__file__)),
    }
    writej(LOG / "reconciliation.json", result)
    print("Same data in all three reports", payload, len(inputs), "source files", ratios, flush=True)


if __name__ == "__main__":
    main()
