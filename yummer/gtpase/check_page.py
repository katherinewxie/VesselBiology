"""Verify installed private HTML, all mouse RNA packets, tables and browser evidence."""

import base64
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import now, readj, require, sha, writej
from reporting.gtpase import FILES
from reporting.mouse_browser import SHOTS

from .base import DEST, SAMPLES_SKIN, WORK, loadtab

LOG = Path("runs/illustrated")
IMAGES = Path("runs/cache/illustrated/browser")


def decode(encoded):
    body = base64.b64decode(encoded, validate=True)
    reader = zlib.decompressobj()
    raw = reader.decompress(body) + reader.flush()
    require(reader.eof and not reader.unused_data and not reader.unconsumed_tail, "Bad RNA stream")
    return raw


def recover(meta, packets, bytes_per_entry):
    """Read by gene, independently reconstructing each little-endian byte plane."""
    n, m = len(meta["genes"]), meta["size"]
    step = meta["step"]
    require(meta["bytes"] == bytes_per_entry and step > 0, "Map item width")
    require(len(meta["blocks"]) == (n + step - 1) // step, "Packet inventory")
    data = np.empty((n, m), dtype=np.uint32)
    for block, key in enumerate(meta["blocks"]):
        start = block * step
        end = min(n, start + step)
        raw = decode(packets.pop(key))
        parts = np.frombuffer(raw, "u1").reshape(bytes_per_entry, end - start, m)
        result = np.zeros((end - start, m), np.uint32)
        for part in parts[::-1]:
            result = (result << 8) | part
        data[start:end] = result
    require(len(set(meta["genes"])) == n, "Ambiguous gene lookup")
    return data


def audit_arrays(d, packets, proof):
    sg = loadtab("skin_groups")
    s = d["skin"]
    table = sg[["sample", "sub_sample", "batch", "lineage", "leiden_sub", "n", "total", "common"]]
    require(
        table.values.tolist() == s["groups"]
        and SAMPLES_SKIN == s["samples"]
        and sg.n.sum() == 107778
        and sg.sub_sample.nunique() == 16
        and sg.leiden_sub.nunique() == 60
        and sg.lineage.nunique() == 14,
        "Library, population or count mismatch",
    )
    x = recover(s, packets, 4)
    require(
        x.shape == (21485, 1376) and np.array_equal(x[s["genes"].index("Rhoq")], s["initial"]),
        "Atlas dimensions",
    )
    detected, extras = np.split(x, 2, axis=1)
    with np.load(WORK / "skin_bulk.npz") as z:
        require(
            s["genes"] == z["genes"].tolist()
            and np.array_equal(detected.T, z["detected"])
            and np.array_equal(detected.T.astype("i8") + extras.T, z["counts"]),
            "Incorrect atlas counts or detections",
        )
        for i, mask in enumerate(z["retained"]):
            require(np.array_equal((np.array(s["flags"]) >> i) & 1, mask), "Panel retention error")
    checks = proof["summary"]["skin"]
    require(
        int(detected.sum() + extras.sum()) == checks["counts"]
        and int(detected.sum()) == checks["detected"],
        "Atlas total",
    )
    maps = d["maps"]
    a = recover(maps, packets, 2)
    require(
        a.shape == (5006, 1458)
        and "Rhoq" not in maps["genes"]
        and np.array_equal(a[maps["genes"].index("Rhoj")], maps["initial"]),
        "Spatial data shape",
    )
    tiles = loadtab("spatial_tiles").query("group=='tumor'")
    begin = 0
    for side, points in zip("SR", maps["tiles"], strict=True):
        t = tiles[tiles.side == side]
        require(t[["x", "y", "cells", "total"]].values.tolist() == points, "Tile mismatch")
        y = a[:, begin : begin + len(points)].T
        with np.load(WORK / f"map_{side}.npz") as z:
            require(
                z["genes"].tolist() == maps["genes"]
                and np.array_equal(y, z["counts"])
                and np.array_equal(z["ids"], 1000 * t.y + t.x),
                "Spatial amount or coordinates",
            )
        require(
            np.array_equal(y.sum(1), t.total)
            and y.sum() == proof["summary"]["spatial"][side]["tumor_molecules"],
            "Map rates",
        )
        begin += len(points)
    require(begin == len(a.T), "Omitted tile")
    return {
        "skin_gene_strata": int(detected.size),
        "skin_units": int(detected.sum() + extras.sum()),
        "spatial_gene_tiles": int(a.size),
        "spatial_units": int(a.sum()),
    }


def audit_series(d):
    # Check every record against the relevant source without reusing any rendering code.
    lookups = [
        ("stroma", "stroma_details", "mode rule gene", ""),
        ("notch", "notch_spatial", "rule group mode gene", ""),
        ("regions", "regional_fields", "side x y", ""),
        ("within", "metabolic_samples", "sample", "scenario=='main'"),
        ("regional", "regional_estimates", "side anchor", ""),
        ("effects", "spatial_intervals", "gene group mode", "width==800 and shift==0"),
        ("distance", "near_sections", "gene side rule", ""),
        (
            "myeloid",
            "micro_intervals",
            "gene",
            "group=='myeloid' and mode=='Q20' and width==800 and shift==0",
        ),
        ("bulk", "transfer_samples", "gsm", ""),
        ("balance", "balance_libraries", "library", "group=='Fibroblast' and method=='atlas'"),
        ("pairs", "paired_changes", "mouse", "rule=='main'"),
    ]
    total = 0
    for key, table, fields, query in lookups:
        indices = fields.split()
        rows = pd.DataFrame(d[key]).set_index(indices, verify_integrity=True).sort_index()
        truth = loadtab(table)
        if query:
            truth = truth.query(query)
        if key == "stroma":
            ref = loadtab("stroma_check").query("mode=='Q20' and gene=='Ccl2+Ccl7'")
            groups = ref.pivot(index="rule", columns="side", values="cells")[["S", "R"]]
            require(
                len(rows) == len(truth) == 324 and d["gates"] == groups.T.to_dict("list"), "Stromal data"
            )
        if key == "notch":
            require(len(rows) == len(truth) == 126, "Incomplete endothelial contrasts")
        reference = truth.set_index(indices, verify_integrity=True).loc[rows.index, rows.columns]
        pd.testing.assert_frame_equal(
            rows, reference, check_dtype=False, check_exact=False, atol=1e-9, rtol=1e-8
        )
        total += len(rows)
    return total


def audit_document(raw, proof):
    tag = b'<script id="gt-data" type="application/json">'
    require(raw.count(tag) == 1 and b"@@GT_" not in raw, "Unresolved GTPase content")
    data, _, blocks = raw.split(tag, 1)[1].partition(b"</script>")
    d = json.loads(data)
    require(
        d["version"] == sha(DEST / "verify.json") and d["summary"] == proof["summary"], "Stale counts"
    )
    packets = {
        k.decode(): v
        for k, v in re.findall(
            rb'<script id="(gt-[^"]+)" type="application/octet-stream">([A-Za-z0-9+/=]+)</script>',
            blocks,
        )
    }
    require(set(FILES) == {v["id"] for v in d["files"]} and len(FILES) == len(d["files"]), "Table index")
    rows = 0
    for f in d["files"]:
        path = DEST / (f["id"] + ".tsv")
        extracted = decode(packets.pop(f["z"]))
        expected = proof["files"][path.resolve().relative_to(Path.cwd().resolve()).as_posix()]
        require(
            path.read_bytes() == extracted
            and hashlib.sha256(extracted).hexdigest() == f["sha"] == expected
            and len(extracted) == f["bytes"]
            and len(extracted.splitlines()) - 1 == f["rows"],
            "Missing or changed measurement " + f["id"],
        )
        rows += f["rows"]
    result = audit_arrays(d, packets, proof)
    require(not packets, "Unclaimed packets")
    return result | {
        "tables": len(FILES),
        "table_rows": rows,
        "chart_rows": audit_series(d),
        "payload": hashlib.sha256(data).hexdigest(),
    }


def audit_receipts(stem, prefix):
    page = Path("reports") / (stem + ".html")
    br = LOG / (prefix + "browser.json")
    report = readj(LOG / (prefix + "report.json"))
    browser = readj(br)
    key = sha(page)
    require(
        report["status"] == browser["status"] == "verified"
        and report["full_screenshots"]
        and key == report["sha256"] == browser["html_sha256"] == browser["local_copy_sha256"]
        and report["bytes"] == page.stat().st_size
        and report["html"] == page.as_posix()
        and report["browser_sha256"] == sha(br)
        and not browser["errors"],
        "Incomplete verification " + stem,
    )
    require(set(browser["sizes"]) == {"1440", "390"}, "Viewports")
    path = IMAGES / "yummer" if prefix else IMAGES
    views = {}
    for width, section in browser["sizes"].items():
        it = section["interactive"]
        g = it["mouse"]["gtpase"]
        require(
            not it["errors"]
            and it["requests"] == 0
            and g["charts"] == g["hovers"] == 11
            and g["downloads"] == len(FILES)
            and g["menus"] == 110
            and g["details"] == 32
            and g["keyboard"] == g["pointers"] == 2
            and g["version"] == sha(DEST / "verify.json"),
            "Browser check",
        )
        shots = section["screenshots"]
        require(set(SHOTS).issubset(shots) and "top" in shots, "Incomplete screenshots")
        for part, result in shots.items():
            f = path / f"{width}-{part}.png"
            require(
                sha(f) == result["sha256"] and result["size"] == it["viewport"],
                "Edited screenshot " + part,
            )
        views[width] = len(shots)
    return page, {"html": key, "browser": sha(br), "screens": views}


def main():
    os.umask(0o077)
    proof = readj(DEST / "verify.json")
    require(proof["status"] == "verified", "Revalidate study")
    details = {}
    common = None
    for name, prefix in [("yummer", "yummer_"), ("index", "")]:
        page, details[name] = audit_receipts(name, prefix)
        measured = audit_document(page.read_bytes(), proof)
        require(common is None or measured == common, "The two editions differ")
        common = measured
        print(name, details[name], measured, flush=True)
    writej(
        LOG / "gtpase.json",
        {
            "status": "verified",
            "utc": now(),
            "pages": details,
            "measured": common,
            "checker": sha(Path(__file__)),
            "analysis": sha(DEST / "verify.json"),
        },
    )


if __name__ == "__main__":
    main()
