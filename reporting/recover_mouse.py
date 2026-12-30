"""Recover the private aggregate downloads embedded in the archived UCI release.

This extracts byte-identical tables, without executing any archived code. The
historical HPC run also produced private intermediate files absent from Git.
Do not create placeholders for them or treat this export as a fresh analysis.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import zlib
from pathlib import Path

SOURCE = "reports/yummer.html"
COMMIT = "7359126074e5e02cf193361fc17a063c6032b03e"
SHA = "e1d3369eee16f26a39c790dff0b459352cda0fd95d36184d602155c91b42867c"
EXPORT = "results/yummer_archive"
CROSS = "results/gtpase_skin_tumor"
MANIFEST = f"{EXPORT}/manifest.json"
PV = {
    "contrasts": "wall-distance-contrasts",
    "genes": "wall-distance-genes",
    "local": "wall-local-matches",
    "size": "wall-size-context",
    "markers": "marker-neighborhoods",
    "joint": "conditional-overlap",
    "density": "cells-per-area",
    "optical": "perivascular-stains",
}


def require(test, reason):
    if not test:
        raise ValueError("YUMMER archive · " + reason)


def payloads(root: Path):
    page = (root / SOURCE).read_bytes()
    require(hashlib.sha256(page).hexdigest() == SHA, "source page changed")
    scripts = dict(
        re.findall(rb'<script [^>]*id="([\w-]+)"[^>]*>(.*?)</script>', page, re.DOTALL)
    )
    data = json.loads(scripts[b"ym-data"])
    gt = json.loads(scripts[b"gt-data"])
    xr = json.loads(scripts[b"xr-data"])
    require(set(PV) == set(data["pv"]["downloads"]), "perivascular inventory")
    files = {}
    entries = {}

    def include(path, label, content, sha, rows=None, size=None):
        require(path not in files, f"duplicate {path}")
        require(
            hashlib.sha256(content).hexdigest() == sha, f"SHA-256 mismatch in {path}"
        )
        n = len(content.splitlines()) - 1
        require(rows is None or n == rows, f"row count changed in {path}")
        require(size is None or len(content) == size, f"length changed in {path}")
        files[path] = content
        entries[path] = {
            "label": label,
            "rows": n,
            "bytes": len(content),
            "sha256": sha,
        }

    for key, name, src in (
        ("whole", "comparison", data),
        ("tumor", "contrasts", data["tumor"]),
    ):
        include(
            f"{EXPORT}/{key}/{name}.tsv",
            f"{key} · {name}",
            zlib.decompress(base64.b64decode(src["table"], validate=True)),
            src["table_sha256"],
        )
    for key, name in (("effects", "effects"), ("panel", "yummer_gene_counts")):
        item = data["response"][key]
        include(
            f"{EXPORT}/response/{name}.tsv",
            f"response · {name}",
            base64.b64decode(item["b64"], validate=True),
            item["sha"],
            size=item["bytes"],
        )
    for key, name in PV.items():
        item = data["pv"]["downloads"][key]
        include(
            f"{EXPORT}/perivascular/{name}.tsv",
            f"perivascular · {name}",
            base64.b64decode(item["b64"], validate=True),
            item["sha"],
            item["rows"],
            item["bytes"],
        )
    for item in gt["files"]:
        key = item["id"]
        require(re.fullmatch("[a-z0-9_]+", key), "GTPase filename")
        include(
            f"{EXPORT}/gtpase/{key}.tsv",
            item["label"],
            zlib.decompress(
                base64.b64decode(scripts[item["z"].encode()], validate=True)
            ),
            item["sha"],
            item["rows"],
            item["bytes"],
        )
    for item in xr["files"]:
        name = item["name"]
        require(re.fullmatch("[a-z0-9_]+", name), "reconciliation filename")
        include(
            f"{CROSS}/{name}.tsv",
            item["title"],
            base64.b64decode(item["data"], validate=True),
            item["sha"],
            item["rows"],
        )
    require(
        len(gt["files"]) == 123 and len(xr["files"]) == 30, "GTPase release inventory"
    )
    ledger = {
        "source": SOURCE,
        "commit": COMMIT,
        "sha256": SHA,
        "scope": "Internal. Downloads in the archived report. Some are selected rows or columns.",
        "tables": entries,
    }
    files[MANIFEST] = (
        json.dumps(ledger, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    return data, files


def verify(root: Path, *, write=False):
    """Verify every byte against the pinned report. Never overwrite changed data."""
    data, files = payloads(root)
    for path, content in files.items():
        target = root / path
        if target.exists() or not write or path.startswith(CROSS + "/"):
            require(
                target.is_file() and target.read_bytes() == content,
                f"missing or changed {path}",
            )
    if write:
        for path, content in files.items():
            target = root / path
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with target.open("xb") as stream:
                    stream.write(content)
                require(target.read_bytes() == content, f"readback of {path}")
    return data


def check_local(root: Path, data):
    """Optional read-only audit of original, untracked HPC3 geometry outputs."""
    directory = root / "results/yummer"
    count = scripts = 0
    for folder, version, keys in (
        (directory, data["version"], ("files",)),
        (directory / "tumor", data["tumor"]["version"], ("inputs", "local")),
    ):
        receipt = (folder / "verification.json").read_bytes()
        require(
            hashlib.sha256(receipt).hexdigest() == version, "local geometry receipt"
        )
        release = json.loads(receipt)
        require(release["status"] == "verified", "local geometry status")
        for key in keys:
            for name, digest in release[key].items():
                require(
                    hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest,
                    name,
                )
                count += 1
        for name, digest in release["scripts"].items():
            path = (root / name).resolve()
            require(path.is_relative_to(root) and path.is_file(), f"missing dependency {name}")
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
            scripts += 1
    for path, download in (
        ("comparison.tsv", "whole/comparison.tsv"),
        ("tumor/contrasts.tsv", "tumor/contrasts.tsv"),
    ):
        require(
            (directory / path).read_bytes() == (root / EXPORT / download).read_bytes(),
            path,
        )
    planes = 0
    for sample in data["samples"]:
        name = sample["name"]
        for key, (digest, encoded) in sample["layers"].items():
            target = (
                directory / "tumor" / name / "view.zlib"
                if key == "region"
                else directory / name / "viewer" / (key + ".zlib")
            )
            content = target.read_bytes()
            require(
                content == base64.b64decode(encoded, validate=True), f"{name} {key}"
            )
            require(
                hashlib.sha256(zlib.decompress(content)).hexdigest() == digest,
                f"decoded {key}",
            )
            planes += 1
    print(
        f"Verified both geometry receipts, {count} recorded files and {scripts} script and dependency entries."
    )
    print(
        f"Matched two aggregate tables and {planes} display planes to the private HPC3 outputs."
    )


HIGH_RES = "results/yummer_qc"


def read_dapi(root: Path, name, fields):
    """Return only the masked, 4-bit presentation layer. No cell, profile or sample coordinates."""
    import numpy as np
    record = json.loads((root / HIGH_RES / "fields.json").read_text())[name]
    require(record["fields"] == fields and record["pixel_um"] == 1, "field metadata")
    payload = (root / HIGH_RES / (name + ".zlib")).read_bytes()
    raw = zlib.decompress(payload)
    require(hashlib.sha256(raw).hexdigest() == record["sha256"], "DAPI checksum")
    return np.frombuffer(raw, np.uint8).reshape(fields, 200, 200)


def check_cache(root: Path, data, write_views=False):
    """Optional independent pixel replay from the original 1 µm cache and base maps."""
    import numpy as np

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    count = presets = 0
    meta = {}
    directory = root / HIGH_RES
    for sample in data["samples"]:
        name = sample["name"]
        source = root / "runs/cache/yummer" / name
        output = root / "results/yummer" / name
        views = json.loads((output / "viewer/views.json").read_bytes())
        require(
            digest(output / "base/receipt.json") == views["prediction"], "model receipt"
        )
        receipt = json.loads((output / "base/receipt.json").read_bytes())
        require(digest(source / "intake.json") == receipt["inputs"], "section intake")
        intake = json.loads((source / "intake.json").read_bytes())
        for path in ("dapi.npy", "support.npz"):
            require(digest(source / path) == intake["files"][path], f"cache {path}")
        require(
            digest(output / "base/maps.npz") == receipt["files"]["maps.npz"], "base map"
        )
        with np.load(output / "base/maps.npz") as maps:
            ids, raw, unknown = maps["ids"], maps["raw"], maps["unknown"]
        with np.load(source / "support.npz") as support:
            tissue = support["main"]
        dapi = np.load(source / "dapi.npy", mmap_mode="r")
        lo, hi = np.quantile(dapi[tissue], [0.01, 0.995])
        require([lo, hi] == views["range"], "display limits")

        def plane(key, dtype, side, item=sample):
            compressed = base64.b64decode(item["layers"][key][1], validate=True)
            buf = np.frombuffer(zlib.decompress(compressed), dtype=dtype)
            if dtype == "u1":
                buf = np.column_stack((buf & 15, buf >> 4))
            return buf.reshape(-1, side, side)

        def intensity(values, low, high):
            return np.rint(
                15 * np.clip((values - low) / (high - low), 0, 1) ** 0.65
            ).astype(np.uint8)

        masks = plane("codes", "<u2", 200)
        coarse = plane("overview", "u1", 40)
        detail = plane("detail", "u1", 200)
        require(int(tissue.sum()) == sample["roi"]["0"][0], "supported area")
        high_res = np.zeros_like(masks, dtype=np.uint8)
        for j, row in enumerate(sample["tiles"]):
            t = dict(zip(data["keys"], row, strict=True))
            x, y = t["x_um"], t["y_um"]
            sl = np.s_[y : y + 200, x : x + 200]
            patch = np.zeros((200, 200), np.uint16)
            labels = np.zeros_like(patch)
            local = tissue[sl]
            height, width = local.shape
            patch[:height, :width] = np.where(local, dapi[sl], 0)
            labels[:height, :width] = np.where(
                ids[sl] > 0, 2 * ids[sl] + 1 + (~raw[sl]), local * (1 + unknown[sl])
            )
            if sample["angle"] == 90:
                patch, labels = np.rot90(patch), np.rot90(labels)
            require(np.array_equal(labels, masks[j]), "wall IDs and evidence")
            average = patch.reshape(40, 5, 40, 5).mean(axis=(1, 3))
            require(
                np.array_equal(intensity(average, lo, hi), coarse[j]), "overview DAPI"
            )
            high_res[j] = intensity(patch, lo, hi)
            if j in sample["presets"]:
                index = sample["presets"].index(j)
                require(
                    np.array_equal(intensity(patch, lo, hi), detail[index]),
                    "detail DAPI",
                )
                presets += 1
            count += 1
        raw = high_res.tobytes()
        meta[name] = {
            "pixel_um": 1, "fields": len(high_res), "shape": [200, 200],
            "levels": 16, "angle_ccw": sample["angle"], "quantiles": [0.01, 0.995],
            "range": [float(lo), float(hi)], "power": 0.65,
            "source_intake": receipt["inputs"], "map_receipt": views["prediction"],
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        target = directory / (name + ".zlib")
        if write_views and not target.exists():
            directory.mkdir(exist_ok=True)
            with target.open("xb") as stream:
                stream.write(zlib.compress(raw, 9))
        require(zlib.decompress(target.read_bytes()) == raw, "1 µm detail replay")
    manifest = directory / "fields.json"
    if write_views and not manifest.exists():
        with manifest.open("x") as stream:
            json.dump(meta, stream, indent=2, sort_keys=True)
            stream.write("\n")
    require(json.loads(manifest.read_text()) == meta, "display metadata changed")
    print(f"Replayed {count:,} full-resolution wall and DAPI fields and matched {presets} original detail images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Restore missing YUMMER exports only"
    )
    parser.add_argument(
        "--check-local",
        action="store_true",
        help="Also audit the private HPC3 geometry outputs",
    )
    parser.add_argument(
        "--check-cache",
        action="store_true",
        help="Also recompute all display fields from the private 1 µm cache",
    )
    parser.add_argument(
        "--write-views", action="store_true", help="Recover any missing 1 µm DAPI presentation assets"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = verify(root, write=args.write)
    print("Verified 135 YUMMER exports and 30 matching reconciliation tables.")
    if args.check_local or args.check_cache or args.write_views:
        check_local(root, data)
    if args.check_cache or args.write_views:
        check_cache(root, data, args.write_views)
