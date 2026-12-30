"""Public GEO inputs by expected SHA-256, with bounded atomic download."""

from __future__ import annotations

import gzip
import os
import re
import subprocess
from pathlib import Path

from arborst.common import require, sha

from .base import WORK

DIRECTORY = WORK / "public"


def url_for(filename):
    name = filename.split("_")[0]
    require(re.fullmatch(r"GSE\d{5,7}", name), "Use a GEO series or specify an HTTPS URL")
    sub = (
        "soft"
        if filename.endswith("_family.soft.gz")
        else "matrix"
        if filename.endswith("_series_matrix.txt.gz")
        else "suppl"
    )
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{name[:-3]}nnn/{name}/{sub}/{filename}"


def fetch(pins, urls=None):
    DIRECTORY.mkdir(exist_ok=True)
    paths = []
    records = {}
    for name, digest in pins.items():
        path = DIRECTORY / name
        require(
            path.name == name and re.fullmatch("[0-9a-f]{64}", digest), "Unsafe public path or digest"
        )
        url = urls[name] if urls and name in urls else url_for(name)
        require(url.startswith("https://"), "Require HTTPS")
        if not path.is_file():
            tmp = path.with_suffix(f".{os.getpid()}.part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "25",
                    "--retry",
                    "2",
                    "--max-time",
                    "300",
                    "--max-filesize",
                    "170000000",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            require(sha(tmp) == digest, "Updated public input " + name)
            tmp.replace(path)
        require(sha(path) == digest, "Recheck public data " + name)
        paths.append(path)
        records[url] = digest
    return paths, records


def samples(path):
    with gzip.open(Path(path), "rt", encoding="utf-8", errors="replace") as stream:
        text = stream.read()
    parts = re.split(r"^\^SAMPLE = (GSM\d+)\s*$", text, flags=re.MULTILINE)
    results = dict(zip(parts[1::2], parts[2::2], strict=True))
    require(len(parts) == 2 * len(results) + 1 and results, "GEO metadata")
    return results


def field(part, key):
    matches = re.findall(r"^!Sample_" + re.escape(key) + r" = (.+)$", part, flags=re.MULTILINE)
    require(len(matches) == 1, "Non-unique GEO variable " + key)
    return matches[0].strip()
