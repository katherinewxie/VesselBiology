"""Acquire only public GEO counts, centroids, and metadata needed for a size check."""

import csv
import gzip
import os
import re
import subprocess

from arborst.common import readj, require, sha, writej

from ..core import private
from .base import HERE, RESULTS, WORK

SOURCE = "https://ftp.ncbi.nlm.nih.gov/geo/"
SERIES = SOURCE + "series/GSE319nnn/GSE319706/"
SOFT = "GSE319706_family.soft.gz"
EXPECTED = {
    SOFT: "f158010e14c7531209ae2e1fe2bfeaa7d6a405bc9b71181c4d8874a41f0984bf",
    "filelist.txt": "c4584aea9dbe66ec351310a73a0005d738dd2e6ff9fb0e3c2f6e678b24ca4dd3",
}
ACCESSIONS = [f"GSM95241{i}" for i in range(30, 38)]
DATA = WORK / "public"
OUTPUT = RESULTS / "public"


def download(url, target, size=None, checksum=None):
    limit = size or 5000000

    def valid(p):
        return (
            p.is_file()
            and (size is None or p.stat().st_size == size)
            and (not checksum or sha(p) == checksum)
        )

    if not valid(target):
        require(not target.exists(), f"Changed previous public download {target.name}")
        tmp = target.with_suffix(target.suffix + f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "25",
                "--max-time",
                "160",
                "--max-filesize",
                str(limit),
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        require(valid(tmp), "Public file mismatch")
        os.replace(tmp, target)
    return sha(target)


def metadata():
    for k, v in EXPECTED.items():
        require(sha(DATA / k) == v, "GEO metadata changed")
    with gzip.open(DATA / SOFT, "rt") as f:
        text = f.read()
    require("!Series_pubmed_id = 42897261" in text, "Unexpected study")
    records = {z.splitlines()[0]: z for z in text.split("^SAMPLE = ")[1:]}
    require(
        len(records) == 9 and "YUMMER1.7 Large - Small" in records["GSM9524129"],
        "Review the unlabelled core",
    )
    return records


def inventory(gsm):
    j = ACCESSIONS.index(gsm)
    rec = metadata()[gsm]
    label = "Large" if j < 4 else "Small"
    title = f"YUMMER1.7 {label} {j % 4 + 1}"
    require(
        f"!Sample_title = {title}\n" in rec
        and "No therapeutic intervention" in rec
        and "Mus musculus" in rec
        and "FFPE" in rec,
        "Wrong sample",
    )
    with open(DATA / "filelist.txt") as f:
        entries = {
            r["Name"]: int(r["Size"])
            for r in csv.DictReader(f, delimiter="\t")
            if r["Name"].startswith(gsm + "_")
        }
    files = {}
    for suffix in ("cell_feature_matrix.h5", "cells.csv.gz"):
        (k,) = [k for k in entries if k.endswith("_" + suffix)]
        require(
            re.fullmatch(gsm + r"_003618[89]_region_[1-7]_" + re.escape(suffix), k)
            and entries[k] < 20000000,
            "Review public path",
        )
        url = SOURCE + "samples/GSM9524nnn/" + gsm + "/suppl/" + k
        require(url.replace("https://", "ftp://") in rec, "GEO file association")
        files[k] = [url, entries[k]]
    return {
        "gsm": gsm,
        "title": title,
        "size": label,
        "slide": next(iter(files)).split("_")[1],
        "files": files,
    }


def fetch(i):
    private(DATA)
    private(OUTPUT)
    if i == "metadata":
        for name, tab in [(SOFT, "soft"), ("filelist.txt", "suppl")]:
            print(download(SERIES + tab + "/" + name, DATA / name, checksum=EXPECTED[name]))
        metadata()
        return
    record = inventory(ACCESSIONS[i])
    frozen = HERE / "public_hashes.json"
    expected = readj(frozen) if frozen.is_file() else {}
    record["hashes"] = {
        k: download(url, DATA / k, size, expected[k] if expected else None)
        for k, (url, size) in record["files"].items()
    }
    print(record["title"], record["slide"], record["hashes"])
    writej(DATA / (ACCESSIONS[i] + ".json"), record)


if __name__ == "__main__":
    fetch(int(os.environ["SLURM_ARRAY_TASK_ID"]) if os.getenv("SLURM_ARRAY_TASK_ID") else "metadata")
