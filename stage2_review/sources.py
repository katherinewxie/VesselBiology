"""Retrieve the public cell tables used for the Stage II review and verify each download.

Use from an authorized checkout with the frozen Step 01 catalog and the
Stage I native matrices. Only numeric data and segmentation files are read.
The source snapshot is checked against the original manifest and never executed.
"""

import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from arborst import acquire
from arborst.common import RAW, RES, RUN, readj, require, sha, writej
from rna_review.sources import STORE as PRIOR

REV = "47d6745c533a46b088179311b93ab056d06106d3"
STORE = RAW / "stage2_review"
CACHE = RUN / "cache/stage2_review/v1"
LOG = RUN / "stage2_review/v1"
OUT = RES / "stage2_review"
CELLS, POLYS, MATRIX, TX = (
    "cells.parquet",
    "cell_boundaries.parquet",
    "cell_feature_matrix.h5",
    "transcripts.parquet",
)
REMOTE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9357nnn"
SSC = (
    "cell_boundaries.parquet.gz",
    "cell_feature_matrix.h5",
    "cells.parquet.gz",
    "gene_panel.json.gz",
    "experiment.xenium.gz",
)


def snapshot(path):
    require(
        path.startswith(("vascular/", "results/vascular/")) and ".." not in path,
        "Unexpected source path",
    )
    data = Path(path).read_bytes()
    expected = inventory()[path]
    require(hashlib.sha256(data).hexdigest() == expected, "Changed snapshot " + path)
    return data


def inventory():
    manifest = LOG / "plan.json"
    require(sha(manifest) == "a028bd7b8d668f15249329966922e6b299f22e97dd06e8dcaee5cfe3c296d05a",
            "Unrecognized original review inventory")
    record = readj(manifest)
    require(record["source"] == REV, "Unrecognized source revision")
    return record["source_sha256"]


def roster():
    data = snapshot("results/vascular/samples.tsv")
    require(
        hashlib.sha256(data).hexdigest()
        == "904375d6dd495432714c2c7873cfc6e9235cdc48ddbd15f9e3bce3aa53fb0584",
        "Changed branch sample table",
    )
    rows = list(csv.DictReader(io.StringIO(data.decode()), delimiter="\t"))
    rows = [r for r in rows if not r["exclude"]]
    require(len(rows) == 108 and len({r["bundle"] for r in rows}) == 98, "Changed sample coverage")
    return rows


def path(bundle, name):
    require(
        "/" not in bundle and bundle.startswith("output-XETG") and name in (CELLS, POLYS, MATRIX, TX),
        "Invalid file",
    )
    for prefix in (RAW / "S-BIAD3788", PRIOR):
        candidate = prefix / bundle / name
        if candidate.is_file():
            return candidate
    return STORE / bundle / name


def native_jobs(layer):
    rs = roster()
    bs = {r["bundle"] for r in rs if layer == "regions" or r["cohort"] == "primary"}
    needed = {b + "/" + k for b in bs for k in ((CELLS, POLYS, MATRIX) if layer == "regions" else (TX,))}
    rows = [r for r in acquire.rows() if r["path"] in needed]
    require(len(rows) == len(needed) and len(rows) > 0, "Catalog missing expected files")
    if layer == "regions":
        require(len(rows) == 294 and sum(r["Size"] for r in rows) == 904086241, "Unexpected files")
    for r in sorted(rows, key=lambda r: (r["Name"], r["path"])):
        yield acquire.fileurl(r), path(*r["path"].split("/")), int(r["Size"])


def external_jobs():
    for i in range(1, 11):
        accession = "GSM" + str(9357154 + i)
        for name in SSC:
            base = "SSc" + str(i)
            file = f"{accession}_{base}_{name}"
            yield f"{REMOTE}/{accession}/suppl/{file}", STORE / "GSE312932" / base / name, None


def fetch(layer):
    os.umask(0o077)
    jobs = list(external_jobs() if layer == "external" else native_jobs(layer))
    print(
        layer,
        len(jobs),
        "files incl. available ones",
        sum(n or 0 for _, _, n in jobs),
        "bytes with catalog lengths",
        flush=True,
    )

    def one(job):
        url, p, n = job
        if n is None:
            with acquire.session().head(url, timeout=(25, 70)) as response:
                response.raise_for_status()
                length = response.headers.get("Content-Length")
                n = int(length) if length else None
                require(n is None or 0 < n < 128_000_000, "Unexpected GEO file length")
        acquire.get(url, p, n)
        rec = readj(acquire.receipt(p))
        require(
            0 < rec["bytes"] <= 500_000_000 and rec["url"] == url and rec["sha256"] == sha(p),
            "Unverified file",
        )
        return str(p), rec

    with ThreadPoolExecutor(3 if layer != "external" else 2) as pool:
        results = dict(pool.map(one, jobs))
    writej(STORE / f"{layer}.json", results)
    print(layer, "verified", len(results), sum(v["bytes"] for v in results.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layer", choices=["regions", "transcripts", "external"])
    fetch(p.parse_args().layer)
