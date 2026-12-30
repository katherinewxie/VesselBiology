"""Acquire an explicitly enumerated subset of S-BIAD3788 and CellAtlas.io.

Use streamed byte ranges with ETag checks, durable receipts and strict bounds.
This module does not execute study notebooks, scripts or serialized models.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import requests

from .common import CAT, MAN, RAW, now, readj, require, sha, writej

BIO = "https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD3788"
GIT = "312b87e1adcb2e687b76632878e84265b88c8437"
GH = "https://raw.githubusercontent.com/haniffalab/spatial_skin_atlas/" + GIT + "/"
PORTAL = "https://strapi-api-dot-haniffa-lab.nw.r.appspot.com/api/studies/spatial-skin-atlas"
ATLAS = "https://storage.googleapis.com/haniffalab/adult-skin/adata_xeniumonly.h5ad.final.filtered.withvalidation.clean"
ATLAS_SIZE = 8758088276
ATLAS_ETAG = '"a8c3f3c2147c101a3d64ac00070af8e3"'
RECORDS = {
    "study.json": BIO,
    "info.json": BIO + "/info",
    **{f"files0{i}.json": BIO + f"/files?limit=500&offset={i * 500}" for i in range(5)},
    "paper.html": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13863472/",
    "supplement.pdf": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04738-3/MediaObjects/41591_2026_4738_MOESM1_ESM.pdf",
    "atlas.json": PORTAL,
    "tree.json": "https://api.github.com/repos/haniffalab/spatial_skin_atlas/git/trees/main?recursive=1",
    "xenium.ipynb": GH + "processing_scripts/0_xenium_preprocessing.ipynb",
    "mapping.ipynb": GH + "processing_scripts/1_integrate_scrna_and_xenium.ipynb",
    "metadata.ipynb": GH + "figs/VisUtils_figs/check_metadata.ipynb",
}
SCANS = ("X0056853", "X0072771", "X0072869")
PILOT = "BK22-SKI-27-FO-1-S17-A1"
DAPI = "morphology_focus_0000.ome.tif"
BOUNDARIES = ("cell_boundaries.parquet", "nucleus_boundaries.parquet")
_local = threading.local()


def session():
    if not hasattr(_local, "http"):
        s = requests.Session()
        s.headers.update(
            {"User-Agent": "ArborST/0.1 (public research data audit)", "Accept-Encoding": "identity"}
        )
        _local.http = s
    return _local.http


def rows():
    files = []
    for i in range(5):
        d = readj(CAT / f"files0{i}.json")
        require(d["pagination"]["offset"] == len(files), "Invalid BioStudies pagination")
        files.extend(d["items"])
    n = readj(CAT / "info.json")["files"]
    require(len(files) == n == len({r["path"] for r in files}), "Partial or duplicate catalog")
    for f in files:
        p = Path(f["path"])
        require(
            not p.is_absolute() and ".." not in p.parts and f["file_owner"] == "S-BIAD3788",
            "Invalid release path",
        )
    return files


def fileurl(row):
    root = readj(CAT / "info.json")["httpLink"]
    require(
        root == "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/788/S-BIAD3788", "Check archive version"
    )
    return root + "/Files/" + quote(row["path"])


def raw(row):
    return RAW / "S-BIAD3788" / row["path"]


def receipt(p):
    return p.with_name(p.name + ".receipt.json")


def verify_file(p, size=None, expected=None):
    require(p.exists() and (size is None or p.stat().st_size == size), f"Unexpected size: {p}")
    require(not expected or sha(p) == expected, f"Checksum mismatch: {p}")


def get(url, p, size=None, *, start=0, end=None, etag=None, expected=None):
    """Range is half open. Resume only with a matching entity tag and range."""
    p = Path(p)
    if end is not None:
        require(0 <= start < end <= size, "Range outside file")
    count = size if end is None else end - start
    meta = {"url": url, "start": start, "end": end, "remote_size": size}
    if p.exists():
        old = readj(receipt(p)) if receipt(p).exists() else {}
        if old:
            require(all(old[k] == v for k, v in meta.items()), f"Source changed for {p}")
            require(not etag or old["etag"] == etag, "Remote version mismatch")
        elif not expected:
            raise ValueError(f"Missing receipt for {p}. Verify provenance before reuse.")
        verify_file(p, count, expected or old["sha256"])
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + ".part")
    state = part.with_name(part.name + ".json")
    for attempt in range(48):
        prev = readj(state) if state.exists() else {}
        tag = etag or prev.get("etag")
        resume = part.stat().st_size if part.exists() and tag and count else 0
        if resume and (resume >= count or any(prev.get(k) != v for k, v in meta.items())):
            resume = 0
        headers = {"If-Match": tag} if tag else {}
        if resume or end is not None:
            headers["Range"] = f"bytes={start + resume}-{start + count - 1}"
        try:
            with session().get(url, headers=headers, stream=True, timeout=(18, 100)) as response:
                response.raise_for_status()
                newtag = response.headers.get("ETag")
                require(not tag or newtag == tag, "ETag changed")
                if "Range" in headers:
                    require(
                        response.status_code == 206
                        and response.headers.get("Content-Range")
                        == f"bytes {start + resume}-{start + count - 1}/{size}",
                        f"Wrong Content-Range for {url}",
                    )
                if count and "Content-Length" in response.headers:
                    require(
                        int(response.headers["Content-Length"]) == count - resume,
                        f"Wrong range length {url}",
                    )
                writej(state, {**meta, "etag": newtag})
                with part.open("ab" if resume else "wb") as f:
                    for b in response.iter_content(1 << 20):
                        f.write(b)
            verify_file(part, count, expected)
            record = {
                **meta,
                "etag": newtag,
                "downloaded_at": now(),
                "sha256": sha(part),
                "bytes": part.stat().st_size,
            }
            writej(receipt(p), record)
            os.replace(part, p)
            state.unlink(missing_ok=True)
            print("verified", p, record["bytes"], flush=True)
            return p
        except requests.RequestException as e:
            if attempt == 47 or (
                e.response is not None and e.response.status_code in (401, 403, 404, 412)
            ):
                raise
            print("retry", p.name, attempt + 1, str(e)[-120:], flush=True)
            time.sleep(min(1.6**attempt, 20))


def catalog():
    lock = MAN / "sources.json"
    pin = readj(lock) if lock.exists() else {}
    for k, url in RECORDS.items():
        p = CAT / k
        if p.exists():
            verify_file(p, expected=pin.get(k, {}).get("sha256"))
        else:
            get(url, p, expected=pin.get(k, {}).get("sha256"))
    require(readj(CAT / "tree.json")["sha"] == GIT, "Upstream code changed")
    require(ATLAS in (CAT / "atlas.json").read_text(), "Atlas file not in study record")
    rows()
    if not pin:
        writej(
            lock,
            {
                k: {"url": v, "sha256": sha(CAT / k), "bytes": (CAT / k).stat().st_size}
                for k, v in RECORDS.items()
            },
        )


def scan_of(row):
    if row["path"].startswith("PostXeniumAkoya/"):
        return next(s for s in SCANS if s in row["path"])
    code = row["path"].split("__")[1]
    # Raw folder has an extra 6. This alias only proposes pairs. DAPI must verify them.
    return {"0056853": SCANS[0], "0072771": SCANS[1], "00728669": SCANS[2]}.get(code)


def scan_file(scan):
    return next(f for f in rows() if scan in f["path"] and f["Name"].endswith(".qptiff"))


def header(scan):
    return RAW / "ranges" / scan / "prefix.bin"


def acquisition_plan(action, mode, scan=None):
    jobs = []
    representatives = set()
    if action == "panel-qc":
        # One minimum-byte transcript file per panel outside the paired study.
        selected = set()
        for label in ("Xenium hSkin", "Xenium 5K + 100 custom"):
            q = min(
                (r for r in rows() if r["Name"] == "transcripts.parquet" and r["Library_type"] == label),
                key=lambda r: r["Size"],
            )
            selected.add(q["path"].split("/")[0])
        return [
            (r, raw(r), None)
            for r in rows()
            if r["path"].split("/")[0] in selected
            and r["Name"] in ("gene_panel.json", "transcripts.parquet")
        ]
    for row in rows():
        target = scan_of(row)
        k = row["Name"]
        pilot = PILOT in row["path"]
        if scan and scan != target:
            continue
        if action == "headers" and k.endswith(".qptiff"):
            jobs.append((row, header(target), 16 << 20))
        if action == "metadata":
            keep = k.endswith(".geojson") or k == "experiment.xenium"
            if k == "gene_panel.json":
                key = (row["Library_type"], row["path"].split("__")[1])
                keep = key not in representatives or bool(target)
                representatives.add(key)
            if keep:
                jobs.append((row, raw(row), None))
        if action == "fields" and target and (mode == "full" or pilot):
            if k in (*BOUNDARIES, "cells.parquet", DAPI, "transcripts.parquet", "metrics_summary.csv"):
                jobs.append((row, raw(row), None))
        if action == "crosswalk" and k == "cells.parquet" and not target:
            jobs.append((row, raw(row), None))
    return jobs


def collect(action, mode, workers, scan=None, plan_only=False):
    catalog()
    jobs = acquisition_plan(action, mode, scan)
    print(
        action, mode, len(jobs), "objects", sum(n or r["Size"] for r, p, n in jobs), "bytes", flush=True
    )
    if plan_only:
        return
    jobs.sort(key=lambda q: (PILOT not in q[0]["path"], scan_of(q[0]) is None, q[0]["Size"]))

    def download(job):
        r, p, n = job
        return get(fileurl(r), p, r["Size"], end=n)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(download, jobs))


class AtlasStream(io.RawIOBase):
    """Read-only block cache. Only observation metadata and coordinate blocks are requested."""

    def __init__(self):
        self.pos = 0
        self.chunk = 4 << 20

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = int([0, self.pos, ATLAS_SIZE][whence] + offset)
        return self.pos

    @lru_cache(24)
    def block(self, i):
        lo = i * self.chunk
        p = RAW / "ranges" / "atlas" / f"{lo:011d}.bin"
        return get(
            ATLAS, p, ATLAS_SIZE, start=lo, end=min(lo + self.chunk, ATLAS_SIZE), etag=ATLAS_ETAG
        ).read_bytes()

    def readinto(self, buf):
        out = memoryview(buf).cast("B")
        n = 0
        while n < len(out) and self.pos < ATLAS_SIZE:
            i, j = divmod(self.pos, self.chunk)
            block = self.block(i)
            m = min(len(block) - j, len(out) - n)
            out[n : n + m] = block[j : j + m]
            n += m
            self.pos += m
        return n


def atlas(inspect=False):
    import h5py

    catalog()
    with h5py.File(AtlasStream(), "r") as h:
        obs = h["obs"]
        if inspect:
            print("obs index", obs.attrs["_index"], list(obs), "\nobsm", list(h["obsm"]))
            for k in obs:
                if re.search(
                    "sample|annotation|batch|condition|donor|cell_id|tissue|level|time|validation|slide",
                    k,
                    re.I,
                ):
                    c = obs[k]
                    if isinstance(c, h5py.Group):
                        print(k, len(c["categories"]), c["categories"][:5])
                    else:
                        print(k, c.shape, c.dtype, c[:2])
            return
        from .crosswalk import extract_obs

        extract_obs(h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "catalog",
            "metadata",
            "headers",
            "fields",
            "crosswalk",
            "panel-qc",
            "native",
            "atlas-info",
            "atlas",
            "protein",
        ],
    )
    p.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    p.add_argument("--scan", choices=SCANS)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--level", type=int, choices=[0, 1, 2], default=1)
    p.add_argument("--dapi-only", action="store_true")
    args = p.parse_args()
    if args.action == "catalog":
        catalog()
    elif args.action.startswith("atlas"):
        atlas(args.action == "atlas-info")
    elif args.action == "protein":
        from .qptiff import download_ranges

        download_ranges(args)
    elif args.action == "native":
        from .audit import native_material

        native_material(args.mode, args.plan_only)
    else:
        collect(args.action, args.mode, args.workers, args.scan, args.plan_only)


if __name__ == "__main__":
    main()
