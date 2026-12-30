"""Read original Akoya BigTIFF tiles over checked HTTP ranges.

The 61-channel TIFFs have interleaved rows. Download only requested biomarkers,
coalescing contiguous bytes for each IFD and batching noncontiguous ranges.
Coordinates in the GeoJSON files refer to the full-resolution upper left corner.
"""

from __future__ import annotations

import concurrent.futures
import math
import re
import time
from functools import lru_cache

import numpy as np
import requests
import tifffile

from .acquire import (
    PILOT,
    SCANS,
    fileurl,
    get,
    header,
    raw,
    receipt,
    rows,
    scan_file,
    session,
    verify_file,
)
from .common import RAW, atomic, now, readj, require, sha, writej

MARKERS = ("DAPI", "CD31", "CD34", "Collagen IV", "SMA", "Podoplanin")


def roi_features(scan):
    r = next(r for r in rows() if scan in r["path"] and r["Name"].endswith(".geojson"))
    d = readj(raw(r))
    require(d["type"] == "FeatureCollection", "No ROI collection")
    return d["features"]


def bounds(feature):
    xy = np.array(feature["geometry"]["coordinates"][0])
    return np.r_[xy.min(axis=0), xy.max(axis=0)]


def tag(page, key):
    m = re.search(f"<{key}>([^<]*)</{key}>", page.description)
    return m[1].strip() if m else ""


def pitch(page):
    require(page.tags["ResolutionUnit"].value == 3, "Expected pixels/cm")

    def scale(which):
        a, b = page.tags[which + "Resolution"].value
        return 10_000 * b / a

    require(abs(scale("X") - scale("Y")) < 1e-6, "Non-square pixel")
    return scale("X")


def page_info(scan):
    with tifffile.TiffFile(header(scan)) as t:
        require(t.is_bigtiff, "Expected original BigTIFF")
        for p in t.pages:
            name = tag(p, "Biomarker")
            if not name:
                continue
            yield dict(
                scan=scan,
                ifd=p.index,
                marker=name,
                filter=tag(p, "Name"),
                height_px=p.imagelength,
                width_px=p.imagewidth,
                acquisition=tag(p, "AcquisitionSoftware"),
                slide=tag(p, "SlideID"),
                level=round(math.log2(t.pages[0].imagewidth / p.imagewidth)),
                pixel_um=pitch(p),
                orientation=p.tags.valueof(274, 1),
                tile_height_px=p.tilelength,
                tile_width_px=p.tilewidth,
                compressed_bytes=sum(p.databytecounts),
            )


@lru_cache(4)
def channels(scan):
    pages = list(page_info(scan))
    by_key = {(p["level"], p["marker"]): p for p in pages}
    for l in (0, 1):
        for name in MARKERS:
            matches = [p for p in pages if (p["level"], p["marker"]) == (l, name)]
            require(
                len(matches) == 1 and matches[0]["orientation"] == 1,
                "Missing or ambiguous marker " + name,
            )
    return by_key


def pieces(scan, level, name):
    """Each entry covers a run of whole contiguous tiles."""
    meta = channels(scan)[level, name]
    ifd = meta["ifd"]
    runs = []
    with tifffile.TiffFile(header(scan)) as f:
        p = f.pages[ifd]
        require(p.is_tiled and p.dtype == "uint16", "Need tiled 16-bit scan")
        for i, (o, n) in enumerate(zip(p.dataoffsets, p.databytecounts, strict=True)):
            if not runs or runs[-1]["end"] != o or runs[-1]["end"] - runs[-1]["start"] + n > 40 << 20:
                runs.append(
                    dict(
                        scan=scan, ifd=ifd, start=o, end=o + n, first=i, last=i, marker=name, level=level
                    )
                )
            else:
                runs[-1].update(end=o + n, last=i)
    return runs


def partpath(r):
    if r.get("snippet"):
        return (
            RAW
            / "ranges"
            / r["scan"]
            / "native"
            / f"ifd{r['ifd']:03d}_{r['start']:012d}_{r['end']:012d}.bin"
        )
    return RAW / "ranges" / r["scan"] / f"level{r['level']}" / f"ifd{r['ifd']:03d}_{r['start']:012d}.bin"


def snippet_plan(scan, name, boxes):
    """Only original full-resolution tiles touched by the diagnostic windows."""
    m = channels(scan)[0, name]
    with tifffile.TiffFile(header(scan)) as f:
        page = f.pages[m["ifd"]]
        nx = math.ceil(page.imagewidth / page.tilewidth)
        selected = set()
        for box in boxes:
            x0, y0, x1, y1 = box
            require(
                0 <= x0 < x1 <= page.imagewidth and 0 <= y0 < y1 <= page.imagelength,
                "Snippet out of bounds",
            )
            for y in range(math.floor(y0 / page.tilelength), math.ceil(y1 / page.tilelength)):
                for x in range(math.floor(x0 / page.tilewidth), math.ceil(x1 / page.tilewidth)):
                    selected.add(y * nx + x)
        runs = []
        for i in sorted(selected):
            o = page.dataoffsets[i]
            n = page.databytecounts[i]
            if not runs or runs[-1]["end"] != o or runs[-1]["last"] != i - 1:
                runs.append(
                    dict(
                        scan=scan,
                        ifd=m["ifd"],
                        start=o,
                        end=o + n,
                        first=i,
                        last=i,
                        marker=name,
                        level=0,
                        snippet=True,
                    )
                )
            else:
                runs[-1].update(end=o + n, last=i)
    return runs


def range_rows(r):
    m = channels(r["scan"])[r["level"], r["marker"]]
    nx = math.ceil(m["width_px"] / m["tile_width_px"])
    return (r["first"] // nx * m["tile_height_px"], (r["last"] // nx + 1) * m["tile_height_px"])


def plan(scan, level, mode, only_dapi=False):
    selected = roi_features(scan)
    if mode == "pilot":
        selected = [f for f in selected if f["properties"]["name"] == PILOT]
    ys = [bounds(f)[1::2] / (2**level) for f in selected]
    jobs = []
    for m in ("DAPI",) if only_dapi else MARKERS:
        for r in pieces(scan, level, m):
            y0, y1 = range_rows(r)
            if any(y0 < b + 64 and y1 > a - 64 for a, b in ys):
                jobs.append(r)
    return jobs


def parse_parts(content_type, body, size):
    boundary = content_type.split("boundary=")[-1].strip('"').encode()
    require(
        content_type.startswith("multipart/byteranges") and len(boundary) > 4,
        "Invalid multipart response",
    )
    out = {}
    for chunk in body.split(b"\r\n--" + boundary):
        if not chunk.strip() or chunk.startswith(b"--"):
            continue
        hdr, buf = chunk.split(b"\r\n\r\n", 1)
        match = re.search(rb"Content-range: bytes (\d+)-(\d+)/(\d+)", hdr, re.I)
        require(match, "Invalid multipart headers")
        lo, last, total = map(int, match.groups())
        require(total == size and len(buf) == last + 1 - lo, "Incomplete byte range")
        out[lo, last + 1] = buf
    return out


def fetch_group(g):
    row = scan_file(g[0]["scan"])
    tag_id = readj(receipt(header(g[0]["scan"])))["etag"]
    url = fileurl(row)
    size = row["Size"]
    todo = []
    for r in g:
        p = partpath(r)
        if p.exists():
            record = readj(receipt(p))
            require(
                record["etag"] == tag_id and record["start"] == r["start"] and record["end"] == r["end"],
                "Changed Akoya file",
            )
            verify_file(p, r["end"] - r["start"], record["sha256"])
        else:
            todo.append(r)
    if not todo:
        return
    if len(todo) == 1:
        r = todo[0]
        get(url, partpath(r), size, start=r["start"], end=r["end"], etag=tag_id)
        return
    batches = sorted((r["start"], r["end"]) for r in todo)
    req = "bytes=" + ",".join(f"{lo}-{hi - 1}" for lo, hi in batches)
    for i in range(32):
        try:
            with session().get(
                url, headers={"Range": req, "If-Match": tag_id}, stream=True, timeout=(20, 100)
            ) as resp:
                resp.raise_for_status()
                require(
                    resp.status_code == 206 and resp.headers["ETag"] == tag_id, "Unexpected file/range"
                )
                data = parse_parts(resp.headers["Content-Type"], resp.content, size)
                require(set(data) == set(batches), "Unexpected multipart content")
            break
        except (requests.RequestException, ValueError) as e:
            print("retry", i + 1, str(e)[-100:], flush=True)
            if (
                i >= 4 and isinstance(e, (ValueError, requests.exceptions.ChunkedEncodingError))
            ) or i == 31:
                fetch_group(todo[: len(todo) // 2])
                fetch_group(todo[len(todo) // 2 :])
                return
            time.sleep(min(1.7**i, 20))
    for r in todo:
        p = partpath(r)
        buf = data[r["start"], r["end"]]
        atomic(p, buf)
        writej(
            receipt(p),
            dict(
                url=url,
                start=r["start"],
                end=r["end"],
                remote_size=size,
                etag=tag_id,
                downloaded_at=now(),
                sha256=sha(p),
                bytes=len(buf),
            ),
        )
    print("verified", row["Name"], len(todo), "strips", sum(map(len, data.values())), flush=True)


def groups(jobs):
    group = []
    for r in jobs:
        if group and (len(group) >= 6 or sum(s["end"] - s["start"] for s in group + [r]) > 26 << 20):
            yield group
            group = []
        group.append(r)
    if group:
        yield group


def download_ranges(args):
    for scan in [args.scan] if args.scan else SCANS:
        pieces_ = plan(scan, args.level, args.mode, args.dapi_only)
        print(
            scan,
            "level",
            args.level,
            len(pieces_),
            "strips",
            sum(r["end"] - r["start"] for r in pieces_),
            "bytes",
            flush=True,
        )
        if args.plan_only:
            continue
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fetch_group, groups(pieces_)))


def crop(scan, name, box0, level=1, runs=None):
    """Read a YX window without resampling. Return image, origin in µm, pitch."""
    m = channels(scan)[level, name]
    xy = np.asarray(box0) / 2**level
    x0, y0 = np.maximum(0, np.floor(xy[:2]).astype(int))
    x1, y1 = np.minimum([m["width_px"], m["height_px"]], np.ceil(xy[2:]).astype(int))
    require(x0 < x1 and y0 < y1, "Empty crop")
    result = np.zeros((y1 - y0, x1 - x0), np.uint16)
    n = 0
    with tifffile.TiffFile(header(scan)) as f:
        p = f.pages[m["ifd"]]
        nx = math.ceil(p.imagewidth / p.tilewidth)
        for run in pieces(scan, level, name) if runs is None else runs:
            if run["ifd"] != m["ifd"] or run["scan"] != scan:
                continue
            r0, r1 = range_rows(run)
            if r0 >= y1 or r1 <= y0:
                continue
            with partpath(run).open("rb") as reader:
                for i in range(run["first"], run["last"] + 1):
                    x = i % nx * p.tilewidth
                    y = i // nx * p.tilelength
                    a, b = max(x, x0), max(y, y0)
                    c, d = min(x1, x + p.tilewidth), min(y1, y + p.tilelength)
                    if c <= a or d <= b:
                        continue
                    reader.seek(p.dataoffsets[i] - run["start"])
                    tile = p.decode(reader.read(p.databytecounts[i]), i)[0]
                    result[b - y0 : d - y0, a - x0 : c - x0] = tile[0, b - y : d - y, a - x : c - x, 0]
                    n += (d - b) * (c - a)
    require(n == result.size, "Missing tile")
    return result, np.array([x0, y0]) * m["pixel_um"], m["pixel_um"]
