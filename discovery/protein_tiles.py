"""Decode every acquired tile. Recheck bad strips with independent byte requests."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import tifffile

from arborst import acquire, qptiff
from arborst.common import hash_files, label, readj, require, sha
from refinement import records

from . import protein_ranges as ranges

ROOT = ranges.CACHE / "tile_checks"


def decode(r, page, path):
    bad = []
    with path.open("rb") as fh:
        for i in range(r["first"], r["last"] + 1):
            offset = page.dataoffsets[i]
            count = page.databytecounts[i]
            require(r["start"] <= offset < offset + count <= r["end"], "Tile outside strip")
            fh.seek(offset - r["start"])
            buf = fh.read(count)
            require(len(buf) == count, "Truncated local file")
            try:
                tile = page.decode(buf, i)[0]
            except (ValueError, RuntimeError) as e:
                bad.append(
                    {
                        "tile": i,
                        "error": str(e),
                        "offset": offset,
                        "size": count,
                        "sha256": hashlib.sha256(buf).hexdigest(),
                    }
                )
                print("Failure", r["scan"], r["marker"], i, type(e), str(e), flush=True)
                continue
            require(
                tile.dtype == np.uint16 and tile.size == page.tilewidth * page.tilelength,
                "Wrong decoded tile dimensions or type",
            )
    return bad


def run(i, recheck):
    scan, marker = ranges.TASKS[i]
    rows, pin = ranges.checked(scan, marker)
    source = readj(ranges.location(scan, marker))["source"]
    checked = sum(r["last"] - r["first"] + 1 for r in rows)
    failures = []
    with tifffile.TiffFile(acquire.header(scan)) as image:
        page = image.pages[rows[0]["ifd"]]
        with ranges.private_ranges():
            for r in rows:
                p = qptiff.partpath(r)
                errors = decode(r, page, p)
                if not errors:
                    continue
                item = {"row": r, "errors": errors, "original": sha(p)}
                failures.append(item)
                if recheck:
                    require(len(failures) <= 5, "Unexpected extent of damage")
                    for repeat in (1, 2):
                        alt = ROOT / "repeat" / scan / str(repeat) / p.name
                        acquire.get(
                            source["url"],
                            alt,
                            source["remote_size"],
                            start=r["start"],
                            end=r["end"],
                            etag=source["etag"],
                        )
                        again = decode(r, page, alt)
                        item[f"repeat{repeat}"] = {
                            "path": label(alt),
                            "sha256": sha(alt),
                            "errors": again,
                        }
                        print("Repeat", repeat, "same bytes", sha(alt) == sha(p), "failures", len(again))
    print(scan, marker, "checked", checked, "strips with issues", len(failures))
    records.seal(
        ROOT / f"{scan}_{marker}.json",
        {
            "index": i,
            "digest_input": pin,
            "checked": checked,
            "failures": failures,
            "job": os.getenv("SLURM_JOB_ID"),
            "sources": hash_files([Path(__file__)]),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", action="store_true")
    opts = parser.parse_args()
    run(records.job_index(None, len(ranges.TASKS)), opts.recheck)
