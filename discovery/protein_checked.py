"""Read only fully decoded immune-protein strips, retaining raw transport evidence."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from arborst import acquire, qptiff
from arborst.common import hash_files, readj, require, resolve, sha
from refinement import records

from . import protein_ranges as ranges
from . import protein_tiles as tiles


def sources():
    return hash_files([Path(__file__), Path(tiles.__file__)])


def check_payload(buf):
    for signature in (b"<Error>", b"ConnectionClosedException", b"<html", b"<?xml", b"<!DOCTYPE"):
        require(signature not in buf, "Embedded service response inside an image strip")


def replacement(item, src):
    """Two matching ETag-bound, independently decoded requests or no replacement."""
    run = item["row"]
    with ranges.private_ranges():
        original = qptiff.partpath(run)
    require(item["errors"] and sha(original) == item["original"], "No verified failure")
    copies = []
    for n in (1, 2):
        check = item[f"repeat{n}"]
        path = resolve(check["path"])
        expected = tiles.ROOT / "repeat" / run["scan"] / str(n) / original.name
        require(path == expected and not check["errors"], "Wrong replacement or undecodable strip")
        rec = readj(acquire.receipt(path))
        require(
            rec["sha256"] == sha(path) == check["sha256"]
            and all(rec[key] == src[key] for key in ("etag", "url", "remote_size"))
            and rec["start"] == run["start"]
            and rec["end"] == run["end"]
            and path.stat().st_size == rec["bytes"] == run["end"] - run["start"],
            "Changed repeat range",
        )
        copies.append(path)
    require(
        copies[0].read_bytes() == copies[1].read_bytes() != original.read_bytes(),
        "No consensus on replacement bytes",
    )
    return original, copies[0]


def validate(scan, marker, box=None):
    subset, pin = ranges.checked(scan, marker, box)
    src_path = ranges.location(scan, marker)
    src = readj(src_path)
    path = tiles.ROOT / src_path.name
    rec = records.receipt(path)
    require(
        rec["digest_input"] == pin
        and ranges.TASKS[rec["index"]] == (scan, marker)
        and rec["sources"] == hash_files([Path(tiles.__file__)])
        and rec["checked"] == sum(r["last"] - r["first"] + 1 for r in src["plan"]),
        "Invalid tile audit",
    )
    replace = {}
    archive_errors = 0
    for failure in rec["failures"]:
        require(failure["row"] in src["plan"], "Unrecognized source strip")
        initial, new = replacement(failure, src["source"])
        require(initial not in replace, "Repeated substitution")
        replace[initial] = new
        archive_errors += int(b"<Error>" in initial.read_bytes())
    with ranges.private_ranges():
        for run in subset:
            initial = qptiff.partpath(run)
            check_payload(replace.get(initial, initial).read_bytes())
    qc = {
        "tiles": rec["checked"],
        "initial_decode_failures": sum(len(x["errors"]) for x in rec["failures"]),
        "embedded_error_strips": archive_errors,
        "recovered_strips": len(replace),
        "repeat_bytes": 2 * sum(p.stat().st_size for p in replace.values()),
    }
    return subset, {str(src_path): pin, str(path): sha(path)}, replace, qc


@contextmanager
def use_checked(substitutions):
    """Route only validated replacement reads in this isolated worker."""
    with ranges.private_ranges():
        original = qptiff.partpath

        def checked(run):
            path = original(run)
            return substitutions.get(path, path)

        try:
            qptiff.partpath = checked
            yield
        finally:
            qptiff.partpath = original
