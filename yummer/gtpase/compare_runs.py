"""Check the archived result directories of two completed, independent mouse runs."""

import argparse
import hashlib
import json
from pathlib import Path

PREFIX = Path("results/yummer/gtpase")


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_results(directory):
    """Read verified ledgers and recompute every archived table and stage digest."""
    path = directory / "verify.json"
    proof = json.loads(path.read_bytes())
    if (proof["study"], proof["stage"], proof["status"]) != ("mouse-gtpase-1", "verify", "verified"):
        raise ValueError(f"Missing verification in {directory}")
    stages = set(proof["stages"])
    if len(stages) != len(proof["stages"]) or stages != proof["jobs"].keys():
        raise ValueError("Incomplete stage list")
    paths = {
        str(PREFIX / p.name): p
        for p in directory.iterdir()
        if p.suffix in {".tsv", ".json"} and p != path
    }
    if proof["files"].keys() != paths.keys():
        raise ValueError(f"Missing or unregistered results in {directory}")
    records, tables = {}, {}
    for name, p in sorted(paths.items()):
        if p.is_symlink() or fingerprint(p) != proof["files"][name]:
            raise ValueError(f"Changed artifact {p}")
        if p.suffix == ".tsv":
            tables[p.name] = proof["files"][name]
        else:
            rec = json.loads(p.read_bytes())
            if (rec["study"], rec["stage"], rec["status"], rec["job"]) != (
                proof["study"],
                p.stem,
                "verified",
                proof["jobs"].get(p.stem),
            ):
                raise ValueError(f"Stage mismatch {p}")
            records[p.stem] = rec
    if records.keys() != stages or not tables:
        raise ValueError("Incomplete results")
    raw = {
        "atlas": records["skin_intake"]["input_sha256"],
        **{k: records[k]["raw"] for k in ("native_S", "native_R")},
    }
    return {
        "proof": fingerprint(path),
        "jobs": set(proof["jobs"].values()) | {proof["job"]},
        "raw": raw,
        "stages": stages,
        "tables": tables,
        "summary": proof["summary"],
        "display": proof["cache"],
    }


def compare(first, second):
    """A match requires separate jobs. There is no tolerance for numeric drift."""
    a, b = read_results(first), read_results(second)
    if a["jobs"] & b["jobs"]:
        raise ValueError("Shared job IDs between runs")
    for field in ("stages", "raw", "tables", "summary", "display"):
        if a[field] != b[field]:
            if field == "tables":
                names = sorted(
                    k for k in a[field].keys() | b[field].keys() if a[field].get(k) != b[field].get(k)
                )
                raise ValueError(f"Different tables: {names}")
            raise ValueError(f"Different {field}")
    return {
        "first": a["proof"],
        "second": b["proof"],
        "stages_per_run": len(a["stages"]),
        "shared_jobs": 0,
        "raw_input_digests_match": True,
        "summary_matches": True,
        "identical_display_files": len(a["display"]),
        "byte_identical_tables": len(a["tables"]),
        "table_manifest_sha256": hashlib.sha256(
            json.dumps(a["tables"], sort_keys=True).encode()
        ).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="First results/yummer/gtpase directory")
    parser.add_argument("second", type=Path, help="Repeated results/yummer/gtpase directory")
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))
