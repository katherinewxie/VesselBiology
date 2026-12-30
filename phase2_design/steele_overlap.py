"""Compare Steele 2025 and 2026 BioImage Archive Xenium metadata, never expression.

Run from the repository root with Python 3.9+. The default reads the archived
Stage I catalog and 2026 experiment records plus cached public 2025 metadata.
With --fetch, acquire any missing public metadata into --cache. Existing Stage I
files are never written. Output excludes specimen names, identifiers and paths.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import quote

OLD, NEW = "S-BIAD2214", "S-BIAD3788"
EBI = "https://www.ebi.ac.uk/biostudies"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def download(cache_file, url, fetch, max_bytes):
    if not cache_file.is_file() and fetch:
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--retry-connrefused",
                "--connect-timeout",
                "25",
                "--max-time",
                "60",
                "--max-filesize",
                str(max_bytes),
                url,
            ]
        )
        json.loads(data)
        cache_file.write_bytes(data)
    return cache_file.read_bytes()


def audit(cache, fetch=False):
    sources = []

    def catalog(accession):
        rows = {}
        for page in range(12):
            name = f"files{page:02d}.json"
            archived = Path("data/raw/catalog") / name
            url = f"{EBI}/api/v1/studies/{accession}/files?limit=500&offset={page * 500}"
            data = (
                archived.read_bytes()
                if accession == NEW and archived.is_file()
                else download(cache / f"{accession}_{name}", url, fetch, 1048576)
            )
            batch = json.loads(data)
            require(batch["pagination"]["offset"] == len(rows), "Unexpected offset")
            for row in batch["items"]:
                require(row["file_owner"] == accession, "Unexpected accession")
                raw = row["path"]
                require(not Path(raw).is_absolute() and ".." not in Path(raw).parts, "Unexpected path")
                if accession == OLD:
                    require(raw.startswith("xenium/output-"), "Review 2025 file layout")
                    raw = raw.removeprefix("xenium/")
                require(raw not in rows, "Duplicated path")
                rows[raw] = int(row["Size"])
            if len(rows) == batch["pagination"]["total"]:
                sources.append(digest(json.dumps(rows, sort_keys=True).encode()))
                return rows
        raise ValueError("Incomplete catalog")

    first, second = catalog(OLD), catalog(NEW)
    missing = [p for p in first if p not in second]
    changed = [p for p in first if p in second and first[p] != second[p]]
    expts = [p for p in first if p.endswith("/experiment.xenium")]
    require(len(expts) == len({p.split("/")[0] for p in first}) and expts, "Check 2025 experiment count")
    equal = 0
    unique = set()
    for i, name in enumerate(expts):
        require(name in second, "A new acquisition may be present")
        path = quote(name)
        a = download(
            cache / f"{OLD}_experiment{i}.xenium",
            f"{EBI}/files/{OLD}/xenium/{path}?download=true",
            fetch,
            4096,
        )
        archived = Path("data/raw") / NEW / name
        b = (
            archived.read_bytes()
            if archived.is_file()
            else download(
                cache / f"{NEW}_experiment{i}.xenium",
                f"{EBI}/files/{NEW}/{path}?download=true",
                fetch,
                4096,
            )
        )
        require(len(a) == first[name] and len(b) == second[name], "Metadata file size changed")
        x, y = json.loads(a), json.loads(b)
        require(x["region_name"] in name and y["region_name"] in name, "Check record order")
        require(x["roi_uuid"] and y["roi_uuid"], "Missing region identifier")
        unique.add(x["roi_uuid"])
        equal += int(a == b and x["roi_uuid"] == y["roi_uuid"])
        sources.extend((digest(a), digest(b)))
    return {
        "accessions": [OLD, NEW],
        "method": "Compare relative paths after removing the initial xenium/ from S-BIAD2214. Compare byte counts for listing entries and actual bytes plus ROI identifiers for experiment.xenium only.",
        "limits": "No expression data or images compared. Matching acquisition records establish overlap, not identity of every file or later segmentation.",
        "catalog_entries": {OLD: len(first), NEW: len(second)},
        "matched_path_size": len(first) - len(changed) - len(missing),
        "changed_size_by_file_type": dict(Counter(Path(p).name for p in changed)),
        "unmatched_by_file_type": dict(Counter(Path(p).name for p in missing)),
        "earlier_unique_regions": len(unique),
        "earlier_experiments": len(expts),
        "identical_experiment_records": equal,
        "inputs_sha256": digest(json.dumps(sources).encode()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("runs/cache/phase2_lit/skin"))
    cli.add_argument("--fetch", action="store_true", help="Fetch missing public metadata only")
    args = cli.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    print(json.dumps(audit(args.cache, args.fetch), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
