"""Optional public bibliography availability check. Do not follow links found inside documents."""

import argparse
import concurrent.futures
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from .freeze import CACHE, read, require, sha

BIB = Path(__file__).with_name("literature.json")
DOMAINS = {
    "www.nature.com",
    "static-content.springer.com",
    "www.ebi.ac.uk",
    "cellatlas.io",
    "zenodo.org",
    "pmc-oa-opendata.s3.amazonaws.com",
    "pmc.ncbi.nlm.nih.gov",
    "academic.oup.com",
    "www.thno.org",
    "doi.org",
    "insight.jci.org",
    "www.ncbi.nlm.nih.gov",
    "hubmapconsortium.github.io",
    "pubmed.ncbi.nlm.nih.gov",
    "link.springer.com",
    "github.com",
}


def response(url, head):
    uri = urlsplit(url)
    require(uri.scheme == "https" and uri.netloc in DOMAINS and not uri.fragment, "Review URL")
    cmd = [
        "curl",
        "--silent",
        "--location",
        "--max-redirs",
        "6",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "20",
        "--max-time",
        "50",
        "--output",
        "/dev/null",
        "--write-out",
        "%{response_code} %{content_type}",
    ]
    if head:
        cmd += ["--head"]
    else:
        cmd += ["--max-filesize", "1500000", "--range", "0-49999"]
    result = subprocess.run(cmd + [url], capture_output=True, text=True, check=False)
    code, _, mime = result.stdout.partition(" ")
    return {"http": code, "type": mime, "exit": result.returncode}


def check_one(item):
    key, (_, url) = item
    record = {"head": response(url, True)}
    if record["head"]["http"] not in {"200", "206"}:
        record["range"] = response(url, False)
    print(key, record, flush=True)
    return key, record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-public", required=True, action="store_true")
    cli.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        data = dict(pool.map(check_one, read(BIB)["sources"].items()))
    stamp = {
        "utc": datetime.now(UTC).isoformat(),
        "sha256": sha(BIB),
        "links": data,
        "limits": "Response codes and content types only. Publisher access may vary. No study data sent.",
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "references.json").write_text(json.dumps(stamp, sort_keys=True, indent=2) + "\n")
