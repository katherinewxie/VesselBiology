"""Paths, hashing and deterministic file conventions. Units are micrometres unless stated."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("ARBORST_PROJECT", "."))
DATA = Path(os.environ.get("ARBORST_DATA", ROOT / "data"))
RAW = DATA / "raw"
CAT = RAW / "catalog"
DER = DATA / "derived"
MAN = ROOT / "manifests"
CFG = ROOT / "configs"
RES = ROOT / "results"
REP = ROOT / "reports"
RUN = ROOT / "runs"
SEED = 3788


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def readj(p):
    return json.loads(Path(p).read_bytes())


def atomic(p, data):
    """Replace a file only after the new content is durably written."""
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(prefix=".writing-", dir=p.parent, delete=False) as f:
        f.write(data.encode("utf8") if isinstance(data, str) else data)
    os.replace(f.name, p)


def writej(p, obj):
    def default(x):
        if isinstance(x, Path):
            return str(x)
        if hasattr(x, "tolist"):
            return x.tolist()
        raise TypeError(f"Unsupported object {type(x)}")

    atomic(p, json.dumps(obj, sort_keys=True, indent=2, default=default, allow_nan=False) + "\n")


def tsv(df, path):
    atomic(path, df.to_csv(index=False, sep="\t", lineterminator="\n"))


def readtsv(p, required=(), **kwargs):
    import pandas as pd

    df = pd.read_csv(p, sep="\t", **kwargs)
    require(set(required).issubset(df), f"Missing columns in {p}: {set(required) - set(df)}")
    return df


def label(path):
    """Portable path token, including external data roots."""
    path = Path(path).resolve()
    if path.is_relative_to(DATA.resolve()):
        return "data/" + path.relative_to(DATA.resolve()).as_posix()
    return path.relative_to(ROOT.resolve()).as_posix()


def resolve(token):
    return DATA / token[5:] if token.startswith("data/") else ROOT / token


def safe_id(s):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", str(s)), "Unsafe identifier")
    return str(s)


def hash_files(paths):
    return {label(p): sha(p) for p in sorted(set(paths))}


def verify(records):
    for k, v in records.items():
        require(sha(resolve(k)) == v, f"Content changed: {k}. Rebuild downstream artifacts.")


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())


def output_dir(p):
    p.mkdir(parents=True, exist_ok=True)
    return p
