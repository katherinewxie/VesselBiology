"""Isolate the effect of tie ordering on identical counts on two HPC3 CPU families.

Use the archived contrast() function against the current, audited counts. Repeat with
only its single argsort call made stable. Test the corrected function independently.
No cell identifiers, gene lists or coordinates leave the private analysis cache.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from arborst.common import require, sha
from gtpase_skin_tumor import stats
from gtpase_skin_tumor.history import OUTPUT, ROOT, TUMOR, git, old

DEST = ROOT / OUTPUT / "portability.json"
FOLDER = stats.CACHE / "portability"
ARCHIVE = "gtpase_skin_tumor/"
INDEX = ["contrast", "type", "gene"]
CPUS = ("avx512", "epyc")


class RecordSort:
    """Keep a fingerprint of the 300 matched genes. Only vary tie ordering."""

    def __init__(self, stable):
        self.stable = stable
        self.matches = []

    def __getattr__(self, name):
        return getattr(np, name)

    def argsort(self, distance):
        require(distance.shape == (5006,) and distance.min() == 0, "Archived selector changed")
        order = np.argsort(distance, kind="stable" if self.stable else None)
        genes = np.sort(order[1:301]).astype("<i8")
        self.matches.append(
            {
                "set": hashlib.sha256(genes.tobytes()).hexdigest(),
                "tied": bool(distance[order[300]] == distance[order[301]] or distance[order[1]] == 0),
                "distances": hashlib.sha256(distance.tobytes()).hexdigest(),
            }
        )
        return order


def historical(tmp):
    # The imported files come only from the pinned worktree commit.
    def load(name):
        p = Path(tmp) / (name + ".py")
        p.write_bytes(git("show", f"{TUMOR}:{ARCHIVE}{p.name}"))
        spec = importlib.util.spec_from_file_location(name, p)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    common = load("common")
    common.CACHE = stats.CACHE
    previous = sys.modules.get("common")
    sys.modules["common"] = common
    try:
        return load("stats")
    finally:
        if previous is None:
            del sys.modules["common"]
        else:
            sys.modules["common"] = previous


def compute(cpu):
    os.umask(0o077)
    FOLDER.mkdir(exist_ok=True, parents=True)
    desc = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    require(
        ("avx512f" in desc) == (cpu == "avx512") and ("EPYC" in desc) == (cpu == "epyc"),
        "Wrong CPU family",
    )
    with tempfile.TemporaryDirectory(dir=FOLDER) as folder:
        original = historical(folder)
    require(original.PAIRS == stats.PAIRS, "Unexpected changed contrasts")
    receipt = {
        "processor": next(
            r.split(":", 1)[1].strip() for r in desc.splitlines() if r.startswith("model name")
        ),
        "script": sha(Path(__file__)),
        "source": sha(Path(stats.__file__)),
        "numpy": np.__version__,
    }
    for label, version in (("original", original), ("stable", original), ("current", stats)):
        record = RecordSort(label == "stable")
        with patch.object(version, "np", np if version is stats else record):
            rows = [row for pair in version.PAIRS for row in version.contrast(pair)[0]]
        file = FOLDER / f"{cpu}-{label}.tsv"
        pd.DataFrame(rows).to_csv(file, sep="\t", index=False, float_format="%.6g")
        require(version is stats or len(record.matches) == len(rows), "Missing panel ranks")
        receipt[label] = {"sha256": sha(file), "ranks": record.matches}
        print(cpu, label, len(rows), sha(file), flush=True)
    (FOLDER / f"{cpu}.json").write_text(json.dumps(receipt, sort_keys=True))


def compare():
    data = [json.loads((FOLDER / f"{cpu}.json").read_text()) for cpu in CPUS]
    snapshot = sha(ROOT / OUTPUT / "contrasts.tsv")
    archive = old(TUMOR, OUTPUT / "contrasts.tsv")
    frames = {}
    for cpu, run in zip(CPUS, data, strict=True):
        require(
            run["script"] == sha(Path(__file__)) and run["source"] == sha(Path(stats.__file__)),
            "Run both CPU jobs with current sources",
        )
        for label in ("original", "stable", "current"):
            p = FOLDER / f"{cpu}-{label}.tsv"
            require(run[label]["sha256"] == sha(p), "Changed CPU results")
            frames[cpu, label] = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False).set_index(
                INDEX, verify_integrity=True
            )
    x, y = data
    a, b = [frames[cpu, "original"] for cpu in CPUS]
    altered = a.ne(b)
    affected = altered.any(axis=1)
    rows = [dict(zip(INDEX, r, strict=True)) for r in a.index[affected]]
    fields = altered.columns[altered.any()].tolist()
    require(x["original"]["sha256"] == archive and x["numpy"] == y["numpy"], "Historical anchor")
    require(x["current"]["sha256"] == y["current"]["sha256"] == snapshot, "Current CPU difference")
    stable_a, stable_b = [frames[cpu, "stable"] for cpu in CPUS]
    residual = stable_a.ne(stable_b)
    require(
        list(residual.columns[residual.any()]) == ["null_mad"] and residual.sum().sum() == 1,
        "Unexpected residual CPU difference",
    )
    gap = float((stable_a.null_mad.astype(float) - stable_b.null_mad.astype(float)).abs().max())
    require(gap <= 1.001e-6, "Unexpected scale difference")
    require(
        all(
            p["set"] == q["set"] for p, q in zip(x["stable"]["ranks"], y["stable"]["ranks"], strict=True)
        ),
        "Stable selection differs",
    )
    require(
        set(fields)
        <= {
            "null_median",
            "null_mad",
            "calibrated",
            "calibrated_depth",
            "null_lo",
            "null_hi",
            "more_extreme",
        },
        "Changed raw contrast",
    )
    changed = 0
    for r, s, observed in zip(
        x["original"]["ranks"], y["original"]["ranks"], affected & ~residual.any(axis=1), strict=True
    ):
        if r["set"] != s["set"]:
            require(r["tied"] and s["tied"], "Non-tie set change")
            changed += 1
        if observed:
            require(r["set"] != s["set"], "Difference not explained by matching")
    result = {
        "status": "verified",
        "worktree": TUMOR,
        "generator_sha256": sha(Path(__file__)),
        "implementation_sha256": sha(Path(stats.__file__)),
        "cpus": {k: v["processor"] for k, v in zip(CPUS, data, strict=True)},
        "numpy": x["numpy"],
        "original": {k: v["original"]["sha256"] for k, v in zip(CPUS, data, strict=True)},
        "stable_only": {k: v["stable"]["sha256"] for k, v in zip(CPUS, data, strict=True)},
        "stable_only_mad_gap": round(gap, 8),
        "stable_only_row": dict(zip(INDEX, a.index[residual.any(axis=1)][0], strict=True)),
        "current": snapshot,
        "contrasts": len(a),
        "tied_sets_changed": changed,
        "changed_fields": fields,
        "changed_rows": rows,
        "identical_distance_arrays": sum(
            r["distances"] == s["distances"]
            for r, s in zip(x["original"]["ranks"], y["original"]["ranks"], strict=True)
        ),
    }
    record = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(record)
    DEST.write_text(record + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*CPUS, "compare"])
    cmd = parser.parse_args().mode
    os.umask(0o077)
    compare() if cmd == "compare" else compute(cmd)
