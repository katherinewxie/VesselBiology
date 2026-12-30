"""Post-selection check of ADRA2B co-detection without any cell classifier.

Keep the original sample eligibility. Within each sample, compare cells
at identical total RNA yield. No annotations enter the marker rule or
the denominator. The comparison includes epithelial and unassigned cells.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import digest, now, readj, require, sha, writej

from . import atlas, external, lock, regions, statistics
from .sources import CACHE, LOG, OUT

PLAN = Path("stage2_review/marker_plan.json")
PLAN_HASH = "556b11947d9fc3c28267304f65a397dffdfa18cde639453f66e15bb15ff1ecb1"
RECORD = LOG / PLAN.name
MARKERS = regions.P["mural_gate"]
GENE = "ADRA2B"
DIR = CACHE / "markers"
STUDIES = ("atlas", external.GEO)
COLUMNS = ("cells", "total_events", "shared_cells", "positive_cells", "events", "observed", "expected")


def verify(record=False):
    lock.verify()
    plan = readj(PLAN)
    require(
        sha(PLAN) == PLAN_HASH
        and plan["markers"] == MARKERS
        and plan["endpoint"] == GENE
        and GENE not in MARKERS,
        "Changed marker plan",
    )
    spec = {
        "plan": PLAN_HASH,
        "primary": sha(OUT / "evidence.json"),
        "external": sha(OUT / "transfer.json"),
        "selection": readj(lock.RECORD)["selection"],
    }
    if record and not RECORD.exists():
        writej(RECORD, spec | {"date": now(), "job": os.getenv("SLURM_JOB_ID")})
    require(readj(RECORD).items() >= spec.items(), "Changed marker inputs")
    a = readj(atlas.SUMMARY)
    require(
        sha(atlas.DATA / "genes.json") == a["genes"] and sha(atlas.DATA / "files.json") == a["files"],
        "Changed atlas",
    )
    return {"plan": sha(RECORD), "script": sha(__file__)}


def samples():
    for r in atlas.rows():
        if r["reason"] == "eligible":
            yield STUDIES[0], str(r["sid"]), r["donor"]
    for i in range(1, 11):
        yield STUDIES[1], f"SSc{i}", f"SSc{i}"


def counts(study, name, genes):
    if study == STUDIES[0]:
        path = atlas.folder(name) / "counts.npz"
        require(sha(path) == readj(atlas.DATA / "files.json")[name][1], "Changed counts")
        return sparse.load_npz(path)
    x, panel, *_ = external.load(name)
    j = panel.get_indexer(genes)
    require((j >= 0).all(), "Incomplete gene set")
    return x[:, j]


def exact(total, gene, positive):
    """Only totals with marker-positive and marker-negative cells are informative."""
    require(
        total.shape == gene.shape == positive.shape
        and total.ndim == 1
        and total.dtype.kind in "iu"
        and positive.dtype.kind == "b"
        and ((gene >= 0) & (gene <= total)).all(),
        "Invalid counts",
    )
    _, index = np.unique(total, return_inverse=True)
    n = np.bincount(index)
    pos = np.bincount(index[positive], minlength=len(n))
    supported = (pos > 0) & (pos < n)
    cells = supported[index]
    w = np.bincount(index, weights=gene)
    expect = float((w[supported] * pos[supported] / n[supported]).sum())
    observed = int(gene[cells & positive].sum())
    # Recompute with grouped exposure sums. In equal-size libraries the RNA share
    # and cell share must be identical, even when marker counts vary.
    ref = pd.DataFrame(
        {
            "total": total,
            "gene": gene,
            "hit": positive,
            "assigned": gene * positive,
            "mass": total * positive,
        }
    )
    table = ref.groupby("total", as_index=False).agg(
        library=("total", "sum"),
        mural=("mass", "sum"),
        groups=("hit", "nunique"),
        copies=("gene", "sum"),
        observed=("assigned", "sum"),
    )
    table = table[table.groups == 2]
    require(
        observed == table.observed.sum()
        and abs(expect - (table.copies * (table.mural / table.library)).sum()) < 1e-9,
        "Inconsistent marker estimate",
    )
    return {
        "cells": len(gene),
        "total_events": int(gene.sum()),
        "shared_cells": int(cells.sum()),
        "positive_cells": int((positive & cells).sum()),
        "events": int(gene[cells].sum()),
        "observed": observed,
        "expected": expect,
    }


def measure(x, genes):
    require(
        x.shape[1] == len(genes) and genes.is_unique and x.dtype.kind in "iu" and (x.data >= 0).all(),
        "Invalid panel",
    )
    j = genes.get_indexer([GENE, *MARKERS])
    require((j >= 0).all(), "Missing measured outcome or marker")
    y = x[:, j].toarray().astype(np.int64)
    total = x.sum(1, dtype=np.int64).A1
    detected = y[:, 1:] > 0
    n = detected.sum(1)
    return {
        key: exact(total, y[:, 0], gate >= 2)
        for key, gate in [("all", n), *((m, n - detected[:, i]) for i, m in enumerate(MARKERS))]
    }


def run(index):
    stamp = verify()
    genes = atlas.genes()
    require(len(genes) == 4993, "Unrecognized gene set")
    for study, sid, _ in list(samples())[index::10]:
        data = measure(counts(study, sid, genes), genes)
        writej(DIR / f"{sid}.json", stamp | {"job": os.getenv("SLURM_ARRAY_JOB_ID"), "results": data})


def combine(data):
    rows = pd.DataFrame(data)
    require(len(rows) and set(rows) == set(COLUMNS) | {"donor"}, "Invalid marker records")
    u = rows.groupby("donor")[list(COLUMNS)].sum()
    require((u.expected > 0).all(), "No supported signal")
    v = np.log2((u.observed + 0.5) / (u.expected + 0.5))
    result = statistics.summarize(v.to_numpy())
    result.pop("p_sign")  # Descriptive only. The outcome was selected on these data.
    return result | {
        "values": v.tolist(),
        "samples": len(rows),
        "totals": {k: (float if k == "expected" else int)(u[k].sum()) for k in COLUMNS},
    }


def collect():
    stamp = verify()
    qc = readj(OUT / "quality.json")
    refs = {
        STUDIES[0]: (47, 15, qc["cohorts"]["eligible"]["cells"]),
        STUDIES[1]: (10, 10, qc["GEO"]["cells"]),
    }
    output = {}
    jobs = set()
    inputs = {}
    for study in STUDIES:
        blocks = {k: [] for k in ["all", *MARKERS]}
        for s, sid, donor in samples():
            if s != study:
                continue
            path = DIR / f"{sid}.json"
            info = readj(path)
            require(
                stamp.items() <= info.items() and info["results"].keys() == blocks.keys(), "Stale check"
            )
            inputs[sid] = sha(path)
            jobs.add(info["job"])
            for tag, row in info["results"].items():
                blocks[tag].append(row | {"donor": donor})
        output[study] = {k: combine(rows) for k, rows in blocks.items()}
        for key, row in output[study].items():
            totals = row["totals"]
            require((row["samples"], row["n"], totals["cells"]) == refs[study], "Changed samples")
            if study == external.GEO:
                require(totals["total_events"] == qc["GEO"]["events"][GENE], "Wrong external count")
            print(
                study, key, row["n"], row["positive"], *[round(row[k], 4) for k in ("mean", "lo", "hi")]
            )
        print(output[study]["all"]["totals"])
    require(len(inputs) == 57, "Missing source")
    p = OUT / "markers.json"
    writej(
        p,
        {"clinical_estimate": False, "gene": GENE, "scope": "secondary sensitivity", "studies": output},
    )
    writej(
        LOG / p.name,
        stamp
        | {
            "date": now(),
            "jobs": sorted(jobs),
            "records": digest(inputs),
            "collection": os.getenv("SLURM_JOB_ID"),
            "data": sha(p),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    controls = p.add_mutually_exclusive_group()
    controls.add_argument("--lock", action="store_true")
    controls.add_argument("--collect", action="store_true")
    args = p.parse_args()
    if args.lock:
        verify(record=True)
    elif args.collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
