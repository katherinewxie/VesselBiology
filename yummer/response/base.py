"""Inputs, conservative marker evidence and reversible aggregation helpers."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, sha, writej

from ..core import CACHE, OUT, ROOT, SAMPLES
from ..tumor.domains import STEP, read_masks, scores
from ..tumor.matrices import M, O, T, load

HERE = Path(__file__).resolve().parent
PLAN = readj(HERE / "plan.json")
BASE = OUT / "response"
WORK = CACHE / "response"
GATES = PLAN["gates"]
GROUPS = [*GATES, "mixed", "other"]
MODULES = {k: v.split() for k, v in PLAN["modules"].items()}
READOUTS = {**MODULES, **{k: [k] for k in PLAN["individual"].split()}}
SEED = PLAN["seed"]


def sample():
    return SAMPLES[int(os.environ["SLURM_ARRAY_TASK_ID"])]


def sign(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def check(record):
    for path, digest in record.items():
        require(sha(ROOT / path) == digest, f"Changed input {path}")


def finish(p, outputs, sources, **extra):
    writej(
        p,
        dict(
            status="verified",
            inputs=sign(sources),
            files=sign(outputs),
            job=os.getenv("SLURM_JOB_ID", "cpu"),
            **extra,
        ),
    )


def previous(p):
    r = readj(p)
    require(r["status"] == "verified", f"Incomplete step {p}")
    check(r["files"])
    check(r["inputs"])
    return r


def matrix(name):
    r = readj(M / name / "receipt.json")
    intake = readj(CACHE / name / "intake.json")
    evidence = readj(OUT / name / "evidence.json")
    v = readj(O / "verification.json")
    before = readj(OUT / "verification.json")
    require(
        v["status"] == before["status"] == "verified"
        and v["stage"] == sha(OUT / "verification.json")
        and before["files"][name + "/evidence.json"] == sha(OUT / name / "evidence.json")
        and evidence["input_sha256"] == sha(CACHE / name / "intake.json")
        and v["inputs"]["boundary.json"] == sha(O / "boundary.json")
        and v["scripts"]["yummer/tumor/matrices.py"]
        == r["code"]
        == sha(HERE.parent / "tumor/matrices.py")
        and r["source"]["cell_feature_matrix.h5"] == intake["sources"]["cell_feature_matrix.h5"]
        and r["source"]["cells.parquet"] == intake["files"]["cells.parquet"]
        and r["name"] == name,
        "Broken input chain",
    )
    x, obs, genes, covered = load(name)
    require(
        genes.is_unique
        and len(genes) == len(covered) == 5006
        and set(genes) == covered
        and x.shape == (intake["all_cells"], len(genes))
        and obs.cell_id.is_unique
        and np.array_equal(np.asarray(x.sum(1)).ravel(), obs.transcript_counts)
        and x.min() >= 0
        and not (set(genes) & set(PLAN["unmeasured_checks"].split())),
        "Matrix or panel mismatch",
    )
    return x, obs, genes


def boundaries(name):
    d = scores(name)
    masks = read_masks(name)
    p = T / name / "bright.npz"
    pair = O / "pairs.json"
    require(
        sha(pair) == readj(O / "verification.json")["local"]["pairs.json"]
        and sha(p) == readj(pair)["strip"][SAMPLES.index(name)],
        "DAPI mask changed",
    )
    with np.load(p) as f:
        masks["no_strip"] = masks["main"] & ~f["drop"]
    return masks, d


def cell_masks(obs, masks):
    r, c = (np.floor(obs[key].to_numpy(dtype=float) / STEP).astype(int) for key in ("y_um", "x_um"))
    require(
        r.min() >= 0
        and c.min() >= 0
        and r.max() < masks["whole"].shape[0]
        and c.max() < masks["whole"].shape[1],
        "Centroids outside grid",
    )
    return {k: m[r, c] & obs.main.to_numpy() for k, m in masks.items()}


def columns(genes, targets):
    ix = genes.get_indexer(targets)
    require(ix.min() >= 0 and len(np.unique(ix)) == len(targets), f"Review requested genes {targets}")
    return ix


def readouts(x, genes, sets=READOUTS):
    # Each row of X is a cell. The same gene can contribute to different columns.
    weights = np.zeros((len(genes), len(sets)), dtype=np.int32)
    for j, names in enumerate(sets.values()):
        weights[columns(genes, names), j] = 1
    w = sparse.csr_matrix(weights)
    return (x @ w).toarray(), ((x > 0) @ w).toarray()


def annotate(a, genes, lib, rule="base"):
    """Keep unsupported and multi-lineage segments distinct from confident calls."""
    gates = {k: (v["genes"].split(), v["anchor"].split(), v["per10k"]) for k, v in GATES.items()}
    if rule == "panel_b":
        names = readj(O / "boundary.json")["second"]
        gates["tumor"] = (names, names, 150)
    n, count, scale = {
        "base": (2, 3, 1),
        "loose": (2, 2, 0.5),
        "tight": (3, 5, 1.5),
        "panel_b": (2, 3, 1),
        "counts": (2, 3, 0),
    }[rule]
    hits = {}
    for group, (names, anchor, floor) in gates.items():
        local = a[:, columns(genes, names)]
        z = local.sum(1)
        positive = (np.count_nonzero(local, axis=1) >= n) & (z >= count)
        hits[group] = (
            positive & (z * 10000 >= floor * scale * lib) & (a[:, columns(genes, anchor)].sum(1) >= 1)
        )
    hits["NK"] &= ~hits["T"]
    good = np.column_stack(list(hits.values()))
    labels = np.array(list(hits), dtype="U15")[good.argmax(axis=1)]
    labels[good.sum(axis=1) == 0] = "other"
    labels[good.sum(axis=1) > 1] = "mixed"
    return labels, hits


def gate_matrix(x, genes):
    panel = readj(O / "boundary.json")["second"]
    sel = pd.Index(sorted(set(panel).union(*(g["genes"].split() for g in GATES.values()))))
    return x[:, columns(genes, sel)].toarray(), sel


def load_cells(name):
    folder = WORK / name
    previous(folder / "cells.json")
    return pd.read_parquet(folder / "cells.parquet")


def rowsums(x, idx):
    """Aggregate nonnegative integral counts by group, including sparse matrices."""
    index, z = np.unique(idx, return_inverse=True)
    m = sparse.csr_matrix(
        (np.ones(len(idx), dtype=np.int64), (z.ravel(), np.arange(len(idx)))),
        shape=(len(index), len(idx)),
    )
    a = m @ x
    return index, a.toarray() if sparse.issparse(a) else a


def ratio(n, d):
    n, d = np.broadcast_arrays(n, d)
    return np.divide(n, d, out=np.full(n.shape, np.nan), where=d != 0)


def per10k(n, d):
    return ratio(1e4 * n, d)
