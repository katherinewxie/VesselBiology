"""Summary tables for predetermined RNA programs, marker-level checks and the discovery screen."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import readj, require, tsv, writej

from ...core import ROOT, SAMPLES, check
from .common import DEST, DIAG, HERE, MARKERS, PROGRAMS, WORKDIR, exclude, mkdir, signed

SIDES = ["s", "r"]


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def records():
    paths = []
    for name in SAMPLES:
        for suffix in ["", "_native"]:
            f = WORKDIR / f"{name}{suffix}.json"
            r = readj(f)
            check(ROOT, r["files"])
            check(ROOT, r["inputs"])
            require(r["name"] == name, "Sample mismatch")
            paths.append(f)
    return paths


def read(name):
    m = pd.read_parquet(WORKDIR / f"{name}.parquet")
    with np.load(WORKDIR / f"{name}.npz", allow_pickle=False) as raw:
        x = raw["counts"]
        g = pd.Index(raw["genes"])
        near = raw["neighbors"]
        n = raw["n"]
        tissue = raw["tissue"]
    native = {}
    with np.load(WORKDIR / f"{name}_native.npz", allow_pickle=False) as a:
        require(
            np.array_equal(a["genes"], g) and np.array_equal(a["cells"], m.loc[m.is_base, "index"]),
            "RNA identity",
        )
        require(np.array_equal(x[m.is_base], a["Q20"]), "Q20 mismatch")
        for key in ["Q30", "nuclear", "interior", "nuclear_interior"]:
            native[key] = a[key]
    require(np.array_equal(m.depth, x.sum(1)) and m["index"].is_unique, "RNA balance")
    require(len(n) == len(near) == m.is_base.sum(), "Background length")
    return {"m": m, "x": x, "g": g, "near": near, "n": n, "tissue": tissue, "native": native}


def load():
    paths = records()
    data = [read(name) for name in SAMPLES]
    g = data[0]["g"]
    require(g.equals(data[1]["g"]) and len(g) == 5006, "Panel mismatch")
    return data, g, paths


def design(g, sets=MARKERS):
    ii, jj = [], []
    for j, v in enumerate(sets.values()):
        ix = g.get_indexer(v)
        require(ix.min() >= 0 and len(set(ix)) == len(ix), "Unknown gene set")
        ii.extend(ix)
        jj.extend([j] * len(ix))
    w = sparse.csc_matrix((np.ones(len(ii), dtype=np.int32), (ii, jj)), shape=(len(g), len(sets)))
    return w


def transform(x, w):
    return (w.T @ x.T).T


def selected(d):
    m = d["m"]
    x = d["x"]
    for k in m:
        if k.startswith("is_"):
            yield k[3:], x[m[k].to_numpy()]
    for k, a in d["native"].items():
        yield k, a
        chosen = m.loc[m.is_base, "is_clean"].to_numpy()
        if k in ["interior", "nuclear", "nuclear_interior"]:
            yield f"clean_{k}", a[chosen]


def counts(x, w=None):
    depth = x.sum(axis=1, dtype=np.int64)
    rate = divide(1e4, depth)
    y = x if w is None else transform(x, w)
    total = y.sum(0, dtype=np.int64)
    hits = (y > 0).sum(0)
    require(len(y) > 0 and depth.sum() > 0, "Missing cells or library")
    return {
        "cells": len(y),
        "library": int(depth.sum()),
        "nonempty": int((depth > 0).sum()),
        "median_depth": float(np.median(depth)),
        "n": total,
        "positive": hits,
        "per10k": 1e4 * total / depth.sum(),
        "percell": total / len(y),
        "pct": 100 * hits / len(y),
        "equal": (rate[depth > 0] @ y[depth > 0]) / (depth > 0).sum(),
    }


def paired(rows):
    a, b = rows
    out = {f"{side}_{k}": v for side, r in zip(SIDES, rows, strict=True) for k, v in r.items()}
    for k in ("per10k", "percell", "pct", "equal"):
        if k in a:
            out["rr" if k == "per10k" else k + "_rr"] = divide(b[k], a[k])
    return out


def states(data, g, sets=MARKERS):
    weights = design(g, sets)
    tissue = [transform(d["tissue"], weights) for d in data]
    out = []
    for (tag, x), (k, y) in zip(*(selected(d) for d in data), strict=True):
        require(tag == k, "Selection pairing")
        vals = [counts(a, weights) for a in [x, y]]
        detail = {
            "subset": tag,
            "marker": list(sets),
            "genes": [" ".join(v) for v in sets.values()],
            **paired(vals),
        }
        if tag == "base":
            for side, obs, all_counts in zip(SIDES, vals, tissue, strict=True):
                detail[side + "_region"] = all_counts
                detail[side + "_share_pct"] = 100 * divide(obs["n"], all_counts)
        out.append(pd.DataFrame(detail))
    return pd.concat(out, ignore_index=True)


def local(d, w=None, mask="is_base"):
    m = d["m"]
    active = m.is_base.to_numpy()
    chosen = m.loc[active, mask].to_numpy()
    den = d["near"].sum(1, dtype=np.int64)
    use = chosen & (d["n"] >= 3) & (den > 0)
    x = d["x"][active][use]
    y = d["near"][use]
    depth = x.sum(1)
    require(use.sum() > 0 and min(depth) > 0, "No local neighbors")
    if w is not None:
        x = transform(x, w)
        y = transform(y, w)
    expected = (depth / den[use]) @ y
    observed = x.sum(0, dtype=np.int64)
    return {
        "cells": int(use.sum()),
        "pool": int(chosen.sum()),
        "median_neighbors": float(np.median(d["n"][use])),
        "library": int(depth.sum()),
        "n": observed,
        "per10k": 1e4 * observed / depth.sum(),
        "local": 1e4 * expected / depth.sum(),
        "local_fold": divide(observed, expected),
    }


def local_table(data, g, sets=MARKERS):
    w = design(g, sets)
    out = []
    for tag in ["base", "no_other", "clean", "multi"]:
        a, b = [local(d, w, mask="is_" + tag) for d in data]
        out.append(
            pd.DataFrame(
                {
                    "subset": tag,
                    "marker": list(sets),
                    **paired([a, b]),
                    "local_rr": divide(b["local"], a["local"]),
                    "relative_rr": divide(b["local_fold"], a["local_fold"]),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def gate_screen(data, g):
    full = {"gene": g, "excluded": g.isin(exclude() | set().union(*DIAG.values()))}
    common = np.ones(len(g), bool)
    for k in ["base", "disjoint", "clean", "multi", "nuclear", "interior"]:
        arrays = [
            d["native"][k] if k in d["native"] else d["x"][d["m"]["is_" + k].to_numpy()] for d in data
        ]
        q = [counts(a) for a in arrays]
        summary = paired(q)
        for key in [
            "s_n",
            "r_n",
            "s_positive",
            "r_positive",
            "s_per10k",
            "r_per10k",
            "rr",
            "percell_rr",
            "equal_rr",
        ]:
            full[k + "_" + key] = summary[key]
        if k in ["base", "disjoint"]:
            for u in q:
                common &= (u["n"] >= 20) & (u["positive"] >= 10)
    for side, d in zip(SIDES, data, strict=True):
        near = local(d)
        full[f"{side}_local_fold"] = near["local_fold"]
        full[f"{side}_local_rate"] = near["local"]
    full["support"] = common
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = np.log2(full["base_rr"]), np.log2(full["disjoint_rr"])
    good = common & ~full["excluded"] & ((a * b) > 0)
    full["score"] = np.where(good, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), np.nan)
    out = pd.DataFrame(full)
    out["rank"] = out.score.abs().rank(ascending=False, method="first")
    return out.sort_values(["rank", "gene"])


def run():
    mkdir()
    data, g, files = load()
    out = states(data, g)
    near = local_table(data, g)
    all_genes = gate_screen(data, g)
    paths = []
    for key, df in [("states", out), ("local", near), ("screen", all_genes)]:
        path = DEST / (key + ".tsv")
        tsv(df, path)
        paths.append(path)
    items = list(PROGRAMS) + [
        "Cxcl9",
        "Cxcl10",
        "Apln",
        "Angpt2",
        "Ackr1",
        "Icam1",
        "Vcam1",
        "Selp",
        "Sele",
        "Cd274",
        "Mki67",
        "Vegfa",
        "Ptprc",
        "Pdgfb",
    ]
    cols = [
        "marker",
        "s_n",
        "r_n",
        "s_per10k",
        "r_per10k",
        "s_pct",
        "r_pct",
        "rr",
        "percell_rr",
        "s_share_pct",
        "r_share_pct",
    ]
    print(out[(out.subset == "base") & out.marker.isin(items)][cols].round(3).to_string(index=False))
    print(
        near[(near.subset == "base") & near.marker.isin(items)][
            ["marker", "s_local_fold", "r_local_fold", "local_rr", "relative_rr"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        all_genes.head(40)[
            [
                "gene",
                "base_s_n",
                "base_r_n",
                "base_rr",
                "disjoint_rr",
                "clean_rr",
                "multi_rr",
                "interior_rr",
                "s_local_fold",
                "r_local_fold",
                "score",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    writej(
        WORKDIR / "tables.json",
        {
            "inputs": signed(files + [Path(__file__), HERE / "plan.json"]),
            "files": signed(paths),
            "job": os.environ["SLURM_JOB_ID"],
        },
    )


if __name__ == "__main__":
    run()
