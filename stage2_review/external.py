"""Reproduce GSE312932 from the deposited Xenium files.

Treat all endothelial components alike. No within-sample expression model
can make this different tissue assay a post-treatment test or a venule call.
"""

import argparse
import gzip
import io
import os

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from arborst.common import now, readj, require, sha, writej
from rna_review.likelihood import profiles

from . import atlas, bulk, groups, regions, replay, screen, statistics
from .sources import CACHE, LOG, OUT, STORE

CLASSES = [k for k in bulk.LEVELS if k not in ("F2/3", "KC_adnexal")]
PAIRED = {"BK21", "BK22", "BK23", "BK27", "BK30", "BK39", "BK51", "CE3", "CE4"}
EVIDENCE = CACHE / "external"
SETS = {**groups.POOLED, "T spill": [*regions.P["spill"], "IL7R", "TRAC"]}
ARMS = ["branch", "omit_score", "omit_outcomes", "revised"]
FACTORS = [*SETS, "SELE", "SELP"]
GEO = "GSE312932"


def train(sel, aggregate, corrected=False):
    allowed = [
        r
        for r in sel
        if (
            r["reason"] == "eligible"
            if corrected
            else (not r["panel_mismatch"] and r["donor"] not in PAIRED)
        )
    ]
    donors = sorted({r["donor"] for r in allowed})
    require(
        (len(allowed), len(donors)) == ((47, 15) if corrected else (24, 8)),
        "Unrecognized training cohort",
    )
    x = np.zeros((len(donors), len(CLASSES), 4993), np.int64)
    for r in allowed:
        for i, label in enumerate(CLASSES):
            x[donors.index(r["donor"]), i] += aggregate[r["sid"], label][1]
    return profiles(x, 2e-6).T


def classify(x, profiles_, features, genes, arm):
    active = genes.get_indexer(features)
    used = active >= 0
    excluded = {
        "branch": set(),
        "omit_score": set(SETS["activation"]),
        "omit_outcomes": set(regions.SCORES + ["CCL19", "IL7R", "TRAC"]),
        "revised": set(regions.SCORES + ["CCL19", "IL7R", "TRAC"]),
    }[arm]
    m = used & ~features.isin(excluded)
    p = profiles_[active[m]] + 1e-9
    p /= p.sum(axis=0)
    y = x[:, m]
    evidence = y @ np.log(p)
    high = evidence.max(1) - np.partition(evidence, -2, axis=1)[:, -2]
    n = y.sum(1).A1
    label = np.where((n >= 10) & (high > 2), np.array(CLASSES)[evidence.argmax(1)], "unassigned")
    return label, int(m.sum()), x[:, used].sum(1).A1


def load(sample):
    base = STORE / GEO / sample
    manifest = readj(STORE / "external.json")
    p = regions.checked(base / "cell_feature_matrix.h5", manifest)
    with h5py.File(p, "r") as h:
        m = h["matrix"]
        f = m["features"]
        keep = f["feature_type"].asstr()[:] == "Gene Expression"
        genes = pd.Index(f["name"].asstr()[:][keep])
        cells = pd.Index(m["barcodes"].asstr()[:])
        x = sparse.csr_matrix(
            (m["data"][:].astype(np.int64), m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:][::-1]),
        )[:, keep]
    require(genes.is_unique and len(genes) == 5101 and cells.is_unique, "Unexpected panel or barcodes")

    def parquet(name):
        path = regions.checked(base / (name + ".parquet.gz"), manifest)
        return pd.read_parquet(io.BytesIO(gzip.decompress(path.read_bytes())))

    c = parquet("cells").set_index("cell_id")
    require(c.index.is_unique and set(c.index) == set(cells), "Incomplete external alignment")
    c = c.loc[cells]
    require(np.array_equal(c.transcript_counts, x.sum(axis=1).A1), "External cell total mismatch")
    xy = c[["x_centroid", "y_centroid"]].to_numpy(float)
    polys, _ = regions.polies(parquet("cell_boundaries"))
    g, miss = regions.align(polys, cells, xy)
    return x, genes, xy, g, int(miss.sum())


def compare(q, away, seed=5306):
    c = q.loc[q.distance > 15] if away else q
    u = c.groupby("unit", sort=True).agg(
        {"n": "first", "t": "first", "total": "sum", **{k: "sum" for k in FACTORS}}
    )
    u = u[(u.n >= 2) & ((u.t >= u.n) | (u.t == 0))].copy()
    u["high"] = u.t > 0
    u["stratum"] = np.searchsorted([4, 8], u.n, side="right")
    v = groups.overlap(u)
    if v is None:
        return None
    s, a = pd.factorize(v.stratum)
    labels = np.tile(v.high.to_numpy(int), (1001, 1))
    rng = np.random.default_rng(seed)
    for j in range(len(a)):
        take = s == j
        labels[1:, take] = rng.permuted(labels[1:, take], axis=1)
    effects = groups.contrasts(v[FACTORS].to_numpy(float), v.total.to_numpy(float), s, labels)
    return {"high": int(v.high.sum()), "low": int((~v.high).sum()), "effects": effects}


def run(index):
    os.umask(0o077)
    sample = f"SSc{index + 1}"
    x, features, xy, g, miss = load(sample)
    genes = atlas.genes()
    require(
        len(genes.intersection(features)) == 4993
        and all(set(names).issubset(features) for names in SETS.values()),
        "Incorrect GEO features",
    )
    sel, counts = bulk.collect()
    p = train(sel, counts)
    revised = train(sel, counts, True)
    report = {
        "sample": sample,
        "n": len(xy),
        "genes": len(features),
        "shared": len(genes),
        "missing_outlines": miss,
        "classification": {},
        "job": os.getenv("SLURM_ARRAY_JOB_ID"),
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    draws = {}
    for arm in ARMS:
        labels, k, lib = classify(x, revised if arm == "revised" else p, features, genes, arm)
        b, t = labels == "BEC", labels == "T"
        qc = {"endothelial": int(b.sum()), "T": int(t.sum()), "features": k, "all": None, "away": None}
        report["classification"][arm] = qc
        if b.sum() < 60 or t.sum() < 10:
            continue
        assignment = regions.links(g, b, t, gaps=(4,))
        c = assignment[b][["g4", "n4", "t4"]].reset_index(drop=True)
        c.columns = ["unit", "n", "t"]
        c["total"] = lib[b]
        c["distance"] = regions.distance(xy, t)[b]
        for key in FACTORS:
            c[key] = x[b][:, features.get_indexer(SETS.get(key, [key]))].sum(1).A1
        for ab in ("all", "away"):
            effect = compare(c, ab == "away")
            if effect:
                draws[arm + ab] = effect.pop("effects")
                qc[ab] = effect
    np.savez_compressed(EVIDENCE / (sample + ".npz"), **draws)
    writej(EVIDENCE / (sample + ".json"), report)
    print(sample, report["n"], report["classification"]["branch"])


def assemble():
    origin = screen.table("ssc_cuffs")
    spots = screen.table("ssc_samples")
    data = [readj(p) for p in sorted(EVIDENCE.glob("SSc*.json"))]
    require(
        len(data) == 10 and all(r["genes"] == 5101 and r["shared"] == 4993 for r in data),
        "Missing GEO samples",
    )
    results = []
    checked = 0
    for arm in ARMS:
        for tag in ("all", "away"):
            rows = []
            for rec in data:
                z = rec["classification"][arm][tag]
                if not z:
                    continue
                name = rec["sample"]
                with np.load(EVIDENCE / (name + ".npz"), allow_pickle=False) as ar:
                    effect = ar[arm + tag]
                rows.append(z | {"effects": effect, "donor": name})
                if arm == "branch":
                    s = screen.one(
                        spots, sample=name, cells="all EC" if tag == "all" else "EC >15 um from any T"
                    )
                    require(
                        z["high"] == s.cuffed
                        and z["low"] == s.uncuffed
                        and statistics.rounded(effect[0, : len(SETS)], s[list(SETS)].to_numpy(float)),
                        "External sample mismatch " + name,
                    )
                    checked += 1
            if not rows:
                continue
            pooled = replay.rows_from_sections(rows, FACTORS)
            for j, r in enumerate(pooled):
                y = np.array([q["effects"][0, j] for q in rows])
                r["p_sign"] = statistics.summarize(y)["p_sign"]
                r["values"] = y.tolist()
                if arm == "branch" and r["feature"] in SETS:
                    orig = screen.one(
                        origin,
                        feature=r["feature"],
                        cells="all EC" if tag == "all" else "EC >15 um from any T",
                    )
                    for key in (
                        "donors",
                        "cuffed_units",
                        "uncuffed_units",
                        "log2RR",
                        "lo",
                        "hi",
                        "pos",
                        "p_flip",
                        "p_perm",
                        "null_mean",
                    ):
                        other = {
                            "donors": "biopsies",
                            "cuffed_units": "cuffed",
                            "uncuffed_units": "uncuffed",
                        }.get(key, key)
                        require(
                            statistics.rounded(r[key], orig[other]),
                            f"External summary mismatch {tag} {r['feature']} {key} {r[key]} {orig[other]}",
                        )
                results.append(
                    r
                    | {
                        "arm": arm,
                        "selection": tag,
                        "features_in_classifier": data[0]["classification"][arm]["features"],
                    }
                )
                if j == 0:
                    print(arm, tag, r["donors"], r["pos"], r["log2RR"], r["lo"], r["hi"], r["p_sign"])
    require(checked == len(spots) == 15, "Incomplete biopsy replay")
    writej(
        OUT / "external.json",
        {
            "cohort": GEO,
            "genes": 5101,
            "shared": 4993,
            "samples": len(data),
            "cells": sum(r["n"] for r in data),
            "missing_outlines": sum(r["missing_outlines"] for r in data),
            "verified_samples": checked,
            "verified_rows": len(origin),
            "outcomes": results,
        },
    )
    writej(
        LOG / "external.json",
        {
            "date": now(),
            "jobs": sorted({r["job"] for r in data}),
            "collection": os.getenv("SLURM_JOB_ID"),
            "retrieval": sha(STORE / "external.json"),
            "output": sha(OUT / "external.json"),
            "patient_inference": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    if p.parse_args().collect:
        assemble()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
