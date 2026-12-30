"""Post-screen transfer to GSE312932 with outcome-masked RNA assignment.

Broader endothelial groups and size matching only. No clinical metadata
or between-cohort estimator is used.
"""

import argparse
import os

import numpy as np
import pandas as pd

from arborst.common import now, readj, require, sha, writej
from rna_review.likelihood import profiles

from . import atlas, bulk, external, groups, lock, measure, regions, relabel, statistics
from .sources import CACHE, LOG, OUT

DIR = CACHE / "transfer"
ARMS = ("revised", "full")
MURAL = ("CCL26", "ADRA2B")


def verify():
    lock.verify()
    p = readj(LOG / "transfer_plan.json")
    require(
        p["plan"]
        == sha("stage2_review/transfer_plan.json")
        == "99b57b694ff3b5510d27c6e72698aa31cd66bd426ba318449d490c07431ce59a"
        and p["external"] == sha(OUT / "external.json"),
        "Transfer scope changed",
    )


def full_profile(rows, counts, keep):
    selected = [r for r in rows if r["reason"] == "eligible"]
    ids = sorted({r["donor"] for r in selected})
    x = np.zeros((len(ids), len(relabel.LABELS), keep.sum()), np.int64)
    for r in selected:
        for j, label in enumerate(relabel.LABELS):
            x[ids.index(r["donor"]), j] += counts[r["sid"], label][1][keep]
    return np.log(profiles(x, 2e-6).T)


def allocation(c, mask, gene):
    e = regions.selected(c)
    a = mask & e
    require(a.any() and (e & ~a).any(), "No exposure for attribution")
    obs = int(c.loc[a, gene].sum())
    all_gene = int(c.loc[e, gene].sum())
    lib = int(c.total[a].sum())
    total = int(c.total[e].sum())
    expect = lib / total * all_gene
    return {
        "value": float(np.log2((obs + 0.5) / (expect + 0.5))),
        "observed": obs,
        "gene": all_gene,
        "assigned": lib,
        "rna": total,
        "cells": int(a.sum()),
        "all_cells": int(e.sum()),
    }


def score(c, use, feature):
    a = c.loc[use & (c.n4 >= 2) & ((c.t4 == 0) | (c.t4 >= c.n4))]
    z = a.groupby("g4").agg({"n4": "first", "t4": "first", "total": "sum", feature: "sum"})
    z["cells"] = a.groupby("g4").size()
    z["high"] = z.t4 > 0
    z["stratum"] = np.searchsorted([4, 8], z.n4, side="right")
    s = groups.evaluate(z, features=[feature])
    if s is None:
        return None
    return {
        "value": float(s["effects"][0, 0]),
        "events_high": int(s["counts_high"][0]),
        "events_low": int(s["counts_low"][0]),
        **{k: v for k, v in s.items() if not isinstance(v, np.ndarray)},
    }


def run(index):
    os.umask(0o077)
    verify()
    name = f"SSc{index + 1}"
    x, features, xy, g, miss = external.load(name)
    rows, counts = bulk.collect()
    genes = atlas.genes()
    require(genes.isin(features).all(), "Incomplete external panel")
    data = x[:, features.get_indexer(genes)]
    keep = ~genes.isin(relabel.OMIT)
    samples = {}
    for arm in ARMS:
        if arm == "revised":
            labels, nfeat, total = external.classify(
                x, external.train(rows, counts, True), features, genes, arm
            )
        else:
            labels = relabel.classify(data, keep, full_profile(rows, counts, keep))
            nfeat, total = int(keep.sum()), data.sum(1).A1
        c = pd.DataFrame({"broad": labels, "total": total})
        b, t = labels == "BEC", labels == "T"
        for gene in [*MURAL, "SELE", "LEPR"]:
            c[gene] = data[:, genes.get_loc(gene)].toarray().ravel()
        gate = (data[:, genes.get_indexer(regions.P["mural_gate"])] > 0).sum(1).A1 >= 2
        c["panel"] = data[:, genes.get_indexer(regions.P["pooled"])].sum(1).A1
        tests = {}
        for gene in MURAL:
            tests[gene] = allocation(c, labels == "Pericyte", gene)
            tests["markers_" + gene] = allocation(c, gate, gene)
        if b.sum() >= 60 and t.sum() >= 10:
            c = pd.concat([c, regions.links(g, b, t, gaps=(4,))], axis=1)
            far = regions.distance(xy, t) > 15
            for f, use in [
                ("SELE", b),
                ("panel", b & far),
                ("LEPR", (labels == "F1") & (c.gap_um <= 15)),
            ]:
                value = score(c, use, f)
                if value:
                    tests[f] = value
        samples[arm] = {"tests": tests, "features": nfeat}
    writej(
        DIR / f"{name}.json", {"job": os.getenv("SLURM_ARRAY_JOB_ID"), "arms": samples, "missing": miss}
    )
    print(name, {k: list(v["tests"]) for k, v in samples.items()}, flush=True)


def evidence(vals):
    # No rate ratio can be estimated when neither group has events.
    # Keep support and ties, reserve the test and suppress the spurious zero interval.
    totals = {k: sum(v[k] for v in vals) for k in vals[0] if k != "value"} if vals else {}
    values = [v["value"] for v in vals]
    stats = statistics.summarize(values)
    available = totals.get("gene", totals.get("events_high", 0) + totals.get("events_low", 0)) > 0
    if not available:
        require(not stats["positive"] and not stats["negative"], "Nonzero contrast without counts")
        stats.update(mean=None, lo=None, hi=None, omit_min=None, omit_max=None)
    return stats | {"totals": totals, "estimable": available, "values": values if available else []}


def collect():
    verify()
    records = [readj(p) for p in sorted(DIR.glob("SSc*.json"))]
    require(len(records) == 10, "Missing transfer data")
    original = readj(OUT / "external.json")
    out = {}
    for arm in ARMS:
        tests = {}
        for feature in [*measure.PRIMARY, "markers_CCL26", "markers_ADRA2B"]:
            vals = [
                rec["arms"][arm]["tests"][feature]
                for rec in records
                if feature in rec["arms"][arm]["tests"]
            ]
            x = [v["value"] for v in vals]
            if arm == "revised" and feature in ("SELE", "panel"):
                origin = next(
                    r
                    for r in original["outcomes"]
                    if r["arm"] == arm
                    and (r["feature"], r["selection"])
                    == (("SELE", "all") if feature == "SELE" else ("activation", "away"))
                )
                require(
                    np.allclose(x, origin["values"], rtol=0, atol=1e-10), "Failed external cross-check"
                )
            tests[feature] = evidence(vals)
        if arm == "revised":
            adj = statistics.adjust([tests[k]["p_sign"] for k in measure.PRIMARY])
            for f, p in zip(measure.PRIMARY, adj, strict=True):
                tests[f]["holm"] = float(p) if np.isfinite(p) else None
        out[arm] = {"features": records[0]["arms"][arm]["features"], "tests": tests}
        for k, r in tests.items():
            print(
                arm,
                k,
                r["n"],
                r["positive"],
                r["negative"],
                *[round(r[a], 4) if r[a] is not None else None for a in ("mean", "lo", "hi")],
                r.get("holm"),
                r["totals"].get("observed"),
                r["totals"].get("gene"),
            )
    writej(
        OUT / "transfer.json",
        {"cohort": "GSE312932", "scope": "exploratory", "clinical_estimate": False, "arms": out},
    )
    writej(
        LOG / "transfer.json",
        {
            "plan": sha(LOG / "transfer_plan.json"),
            "date": now(),
            "jobs": sorted({r["job"] for r in records}),
            "collection": os.getenv("SLURM_JOB_ID"),
            "data": sha(OUT / "transfer.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
