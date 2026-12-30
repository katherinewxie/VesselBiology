"""Can outcome-blind calls from other donors recover the spatial gradients?

Class labels used in training come from the same atlas. This is an annotation
sensitivity, not independent histology. Keep the original cell outlines.
"""

import argparse
import os

import cv2
import numpy as np
import pandas as pd

from arborst.common import now, readj, require, sha, writej
from rna_review.likelihood import profiles

from . import atlas, bulk, groups, local, measure, regions, replay, statistics, summary
from . import sources as src

DIR = src.CACHE / "masked"
OMIT = sorted(set(groups.INDIVIDUAL + regions.OTHER + ["IL7R", "TRAC"]))
LABELS = np.asarray(bulk.LEVELS)


def model(rows, counts, genes):
    selected = [r for r in rows if r["reason"] == "eligible"]
    ids = sorted({r["donor"] for r in selected})
    keep = ~genes.isin(OMIT)
    pool = np.zeros((len(ids), len(LABELS), keep.sum()), np.int64)
    for r in selected:
        for j, name in enumerate(LABELS):
            pool[ids.index(r["donor"]), j] += counts[r["sid"], name][1][keep]
    return {
        key: np.log(profiles(pool[np.arange(len(ids)) != i], 2e-6).T) for i, key in enumerate(ids)
    }, keep


def classify(x, mask, model):
    y = x[:, mask]
    likelihood = y @ model
    support = likelihood.max(1) - np.partition(likelihood, -2, axis=1)[:, -2]
    use = (y.sum(1).A1 >= 10) & (support > 2.0)
    return np.where(use, LABELS[likelihood.argmax(1)], "unassigned")


def rebuild(r, c, labels, manifest):
    xy = c[["x", "y"]].to_numpy("float32").astype(float)
    file = regions.checked(src.path(r["bundle"], src.POLYS), manifest)
    polys, _ = regions.polies(
        pd.read_parquet(file, columns=["cell_id", "vertex_x", "vertex_y", "label_id"])
    )
    g, miss = regions.align(polys, c.cell_id, xy)
    require(not miss.any(), "Missing outline")
    b = labels == "BEC"
    t = labels == "T"
    links = regions.links(g, b, t, gaps=(4,))
    a = c.copy()
    for k in links:
        a[k] = links[k]
    a["depth"] = regions.sheet_distance(g, xy, labels == "KC")
    a["tdist"] = regions.distance(xy, t)
    a["broad"] = labels
    a["fine"] = np.where(labels == "F1", regions.P["fibroblast"], "other")
    return a


def evaluate(c, new, mode):
    z = new.copy()
    if mode == "concordant":
        z.loc[(new.broad == "Pericyte") & (c.broad != "Pericyte"), "broad"] = "other"
        z.loc[(new.broad == "BEC") & ~c.fine.isin(regions.P["venular"]), "broad"] = "other"
        z.loc[(new.broad == "F1") & (c.fine != regions.P["fibroblast"]), "fine"] = "other"
    out = []
    for x in measure.allocation(z, z):
        if x["tag"] == "base":
            out.append(x | {"target": "allocation", "selection": "all", "mode": mode})
    for target, features in (("BEC", ["SELE", "activation", "T spill"]), ("F1", ["LEPR"])):
        for away in [False, True]:
            s = groups.evaluate(groups.group_rows(z, groups.Design(target, 4, away)), features=features)
            if s is None:
                continue
            for j, f in enumerate(features):
                out.append(
                    {
                        "mode": mode,
                        "target": target,
                        "selection": "away" if away else "all",
                        "feature": f,
                        "estimate": float(s["effects"][0, j]),
                        "events_high": int(s["counts_high"][j]),
                        "events_low": int(s["counts_low"][j]),
                        **{k: v for k, v in s.items() if not isinstance(v, np.ndarray)},
                    }
                )
    return out


def run(index):
    local.verify()
    os.umask(0o077)
    cv2.setNumThreads(1)
    rows, counts = bulk.collect()
    profiles_, keep = model(rows, counts, atlas.genes())
    manifest = readj(src.STORE / "regions.json")
    valid = [r for r in rows if r["reason"] == "eligible"]
    for r in valid[index::10]:
        sid = r["sid"]
        c = replay.cells(sid, ["row", "cell_id"])
        q, x = atlas.load(sid)
        require(q.row.equals(c.row), "Wrong sample")
        labels = classify(x, keep, profiles_[r["donor"]])
        new = rebuild(r, c, labels, manifest)
        diag = {}
        for name in ("KC", "T", "BEC", "F1", "Pericyte"):
            ref = c.broad == name
            take = labels == name
            diag[name] = {
                k: int(v.sum())
                for k, v in {"original": ref, "assigned": take, "both": ref & take}.items()
            }
        data = [v for mode in ["masked", "concordant"] for v in evaluate(c, new, mode)]
        writej(
            DIR / f"{sid}.json",
            {
                "data": data,
                "qc": diag,
                "unassigned": int((labels == "unassigned").sum()),
                "n": len(c),
                "features": int(keep.sum()),
                "job": os.getenv("SLURM_ARRAY_JOB_ID"),
            },
        )
        print(sid, len(data), diag["BEC"], flush=True)


def collect():
    local.verify()
    rows = []
    records = []
    for r in atlas.rows():
        if r["reason"] == "eligible":
            rec = readj(DIR / f"{r['sid']}.json")
            records.append(rec)
            rows.extend([x | {k: r[k] for k in ("sid", "donor", "slide")} for x in rec["data"]])
    require(len(records) == 47 and len({r["features"] for r in records}) == 1, "Incomplete evaluation")
    qc = {
        name: {k: sum(r["qc"][name][k] for r in records) for k in rec}
        for name, rec in records[0]["qc"].items()
    }
    final = []
    cases = pd.DataFrame(rows)
    for keys, frame in cases.groupby(["mode", "target", "selection", "feature"]):
        s, totals, v = summary.effect(frame, keys[1] == "allocation")
        require(
            s
            == statistics.summarize(list(v.values()))
            | {"samples": len(frame), "slides": frame.slide.nunique()},
            "Inconsistent aggregation",
        )
        final.append(
            dict(zip(["mode", "target", "selection", "feature"], keys, strict=True))
            | s
            | {"totals": totals}
        )
        print(
            *keys,
            s["samples"],
            s["n"],
            s["positive"],
            *[round(s[k], 4) if s[k] is not None else None for k in ("mean", "lo", "hi")],
        )
    print(qc)
    writej(
        src.OUT / "masked.json",
        {
            "training_donors": 14,
            "donors": 15,
            "features": records[0]["features"],
            "omitted": sorted(set(OMIT) & set(atlas.genes())),
            "qc": qc,
            "unassigned": sum(r["unassigned"] for r in records),
            "cells": sum(r["n"] for r in records),
            "data": final,
            "clinical_estimate": False,
        },
    )
    writej(
        src.LOG / "masked.json",
        {
            "date": now(),
            "jobs": sorted({r["job"] for r in records}),
            "collection": os.getenv("SLURM_JOB_ID"),
            "data": sha(src.OUT / "masked.json"),
            "plan": sha(src.LOG / "local_plan.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect()
    else:
        run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
