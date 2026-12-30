"""Apply fixed early atlas labels once per external animal or sex-specific pool."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require

from .atlas_model import MODELPATH, OUT, normalized, predict, subsets
from .base import HERE, TARGETS, WORK, before, div, finish, loadtab, tab
from .papilla import DP, evidence, panels, split_states
from .wound_source import quality_metrics, read_library


def filename(i):
    return WORK / f"heldout_{i}.npz"


def run(i):
    prereqs = [before(k) for k in ["wound_source", "atlas_model", "references", "skin_intake"]]
    row = loadtab("wound_source").iloc[i]
    x, raw = read_library(row)
    umi, found, mt = quality_metrics(x, raw)
    loose = (found >= 200) & (mt <= 10)
    tight = (found >= 200) & (found <= 5000) & (mt <= 5)
    require(loose.sum() == row.qc and tight.sum() == row.strict, "Barcode selection changed")
    ref = loadtab("skin_features")
    common = pd.Index(ref.gene[ref.common])
    g = common.intersection(raw, sort=False)
    require(len(g) >= 0.97 * len(common) and set(TARGETS).issubset(g), "Common coverage")
    y = x[loose][:, raw.get_indexer(g)].astype("i4")
    del x
    total = np.asarray(y.sum(1)).ravel()
    ev = evidence(y, g, panels())
    ds = split_states(ev, 2)
    z, genes = normalized(y, g)
    with np.load(MODELPATH) as model:
        classes = [*model["classes"], OUT]
        transfer = predict(z, genes, model)
        available = genes.isin(model["genes"]).sum()
        features = len(model["genes"])
    labels = subsets(*transfer, ev)
    t = y[:, g.get_indexer(TARGETS)].toarray()
    n = len(total)
    records = []
    global_gene = []
    for qc, accept in [("strict", tight[loose]), ("loose", np.ones(n, dtype=bool))]:
        for case, label in labels.items():
            for group in classes if case in ("main", "any", "strict") else [DP]:
                ix = np.flatnonzero(accept & (label == group))
                m = len(ix)
                com = total[ix].sum()
                all_umi = umi[loose][ix].sum()
                if case == "main" and qc == "strict":
                    global_gene.append(y[ix].sum(axis=0, dtype=np.int64).A1)
                for j, k in enumerate(TARGETS):
                    ct = t[ix, j].sum()
                    entry = {
                        "study": row.study,
                        "gsm": row.gsm,
                        "day": row.day,
                        "sex": row.sex,
                        "qc": qc,
                        "case": case,
                        "group": group,
                        "gene": k,
                        "cells": m,
                        "common": com,
                        "all_umi": all_umi,
                        "count": ct,
                        "positive": np.count_nonzero(t[ix, j]),
                        "cpm": div(ct, com, 1e6).item(),
                        "full_cpm": div(ct, all_umi, 1e6).item(),
                        "DP": (ev.DP.to_numpy()[ix] >= 2).sum(),
                        "DS": (ev.DS.to_numpy()[ix] >= 2).sum(),
                        "DF": (ev.DF.to_numpy()[ix] >= 2).sum(),
                        "DS_only": (ds[ix] == "DS only").sum(),
                        "DS_only_count": t[ix[ds[ix] == "DS only"], j].sum(),
                        "vascular": (ev.vascular.to_numpy()[ix] >= 2).sum(),
                        "mural": (ev.mural.to_numpy()[ix] >= 2).sum(),
                    }
                    records.append(entry)
    out = pd.DataFrame(records)
    a = np.stack(global_gene)
    require(
        np.all(a.sum(0) == y[tight[loose]].sum(axis=0).A1), "Main labels do not partition all counts"
    )
    np.savez_compressed(
        filename(i), groups=np.asarray(classes, dtype="U"), genes=g.to_numpy(dtype="U"), counts=a
    )
    print(row.gsm, len(g), available, features)
    print(out.query('group=="Dermal papilla" and case=="main" and qc=="strict"').to_string(index=False))
    p = tab(f"heldout_{i}", out)
    finish(
        f"heldout_{i}",
        [p],
        [
            Path(__file__),
            HERE / "validation.json",
            HERE / "atlas_model.py",
            HERE / "papilla.py",
            HERE / "wound_source.py",
            *prereqs,
        ],
        [filename(i)],
        gsm=row.gsm,
        available=available,
        features=features,
        common=len(g),
        strict=tight.sum(),
        loose=n,
    )


if __name__ == "__main__":
    run(int(os.environ["SLURM_ARRAY_TASK_ID"]))
