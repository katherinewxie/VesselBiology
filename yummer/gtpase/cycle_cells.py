"""Post hoc detection, baseline-gene and composition checks for synthesis RNA."""

import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, writej
from yummer.core import private
from yummer.gtpase import metabolic as met
from yummer.gtpase import panel_map
from yummer.gtpase.base import HERE, WORK, before
from yummer.gtpase.common_matrix import load_counts
from yummer.response.base import sign
from yummer.response.refcheck.sources import public_counts
from yummer.tumor.matrices import PUBLIC, REF, load

RULES = Path(__file__).with_name("cycle_plan.json")
SPEC = readj(RULES)
PANEL = SPEC["panel"]
TARGETS = SPEC["targets"]
FOLDER = WORK / "cycle"
ATLAS = "Skin atlas"


def correlations(v, score, strata):
    """Pearson correlation after group centering. Leave constant variables undefined."""
    labels, groups, counts = np.unique(strata, axis=0, return_inverse=True, return_counts=True)
    groups = groups.ravel()
    values = np.column_stack((score, v)).astype(float)
    means = np.zeros((len(labels), values.shape[1]))
    np.add.at(means, groups, values)
    a = values - (means / counts[:, None])[groups]
    norms = np.linalg.norm(a, axis=0)
    denom = norms[0] * norms[1:]
    return np.divide(a[:, 0] @ a[:, 1:], denom, out=np.full(denom.shape, np.nan), where=denom > 1e-10)


def bins(value):
    return np.floor(20 * (rankdata(value) - 0.5) / len(value)).astype(int)


def evaluate(x, g, source, sample, label, subtype=None, subset="main"):
    """Match per matrix on detection. Background genes only serve as descriptive controls."""
    n = x.shape[0]
    active = [k for k in TARGETS if k in g]
    key = {"source": source, "sample": sample, "population": label, "subset": subset, "cells": n}
    require(
        g.is_unique
        and set(PANEL + ["Mki67"]) <= set(g)
        and set(TARGETS) - set(active) == ({"Rhoq"} if source == met.SPATIAL else set()),
        "Cycle feature coverage",
    )
    x = x.tocsr(copy=True)
    x.eliminate_zeros()
    panel = g.get_indexer(PANEL)
    mk = g.get_loc("Mki67")
    breadth = x[:, panel].getnnz(axis=1)
    distinct = x.getnnz(axis=0)
    eligible = (distinct >= 10) & (distinct <= n - 10)
    excluded = g.isin(PANEL + active + ["Mki67"]) | g.str.match(r"(?i)^(?:mt-|Rpl|Rps|duplicate_)")
    pos = np.flatnonzero(eligible & ~excluded)
    matches = {}
    for k in active:
        j = g.get_loc(k)
        if n >= 200 and eligible[j] and len(pos) >= 99 and np.ptp(breadth) > 0:
            order = np.lexsort((g[pos].to_numpy(), np.abs(distinct[pos].astype(int) - int(distinct[j]))))
            matches[k] = pos[order[:99]]
    base = [
        key
        | {
            "gene": k,
            "positive": int(distinct[g.get_loc(k)]),
            "with_marker": int((breadth > 0).sum()),
            "several_markers": int((breadth >= 2).sum()),
            "supported": k in matches,
        }
        for k in active
    ]
    if not matches:
        return base, [], []
    tested = np.unique(np.concatenate([g.get_indexer(active), panel, [mk], *matches.values()])).astype(
        int
    )
    other = x.getnnz(axis=1) - x[:, tested].getnnz(axis=1)
    total = x.sum(axis=1).A1 - x[:, tested].sum(axis=1).A1
    detected_mk = x[:, mk].toarray().ravel() > 0
    spec = {
        "none": np.zeros(n, dtype=int),
        "complexity": bins(other),
        "Mki67": np.column_stack([bins(other), detected_mk]),
    }
    if source != met.STUDY:
        spec["depth"] = np.column_stack((bins(other), bins(total)))
    if subtype is not None:
        spec["subtype"] = np.column_stack((bins(other), pd.factorize(subtype)[0]))
    rows = []
    refs = []
    for k, idx in matches.items():
        a = x[:, np.r_[g.get_loc(k), idx]].toarray()
        for scenario, covariates in spec.items():
            rates = correlations(a > 0, rankdata(breadth), covariates)
            controls = rates[1:]
            controls = controls[np.isfinite(controls)]
            percentile = (
                (np.mean(controls < rates[0]) + np.mean(controls <= rates[0])) / 2
                if np.isfinite(rates[0]) and len(controls)
                else np.nan
            )
            absolute = np.nan
            if source != met.STUDY:
                absolute = correlations(a[:, :1], rankdata(breadth), covariates)[0]
            base_record = key | {"gene": k, "adjust": scenario}
            rows.append(
                base_record
                | {
                    "target_r": rates[0],
                    "controls": len(controls),
                    "percentile": percentile,
                    "control_r": np.median(controls) if len(controls) else np.nan,
                    "raw_r": absolute,
                    "positive": int((a[:, 0] > 0).sum()),
                    "control_detection_gap": float(
                        np.max(np.abs(distinct[idx].astype(int) - int(distinct[g.get_loc(k)]))) / n
                    ),
                }
            )
            if scenario == "complexity":
                refs.extend(
                    [
                        base_record | {"control": g[j], "positive": int(distinct[j]), "r": value}
                        for j, value in zip(idx, rates[1:], strict=True)
                    ]
                )
    return base, rows, refs


def public_matrix(i):
    sample = PUBLIC[i]
    files = [REF / k for k in public_counts(sample)["source"]]
    (features,) = [p for p in files if "features" in p.name]
    (matrix,) = [p for p in files if "matrix" in p.name]
    genes = pd.Index(pd.read_csv(features, header=None, sep="\t")[1])
    with threadpool_limits(limits=2), gzip.open(matrix, "rb") as f:
        raw = mmread(f, spmatrix=True).T.tocsr()
    x, obs, _, _ = load(sample)
    require(np.array_equal(obs.counts, raw.sum(1).A1), "Public matrix")
    qc = (obs.n.between(500, 7500) & (obs.mt <= 0.15 * obs.counts)).to_numpy() & (x.sum(1).A1 >= 200)
    raw = raw[qc]
    g = pd.Index(
        [
            f"duplicate_{j}" if bad else k
            for j, (k, bad) in enumerate(zip(genes, genes.duplicated(keep=False), strict=True))
        ]
    )
    with np.load(WORK / f"melanoma_{i}.npz") as z:
        mask = z["label"] == "tumor"
        j = g.get_indexer(z["genes"])
        require(
            (j >= 0).all()
            and np.array_equal(raw[:, j].toarray(), z["values"])
            and np.array_equal(raw.sum(1).A1, z["lib"]),
            "RNA cell order",
        )
    return raw[mask], g


def omitted_scores(x, sample):
    rows = []
    vals = x[met.OUTCOMES]
    bins_ = bins(x["detected"].to_numpy() - (vals.to_numpy() > 0).sum(axis=1))
    ranks = pd.DataFrame(rankdata(vals.to_numpy(), axis=0), columns=vals.columns)
    for gene in [None, *met.FEATURES[met.SYN]]:
        score = ranks[[k for k in met.FEATURES[met.SYN] if k != gene]].mean(axis=1)
        res = correlations(ranks[TARGETS].to_numpy(), score, bins_)
        for k, r in zip(TARGETS, res, strict=True):
            rows.append({"sample": sample, "gene": k, "omitted": gene or "none", "r": r})
    return rows


def analyze(i):
    data = [[], [], []]
    omit = []

    def save(result):
        for rows, extra in zip(data, result, strict=True):
            rows.extend(extra)

    if i < 6:
        x, g = public_matrix(i)
        save(evaluate(x, g, met.DISCOVERY, PUBLIC[i], "tumor-like"))
    elif i == 6:
        meta, _files = met.inputs()
        original = set(meta.loc[meta.kind == "primary", "sample"])
        cells, x, g = met.read_matrix(full=True)
        for sample, unit in cells.groupby("sample"):
            if len(unit) < 200 or sample not in original:
                continue
            save(evaluate(x[unit.index], g, met.STUDY, sample, "NC-derived"))
            selected = unit[met.FEATURES["lineage"]].gt(0).any(axis=1) & unit[
                met.FEATURES["competing"]
            ].gt(0).sum(axis=1).lt(2)
            save(evaluate(x[unit.index[selected]], g, met.STUDY, sample, "NC-derived", subset="lineage"))
            omit.extend(omitted_scores(unit, sample))
        require(len(omit) == 8 * 3 * 11, "Primary studies")
    elif i == 7:
        x, c, g = load_counts()
        mask = c.lineage.isin(SPEC["skin"])
        ids = pd.Series(np.arange(len(c)), index=c.index)
        for (sample, label), group in c[mask].groupby(["sub_sample", "lineage"], observed=True):
            index = ids.loc[group.index].to_numpy()
            save(evaluate(x[index], g, ATLAS, str(sample), label, group.leiden_sub.to_numpy()))
    else:
        side = "SR"[i - 8]
        c, _g, _z, x, genes = panel_map.read(side)
        mask = (c.region & c.group.eq("tumor")).to_numpy()
        save(evaluate(x[mask], genes, met.SPATIAL, side, "tumor-like"))
    return [pd.DataFrame(rows) for rows in [*data, omit]]


def sources(i):
    sources = [Path(__file__), RULES, Path(met.__file__), met.PLAN]
    if i < 6:
        sources.extend([before(f"melanoma_{i}", True), HERE / "melanoma.py"])
    elif i == 6:
        sources.extend([before("metabolic", True), met.SOURCES])
    elif i == 7:
        sources.extend([before("common_matrix", True), HERE / "common_matrix.py"])
    else:
        sources.extend([before("native_" + "SR"[i - 8], True), Path(panel_map.__file__)])
    return sources


def files(i):
    return [FOLDER / f"{i}_{k}.parquet" for k in range(4 if i == 6 else 3)]


def main():
    i = int(os.environ["SLURM_ARRAY_TASK_ID"])
    private(FOLDER)
    fingerprints = sign(sources(i))
    values = analyze(i)
    paths = files(i)
    for p, tab in zip(paths, values[: len(paths)], strict=True):
        tab.to_parquet(p, index=False)
    writej(
        FOLDER / f"{i}.json",
        {"index": i, "inputs": fingerprints, "files": sign(paths), "job": os.environ["SLURM_JOB_ID"]},
    )
    print("Cycle panels", i, [len(x) for x in values])


if __name__ == "__main__":
    main()
