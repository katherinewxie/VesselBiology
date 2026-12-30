"""Within-library standardization of myeloid RNA associations. No mouse response labels."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from arborst.common import readj, require

from ..response.refcheck.sources import public_counts
from ..tumor.matrices import PUBLIC, REF, load
from . import common_matrix, panel_map, public_files
from . import multiplex as mp
from .base import HERE, TARGETS, WORK, before, div, finish, loadtab, tab

PROTOCOL = HERE / "myeloid_plan.json"
MATRIX = ["Col1a1", "Col1a2", "Lum", "Pdgfra"]
TRIO = ["Acp5", "Egln3", "Fam20c"]
TUMOR = mp.MARKERS["tumor"].split()
OUTCOMES = TARGETS + ["Cdc42ep4"]
REQUIRED = sorted(set(mp.EC + " ".join(mp.MARKERS.values()).split() + ["Ptprc"]))
PRIMARY = "Ccr2"


def select(x, g, features):
    ok = ~g.duplicated(keep=False)
    i = g[ok].get_indexer(features)
    require((i >= 0).all(), "Missing RNA " + str(np.asarray(features)[i < 0]))
    return pd.DataFrame(x[:, np.flatnonzero(ok)[i]].toarray().astype("i8"), columns=features)


def comparisons(a):
    c = a.Ccr2.to_numpy() > 0
    w = a[TRIO].sum(1).to_numpy() > 0
    m = a[MATRIX].sum(1).to_numpy() > 0
    t = a[TUMOR].sum(1).to_numpy() > 0 if set(TUMOR) <= set(a) else np.zeros(len(a), bool)
    groups = {PRIMARY: (c, ~c), "trio": (w, ~w), "exclusive": (c & ~w, w & ~c), "matrix": (m, ~m)}
    if set(TUMOR) <= set(a):
        groups["tumor"] = (t, ~t)
    return groups, ~(m | t)


def standardize(depth, y, positive, negative, bins):
    """No imputation across nonoverlapping strata. Depth binning preserves ties."""
    require((depth > 0).all() and not (positive & negative).any(), "Exposure or support")
    edges = np.quantile(depth, np.arange(1, bins) / bins)
    label = np.searchsorted(edges, depth, side="left")

    def sums(mask):
        out = np.zeros((bins, 2 + 2 * y.shape[1]))
        np.add.at(
            out, label[mask], np.column_stack([np.ones(mask.sum()), depth[mask], y[mask], y[mask] > 0])
        )
        return out

    a, b = sums(positive), sums(negative)
    shared = (a[:, 1] > 0) & (b[:, 1] > 0)
    k = y.shape[1]
    if shared.any():
        w = 1 / (1 / a[shared, 1] + 1 / b[shared, 1])
        w /= w.sum()
        rates = np.stack([1e6 * w @ (v[shared, 2 : 2 + k] / v[shared, 1:2]) for v in (a, b)])
    else:
        rates = np.full((2, k), np.nan)
    src = np.stack([v[shared].sum(0) for v in (a, b)]).astype("i8")
    return rates, src, shared.sum()


def measure(source, unit, subgroup, x, genes, reference, nuclear=None):
    targets = [k for k in OUTCOMES if source != "Xenium" or k != "Rhoq"]
    context = TRIO + [PRIMARY] + MATRIX + ([] if source == "skin" else TUMOR)
    require(len(set(targets + context)) == len(targets + context), "Gene overlap")
    a = select(x, genes, targets + context)
    y = a[targets].to_numpy()
    depth = np.asarray(x.sum(1)).ravel().astype("i8")
    bg = depth - a.sum(1).to_numpy()
    require(len(a) and (bg > 0).all(), "Incomplete depth")
    ref = reference.set_index("gene").loc[targets]
    require(
        (ref.cells == len(a)).all()
        and np.array_equal(ref.total, np.repeat(depth.sum(), len(targets)))
        and np.array_equal(y.sum(0), ref["count"]),
        "Myeloid anchor or RNA changes " + unit,
    )
    groups, pure = comparisons(a)
    allcells = np.ones(len(a), bool)
    rules = [("main", 10, allcells, y), ("quintile", 5, allcells, y), ("restricted", 10, pure, y)]
    if nuclear is not None:
        require((nuclear <= y).all(), "Excess nuclear RNA")
        rules.append(("nuclear", 10, allcells, nuclear))
    rows = []
    for rule, bins, keep, z in rules:
        if not keep.any():
            continue
        for name, (u, v) in groups.items():
            if rule == "restricted" and name in ("matrix", "tumor"):
                continue
            rates, counts, strata = standardize(bg[keep], z[keep], u[keep], v[keep], bins)
            for i, gene in enumerate(targets):
                row = {
                    "source": source,
                    "unit": unit,
                    "subgroup": subgroup,
                    "rule": rule,
                    "contrast": name,
                    "gene": gene,
                    "n": len(a),
                    "total": depth.sum(),
                    "count": z[:, i].sum(),
                    "detected": (z[:, i] > 0).sum(),
                    "retained": keep.sum(),
                    "strata": strata,
                }
                for j, (label, mask) in enumerate(zip(["yes", "no"], [u, v], strict=True)):
                    for key, value in zip(
                        ["raw", "cells", "other", "umi", "positive", "cpm"],
                        [
                            (mask & keep).sum(),
                            counts[j, 0],
                            counts[j, 1],
                            counts[j, 2 + i],
                            counts[j, 2 + i + len(targets)],
                            rates[j, i],
                        ],
                        strict=True,
                    ):
                        row[label + "_" + key] = value
                row.update(
                    delta=rates[0, i] - rates[1, i],
                    fold=div(rates[0, i], rates[1, i]).item(),
                    eligible=bool(counts[:, 0].min() >= 20 and counts[:, 2 + i].sum() >= 20),
                )
                rows.append(row)
    return rows


def six():
    ref = loadtab("melanoma_rates").query("group=='myeloid'").rename(columns={"n": "cells"})
    rows = []
    for sample in PUBLIC:
        files = [REF / name for name in public_counts(sample)["source"]]
        (features,) = [f for f in files if "features" in f.name]
        (path,) = [f for f in files if "matrix" in f.name]
        genes = pd.Index(pd.read_csv(features, header=None, sep="\t")[1])
        with threadpool_limits(limits=2), gzip.open(path, "rb") as f:
            raw = mmread(f, spmatrix=True).T.tocsr()
        x, obs, _, _ = load(sample)
        require(np.array_equal(obs.counts, np.asarray(raw.sum(1)).ravel()), "GEO order")
        keep = (obs.n.between(500, 7500) & (obs.mt <= 0.15 * obs.counts)).to_numpy() & (
            np.asarray(x.sum(1)).ravel() >= 200
        )
        label, _ = mp.gate(select(raw, genes, REQUIRED))
        t = ref[ref["sample"] == sample]
        rows += measure("GSE208205", sample, t.arm.iloc[0], raw[keep & (label == "myeloid")], genes, t)
        print("Tumor", sample, flush=True)
    return rows


def treated():
    ref = loadtab("multiplex_rates").query("scheme=='main' and group=='myeloid'")
    sources, _ = public_files.fetch(readj(mp.PIN))
    files = {q.name: q for q in sources}
    rows = []
    for run in mp.LABELS:
        x, genes, _ = mp.parse(run, files)
        n = np.diff(x.indptr)
        mt = np.asarray(x[:, genes.str.startswith("mt-")].sum(1)).ravel()
        qc = (n >= 200) & (n <= 5000) & (mt <= 0.05 * np.asarray(x.sum(1)).ravel())
        label, _ = mp.gate(select(x, genes, REQUIRED))
        rows += measure(
            "GSE306115", run, "pooled", x[qc & (label == "myeloid")], genes, ref[ref.run == run]
        )
    print("Pooled", flush=True)
    return rows


def skin():
    groups = loadtab("skin_groups")
    with np.load(WORK / "skin_bulk.npz") as z:
        idx = pd.Index(z["genes"]).get_indexer(OUTCOMES)
        require(idx.min() >= 0 and z["common"][idx].all(), "Common targets")
        counts = z["counts"][:, idx]
    x, c, g = common_matrix.load_counts()
    rows = []
    for unit, q in c[c.lineage == "Myeloid"].groupby("sub_sample", observed=True):
        a = groups[(groups.sub_sample == unit) & (groups.lineage == "Myeloid")]
        ref = pd.DataFrame(
            {
                "gene": OUTCOMES,
                "cells": a.n.sum(),
                "total": a.common.sum(),
                "count": counts[a.index].sum(0),
            }
        )
        rows += measure("skin", unit, q["sample"].iloc[0], x[q.index.to_numpy()], g, ref)
    print("Skin", flush=True)
    return rows


def sections():
    ref = loadtab("micro_rates").query("mode=='Q20' and group=='myeloid'")
    rows = []
    for side in "SR":
        c, g, z, x, genes = panel_map.read(side)
        keep = (c.region & c.group.eq("myeloid")).to_numpy()
        idx = g.get_indexer([k for k in OUTCOMES if k != "Rhoq"])
        require(idx.min() >= 0, "Native features")
        rows += measure(
            "Xenium", side, "region", x[keep], genes, ref[ref.side == side], z["nuclear"][keep][:, idx]
        )
    return rows


def summarize(t):
    out = []
    for (source, rule, contrast, gene), q in t.groupby(["source", "rule", "contrast", "gene"]):
        z = q[q.eligible]
        nz = z[z.delta != 0]
        valid = (
            source == "GSE208205"
            and rule == "main"
            and contrast == PRIMARY
            and gene == "Rhoq"
            and len(nz) == 6
        )
        out.append(
            {
                "source": source,
                "rule": rule,
                "contrast": contrast,
                "gene": gene,
                "units": len(q),
                "eligible": len(z),
                "higher": (z.delta > 0).sum(),
                "lower": (z.delta < 0).sum(),
                "finite": z.fold.notna().sum(),
                "median": z.fold.median() if z.fold.notna().any() else np.nan,
                "minimum": z.fold.min(),
                "maximum": z.fold.max(),
                "p": binomtest((nz.delta > 0).sum(), 6).pvalue if valid else np.nan,
            }
        )
    return pd.DataFrame(out)


def main():
    deps = [
        before(k)
        for k in [
            "micro",
            "skin",
            "common_matrix",
            "multiplex",
            "roles",
            *(f"melanoma_{i}" for i in range(6)),
        ]
    ]
    t = pd.DataFrame(six() + treated() + skin() + sections())
    z = summarize(t)
    print(z.query("rule=='main' and contrast=='Ccr2'").round(3).to_string(index=False))
    finish(
        "myeloid_context",
        [tab("myeloid_contrasts", t), tab("myeloid_summary", z)],
        [
            Path(__file__),
            PROTOCOL,
            Path(mp.__file__),
            mp.BANK,
            mp.PIN,
            Path(common_matrix.__file__),
            Path(panel_map.__file__),
            Path(public_files.__file__),
            *deps,
        ],
        units=t[["source", "unit"]].drop_duplicates().shape[0],
    )


if __name__ == "__main__":
    main()
