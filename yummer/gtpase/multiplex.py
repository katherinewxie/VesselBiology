"""Independent context from two mixed 10x YUMMER1.7 libraries. No mouse-level tests."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from arborst.common import readj, require

from . import public_files
from .base import HERE, TARGETS, div, finish, tab

PIN = HERE / "multiplex_sources.json"
PLAN = HERE / "multiplex_plan.json"
BANK = HERE.parent / "response/refcheck/plan.json"
MARKERS = readj(BANK)["anchors"]
EC = ["Cdh5", "Kdr", "Egfl7", "Tek", "Pecam1", "Ecscr", "Vwf", "Esam"]
TAGS = ["Isotype", "anti-PD1", "anti-MIF", "anti-PD1-MIF", "anti-PD1-MIF-DDT"]
GENES = [
    *TARGETS,
    *[
        "Cdc42ep4",
        "Cdc42ep5",
        "Pak1",
        "Foxc2",
        "Efnb2",
        "Notch4",
        "Igf2bp1",
        "Ccl2",
        "Ccl7",
        "Ccr2",
        "Acp5",
        "Egln3",
        "Fam20c",
        "Timp1",
        "Fcgr4",
        "Dct",
        "Pmel",
        "Sox10",
        "Tyrp1",
        "Tyr",
        "Mitf",
        "Axl",
        "Mki67",
        "Has2",
        "Msln",
        "Pdgfra",
        "Ptprc",
        "Cd3e",
        "Pecam1",
        "Csf1r",
        "Cd68",
        "Lyz2",
        "Col1a1",
        "Fn1",
        "Hk2",
        "Slc2a1",
    ],
]
CLASSES = ["tumor", "myeloid", "T", "NK", "endothelial", "matrix", "other"]
LABELS = ["short", "long"]


def robust_high(x):
    """Two normals for a winsorized log tag-to-other ratio, without reading gene values."""
    a = np.asarray(x, float)
    z = np.clip(a, *np.quantile(a, [0.005, 0.995]))
    center = np.quantile(z, [0.4, 0.93])
    w = np.array([0.8, 0.2])
    var = np.full(2, max(z.var() * 0.5, 0.04))
    for _ in range(100):
        logp = np.log(w) - 0.5 * np.log(var) - 0.5 * (z[:, None] - center) ** 2 / var
        post = softmax(logp, axis=1)
        n = post.sum(axis=0)
        if n.min() < 5:
            return np.zeros(len(z), bool)
        center = (post.T @ z) / n
        w = n / len(z)
        var = np.maximum(0.04, (post * (z[:, None] - center) ** 2).sum(0) / n)
    i = int(np.argmax(center))
    return (post[:, i] >= 0.99) & (z > center.mean()) & (np.ptp(center) > 0.7)


def calls(tags):
    require(tags.ndim == 2 and tags.shape[1] == 5 and tags.min() >= 0, "Hash counts")
    total = tags.sum(axis=1)
    best = tags.argmax(axis=1)
    runner, first = np.sort(tags, axis=1)[:, -2:].T

    def top(frac, n, margin):
        return np.where((total >= n) & (first >= frac * total) & (first >= margin * runner), best, -1)

    y = np.log((tags + 0.5) / (total[:, None] - tags + 0.5))
    high = np.column_stack([robust_high(v) for v in y.T])
    mixture = np.where((total >= 10) & (high.sum(axis=1) == 1) & (high.argmax(axis=1) == best), best, -1)
    return {"dominant": top(0.70, 10, 3), "strict": top(0.90, 20, 5), "mixture": mixture}


def parse(prefix, files):
    stem = "GSE306115_" + prefix + "_"
    index = pd.read_csv(files[stem + "features.tsv.gz"], header=None, sep="\t", keep_default_na=False)
    bc = pd.read_csv(files[stem + "barcodes.tsv.gz"], header=None, sep="\t")
    rna = index[2].eq("Gene Expression").to_numpy()
    require(
        index[0].is_unique
        and (index.loc[~rna, 2] == "Antibody Capture").all()
        and index.loc[~rna, 1].tolist() == TAGS
        and index.loc[~rna, 0].tolist() == [f"Hash-tag{i}" for i in range(1, 6)]
        and bc[0].is_unique,
        "Feature and cell key alignment",
    )
    with threadpool_limits(limits=2), gzip.open(files[stem + "matrix.mtx.gz"], "rb") as f:
        x = mmread(f, spmatrix=True).T.tocsr()
    require(
        x.shape == (len(bc), len(index)) and x.data.min() > 0 and np.issubdtype(x.dtype, np.integer),
        "Matrix",
    )
    return x[:, rna], pd.Index(index.loc[rna, 1]), x[:, ~rna].toarray()


def gate(g):
    """Same transcript evidence rules as the earlier six-tumor mouse reference."""

    def get(k):
        return g[MARKERS[k].split()].to_numpy()

    my = get("myeloid")
    m = get("matrix")
    a = get("tumor")
    e = g[EC].to_numpy()
    t = get("T").sum(1)
    nk = (g.Nkg7.to_numpy() >= 3) & ((g.Ncr1 + g.Klra8).to_numpy() > 0)
    matrix = ((m > 0).sum(1) >= 2) & (m.sum(1) >= 5)
    endothelial = (e.sum(1) >= 4) & ((e > 0).sum(1) >= 2) & (e[:, :4].sum(1) > 0)
    tumor = (a.sum(1) >= 3) & ((a > 0).sum(1) >= 2) & (t == 0) & (my.sum(1) <= 2) & ~nk & ~matrix
    innate = ((my > 0).sum(1) >= 3) & (my.sum(1) >= 6) & (get("myeloid_core").sum(1) >= 2)
    y = np.column_stack([tumor, innate, t >= 3, nk])
    first = np.where(y.sum(1) == 1, np.array(CLASSES[:4])[y.argmax(1)], "other")
    mixed = matrix | endothelial
    labels = np.select(
        [(first == "other") & endothelial & ~matrix, (first == "other") & ~endothelial & matrix, mixed],
        ["endothelial", "matrix", "other"],
        first,
    )
    immune = t + my.sum(1) + get("NK").sum(1) + g.Ptprc.to_numpy()
    strict = (labels == "tumor") & (immune == 0) & (m.sum(1) == 0) & (e.sum(1) == 0)
    return labels, strict


def analyze(run, files):
    x, genes, adt = parse(run, files)
    required = sorted(set(GENES + EC + " ".join(MARKERS.values()).split()))
    keep = ~genes.duplicated(keep=False)
    idx = genes[keep].get_indexer(required)
    require(idx.min() >= 0, "Missing or ambiguous markers " + str(np.array(required)[idx < 0]))
    signals = pd.DataFrame(x[:, np.flatnonzero(keep)[idx]].toarray(), columns=required)
    labels, pure = gate(signals)
    numbers = np.asarray(x.sum(axis=1)).ravel()
    meta = np.asarray(x[:, genes.str.startswith("mt-")].sum(axis=1)).ravel()
    ngenes = np.diff(x.indptr)
    qc = (ngenes >= 200) & (ngenes <= 5000) & (meta <= 0.05 * numbers)
    liberal = (ngenes >= 200) & (ngenes <= 5000) & (meta <= 0.10 * numbers)
    barcodes = calls(adt)
    rules = [("main", "pooled", qc), ("mt10", "pooled", liberal)]
    tags = []
    for name, choice in barcodes.items():
        for tag_id, tag in enumerate(TAGS + ["unresolved"]):
            ix = choice == (tag_id if tag_id < len(TAGS) else -1)
            a = ix & qc
            tags.append(
                {
                    "run": run,
                    "scheme": name,
                    "tag": tag,
                    "declared": tag in TAGS[:4],
                    "cells": int(ix.sum()),
                    "passed": int(a.sum()),
                    "tumor": int((a & (labels == "tumor")).sum()),
                    "myeloid": int((a & (labels == "myeloid")).sum()),
                    "total_hto": adt[a].sum(),
                    "total_rna": numbers[a].sum(),
                }
            )
            if tag_id < 4:
                rules.append((name, tag, a))
        rules.append((name, "declared", (choice >= 0) & (choice < 4) & qc))
    rows = []
    data = signals[GENES].copy()
    data["three_wound"] = data[["Acp5", "Egln3", "Fam20c"]].sum(1)
    for name, tag, use in rules:
        groups = CLASSES if tag in ("pooled", "declared") else ["tumor", "myeloid"]
        for group in ["all", *groups, "exclusive"]:
            j = use if group == "all" else use & (pure if group == "exclusive" else labels == group)
            size = int(j.sum())
            total = int(numbers[j].sum())
            gene = data.loc[j].sum(axis=0).astype(int)
            positive = (data.loc[j] > 0).sum(0)
            rows.append(
                pd.DataFrame(
                    {
                        "run": run,
                        "scheme": name,
                        "tag": tag,
                        "group": group,
                        "gene": data.columns,
                        "cells": size,
                        "total": total,
                        "count": gene.values,
                        "detected": positive.values,
                        "cpm": div(gene.values, total, 1e6),
                        "pct": div(positive.values, size, 100),
                    }
                )
            )
    frame = pd.concat(rows, ignore_index=True)
    n = {
        "run": run,
        "cells": len(numbers),
        "cells_qc": qc.sum(),
        "genes": x.shape[1],
        "rna": numbers.sum(),
        "tags": adt.sum(),
        "cells_mt10": liberal.sum(),
        "dominant": int(((barcodes["dominant"] >= 0) & qc).sum()),
        "median_genes": float(np.median(ngenes[qc])),
        "median_tag": float(np.median(adt[qc].sum(1))),
    }
    return frame, pd.DataFrame(tags), n


def main():
    sources, inventory = public_files.fetch(readj(PIN))
    files = {p.name: p for p in sources}
    meta = public_files.samples(files["GSE306115_family.soft.gz"])
    require(len(meta) == 4, "Libraries")
    for i in range(4):
        part = meta["GSM" + str(9193473 + i)]
        require(
            "Yummer 1.7 melanoma cells" in part
            and "20% CD45-" in part
            and "80% CD45+" in part
            and "HTO: Isotype, anti-PD1, anti-MIF, anti-PD1-MIF)" in part
            and public_files.field(part, "title")
            == ("Long Tx-Group 1" if i < 2 else "Short Tx-Group 2") + (", HTO" if i % 2 else ", GEX"),
            "Study design",
        )
    h = pd.read_csv(files["GSE306115_feature_reference.csv.gz"])
    require(
        h.name.tolist() == TAGS and h.id.tolist() == ["Hash-tag" + str(i) for i in range(1, 6)], "Key"
    )
    a, b, n = zip(*(analyze(run, files) for run in LABELS), strict=True)
    x = pd.concat(a, ignore_index=True)
    calls_ = pd.concat(b, ignore_index=True)
    print(pd.DataFrame(n).to_string(index=False))
    print(calls_.query("scheme=='dominant'").to_string(index=False))
    print(
        x[
            (x.scheme == "main")
            & x.gene.isin(TARGETS + ["Cdc42ep4", "three_wound", "Ccr2"])
            & x.group.isin(["tumor", "myeloid", "exclusive"])
        ]
        .round(2)
        .to_string(index=False)
    )
    primary = x.query("scheme=='main' and group=='tumor' and gene=='Rhoq'")
    require(len(primary) == 2, "Missing run")
    passed = primary.cells.ge(20) & primary["count"].ge(10) & primary.detected.ge(5)
    finish(
        "multiplex",
        [
            tab("multiplex_runs", pd.DataFrame(n)),
            tab("multiplex_tags", calls_),
            tab("multiplex_rates", x),
        ],
        [Path(__file__), Path(public_files.__file__), PLAN, PIN, BANK],
        sources,
        public_sources=inventory,
        success=bool(passed.all()),
        scope="Independent enriched mixed samples with no mouse response keys. Four declared tag identities. The extra index is excluded from declared-tag summaries.",
    )


if __name__ == "__main__":
    main()
