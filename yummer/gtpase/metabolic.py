"""Can the GTPase difference seen within YUMMER cells transfer to Braf melanoma?"""

import gzip
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits

from arborst.common import readj, require, sha
from yummer.gtpase import panel_map
from yummer.gtpase import public_files as public
from yummer.gtpase.base import HERE, WORK, before, bh, finish, loadtab, tab
from yummer.response.base import MODULES

HOME = Path(__file__).resolve().parent
PLAN = HOME / "metabolic_plan.json"
SOURCES = HOME / "metabolic_sources.json"
MET = "glycolysis"
SYN = "synthesis"
GAP = "Rhoj minus Cdc42"
FEATURES = readj(PLAN)["genes"]
TARGETS = FEATURES["targets"]
OUTCOMES = TARGETS + FEATURES[MET] + FEATURES[SYN]
MATRIX = "GSE279468_transplanted_normalized_counts_040325.mtx.gz"
STUDY = "GSE279468"
DISCOVERY = "GSE208205"
SPATIAL = "Xenium"
MAIN = "main"
MIN_CELLS = 200


def obtain(name, url, limit, digest=None):
    p = public.DIRECTORY / name
    require(p.name == name and url.startswith("https://"), "Public file")
    if not p.exists():
        temp = p.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "600",
                "--max-filesize",
                str(limit),
                url,
                "-o",
                str(temp),
            ],
            check=True,
        )
        require(digest is None or sha(temp) == digest, "Check new input " + name)
        temp.replace(p)
    require(
        p.stat().st_size <= limit and (digest is None or sha(p) == digest), "Public file changed " + name
    )
    return p


def inputs():
    """Match every named primary and transplant including tumors absent from this subset."""
    source = readj(SOURCES)
    pins = source["files"].copy()
    digest = pins.pop(MATRIX)
    paths, _ = public.fetch(pins)
    matrix = obtain(MATRIX, public.url_for(MATRIX), 300000000, digest)
    uri = source["source"]
    require(
        uri.startswith("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=sra&id="),
        "Expected SRA URL",
    )
    sra = obtain("GSE279468_SRA.xml", uri, 10000000)
    samples = public.samples(public.DIRECTORY / "GSE279468_family.soft.gz")
    tumors = {
        gsm: part
        for gsm, part in samples.items()
        if public.field(part, "source_name_ch1").lower() == "tumor"
    }
    meta = {}
    for a in ET.parse(sra).getroot():
        title = a.findtext("EXPERIMENT/TITLE") or ""
        gsm = title.split(":")[0]
        if gsm not in tumors:
            continue
        part = tumors[gsm]
        exp = a.find("EXPERIMENT").get("accession")
        require(gsm not in meta and exp in part and re.fullmatch("SRX[0-9]+", exp), "SRA experiment")
        runs = a.findall(".//RUN")
        require(len(runs) > 0, "No sequencing runs")
        names = set()
        for run in runs:
            original = {
                f.get("filename").split("_")[0].upper()
                for f in run.iter("SRAFile")
                if f.get("filename", "").endswith(".fastq.gz")
            }
            require(len(original) == 1, "Multiple sample IDs in a sequencing run")
            names.update(original)
        (code,) = names
        require(re.fullmatch("S[0-9]+", code), "Unrecognized sample ID")
        meta[gsm] = {"sample": code, "experiment": exp, "runs": sorted(j.get("accession") for j in runs)}
    require(
        len(samples) == 53 and len(tumors) == len(meta) == 17 and meta == source["mapping"],
        "GEO and original library names disagree",
    )
    frame = []
    for gsm, item in meta.items():
        title = public.field(tumors[gsm], "title")
        frame.append(
            {
                "source": STUDY,
                "sample": item["sample"],
                "gsm": gsm,
                "experiment": item["experiment"],
                "lanes": len(item["runs"]),
                "title": title,
                "kind": "transplant" if "transplanted" in title.lower() else "primary",
            }
        )
    frame = pd.DataFrame(frame).sort_values("gsm").reset_index(drop=True)
    require(
        frame["sample"].is_unique
        and frame.kind.value_counts().to_dict() == {"primary": 11, "transplant": 6},
        "Study arms",
    )
    return frame, [*paths, matrix, sra]


def read_matrix(*, full=False):
    """Keep the authors' processed expression. No reverse engineering of raw counts."""
    root = public.DIRECTORY
    stem = "GSE279468_transplanted_"
    samples = pd.read_csv(root / (stem + "barcodes_040325.tsv.gz"), sep="\t", header=None)[0]
    genes = pd.Index(
        pd.read_csv(
            root / (stem + "features_040325.tsv.gz"), sep="\t", header=None, keep_default_na=False
        )[0]
    )
    require(
        genes.is_unique and samples.is_unique and samples.str.fullmatch(r"S\d+_[ACGT]+-\d+").all(),
        "Barcode and symbol alignment",
    )
    require(
        set(MODULES[MET + "_hypoxia"]) - set(genes) == {"Ldha"}
        and set(MODULES[MET + "_hypoxia"]) == {*FEATURES[MET], "Ldha"}
        and MODULES[SYN] == FEATURES[SYN],
        "Shared gene sets",
    )
    names = list(dict.fromkeys([*OUTCOMES, *FEATURES["lineage"], *FEATURES["competing"]]))
    cols = genes.get_indexer(names)
    require((cols >= 0).all(), "Missing required gene")
    with threadpool_limits(limits=2), gzip.open(root / MATRIX, "rb") as stream:
        counts = mmread(stream, spmatrix=True).T.tocsr()
    require(
        counts.shape == (len(samples), len(genes)) == (32611, 17733)
        and counts.nnz == 69623297
        and np.isfinite(counts.data).all()
        and counts.data.min() > 0,
        "Unexpected state matrix",
    )
    x = pd.DataFrame(counts[:, cols].toarray(), columns=names)
    x["sample"] = samples.str.split("_").str[0]
    x["detected"] = counts.getnnz(axis=1)
    return (x, counts, genes) if full else x


def subtract_mean(y, bins):
    n = np.bincount(bins)
    return y - np.bincount(bins, weights=y)[bins] / n[bins]


def correlation(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-12 else np.nan


def summarize(x, scenario=MAIN):
    """Midrank across cells, then center within bins of other detected genes."""
    genes = [g for g in OUTCOMES if g in x]
    omitted = scenario.removeprefix("omit_") if scenario.startswith("omit_") else None
    met = [k for k in FEATURES[MET] if k != omitted]
    require(
        set(OUTCOMES) - set(genes) in (set(), {"Rhoq"}) and len(met) == 7 - (omitted is not None),
        "Target coverage",
    )
    if scenario == "lineage":
        keep = x[FEATURES["lineage"]].gt(0).any(axis=1) & x[FEATURES["competing"]].gt(0).sum(axis=1).lt(
            2
        )
        x = x.loc[keep]
    size = len(x)
    if not size:
        return {"n": 0, "occupied": 0, "estimable": 0}
    matrix = x[genes].to_numpy(dtype=float)
    positive = matrix > 0
    bg = x["detected"].to_numpy() - positive.sum(axis=1)
    require((bg >= 0).all() and np.isfinite(matrix).all() and matrix.min() >= 0, "Background detection")
    bins = (
        np.zeros(size, dtype=int)
        if scenario == "unadjusted"
        else np.floor(20 * (rankdata(bg) - 0.5) / size).astype(int)
    )
    ranks = pd.DataFrame(
        rankdata(positive if scenario == "binary" else matrix, axis=0) / size, columns=genes
    )
    ranks[MET] = ranks[met].mean(axis=1)
    ranks[SYN] = ranks[FEATURES[SYN]].mean(axis=1)
    scores = {k: subtract_mean(ranks[k].to_numpy(), bins) for k in [*TARGETS, MET, SYN] if k in ranks}
    if scenario == "adjust_synthesis":
        cycle = scores[SYN]
        if cycle @ cycle > 1e-12:
            scores = {
                k: y - cycle * ((y @ cycle) / (cycle @ cycle)) if k != SYN else y
                for k, y in scores.items()
            }
    row = {
        "n": size,
        "occupied": len(np.unique(bins)),
        "estimable": int((np.bincount(bins)[bins] > 1).sum()),
    }
    for k in TARGETS:
        if k not in scores:
            continue
        row[k + "_positive"] = int((x[k] > 0).sum())
        for panel in (MET, SYN):
            if scenario == "adjust_synthesis" and panel == SYN:
                continue
            row[k + "_" + panel] = correlation(scores[k], scores[panel])
    row["gap"] = row["Rhoj_" + MET] - row["Cdc42_" + MET]
    return row


def per_library():
    frame, files = inputs()
    all_cells = read_matrix()
    counts = all_cells.groupby("sample").size()
    require(
        len(counts) == 15 and set(frame["sample"]) - set(counts.index) == {"S96", "S98"},
        "Treatment history",
    )
    frame["cells"] = frame["sample"].map(counts).fillna(0).astype(int)
    rows = []
    for r in frame.itertuples():
        if not r.cells:
            continue
        x = all_cells[all_cells["sample"].eq(r.sample)]
        cases = [
            MAIN,
            "unadjusted",
            "binary",
            "adjust_synthesis",
            "lineage",
            *["omit_" + k for k in FEATURES[MET]],
        ]
        for scenario in cases:
            vals = summarize(x, scenario)
            rows.append(
                {"source": STUDY, "sample": r.sample, "kind": r.kind, "scenario": scenario, **vals}
            )
    return frame, rows, files


def discovery_samples():
    """The reference and sections contribute no observations to the sign test."""
    rows = []
    deps = []
    original = loadtab("melanoma_context")
    for i in range(6):
        p = before(f"melanoma_{i}", True)
        deps.append(p)
        record = readj(p)
        sample = record["sample"]
        with np.load(WORK / f"melanoma_{i}.npz") as data:
            target = data["label"] == "tumor"
            columns = pd.Index(data["genes"]).get_indexer(OUTCOMES)
            require((columns >= 0).all(), "Public shared metabolic panel")
            x = pd.DataFrame(
                data["values"][target][:, columns] / data["lib"][target, None], columns=OUTCOMES
            )
            x["detected"] = data["detected"][target]
        rows.append(
            {
                "source": DISCOVERY,
                "sample": sample,
                "kind": record["arm"],
                "scenario": MAIN,
                **summarize(x),
            }
        )
    for side in "SR":
        deps.append(before("native_" + side, True))
        c, g, _z, x, genes = panel_map.read(side)
        mask = (c.region & c.group.eq("tumor")).to_numpy()
        active = [k for k in OUTCOMES if k in g]
        require(set(OUTCOMES) - set(active) == {"Rhoq"}, "Spatial measurement")
        y = x[mask].tocsr()
        y.eliminate_zeros()
        a = pd.DataFrame(
            y[:, genes.get_indexer(active)].toarray() / c.depth.to_numpy()[mask, None], columns=active
        )
        a["detected"] = y.getnnz(axis=1)
        rows.append(
            {"source": SPATIAL, "sample": side, "kind": "section", "scenario": MAIN, **summarize(a)}
        )
    for row in rows:
        old = original[original["sample"] == row["sample"]]
        require(len(old) > 0 and old.cells.eq(row["n"]).all(), "Discovery sample size")
        for key in old.anchor.unique():
            require(
                old[old.anchor == key].detected_x.eq(row[key + "_positive"]).all(),
                "Discovery detection count",
            )
    return rows, deps


def exact(y):
    """Two-sided sign flips of library effects. Exclude zero differences only from the sign test."""
    y = np.asarray(y, dtype=float)
    require(1 < len(y) <= 11 and np.isfinite(y).all(), "Library tests")
    nonzero = y[y != 0]
    n = len(nonzero)
    observed = abs(y.sum())
    reference = np.abs(np.array(list(product([-1, 1], repeat=len(y)))) @ y)
    tail = int((reference >= observed - 1e-12).sum())
    return {
        "p": tail / len(reference),
        "tail": tail,
        "assignments": len(reference),
        "sign_p": binomtest(int((nonzero < 0).sum()), n).pvalue if n else 1,
    }


def evaluate(rows):
    df = pd.DataFrame(rows)
    df["eligible"] = (df.source == STUDY) & (df.kind == "primary") & (df.n >= MIN_CELLS)
    results = []
    for scenario, q in df[df.eligible].groupby("scenario", sort=False):
        pairs = [(GAP, MET, "gap")]
        if scenario == MAIN:
            pairs.extend((g, p, g + "_" + p) for p in (MET, SYN) for g in TARGETS)
        for anchor, panel, key in pairs:
            ok = np.isfinite(q[key])
            y = q.loc[ok, key].to_numpy()
            if not len(y):
                continue
            family = ("primary" if key == "gap" else "secondary") if scenario == MAIN else "sensitivity"
            leave = (y.sum() - y) / (len(y) - 1) if len(y) > 1 else np.array([np.nan])
            rec = {
                "family": family,
                "scenario": scenario,
                "anchor": anchor,
                "panel": panel,
                "n": len(y),
                "cells": int(q.loc[ok, "n"].sum()),
                "negative": int((y < 0).sum()),
                "positive": int((y > 0).sum()),
                "mean": np.mean(y),
                "median": np.median(y),
                "low": np.min(y),
                "high": np.max(y),
                "loo_low": np.min(leave),
                "loo_high": np.max(leave),
            }
            if family != "sensitivity" and len(y) >= 6:
                rec.update(exact(y))
            results.append(rec)
    tests = pd.DataFrame(results)
    tests["q"] = np.nan
    secondary = tests.family.eq("secondary")
    require(
        secondary.sum() == 6 and tests.family.eq("primary").sum() == 1, "Required association estimates"
    )
    if "p" in tests:
        adjusted = bh(tests.loc[secondary, "p"].fillna(1.0))
        tests.loc[secondary, "q"] = np.where(tests.loc[secondary, "p"].notna(), adjusted, np.nan)
    primary = tests[tests.family == "primary"].iloc[0]
    omit = tests[tests.scenario.str.startswith("omit_")]
    success = bool(
        primary.n >= 6
        and primary["mean"] < 0
        and primary.get("p", 1) < 0.05
        and primary.loo_high < 0
        and len(omit) == 7
        and (omit["mean"] < 0).all()
    )
    return df, tests, success


def main():
    require(
        sha(PLAN) == "b9816a06abe94d6e03a6776cf0899efdc31790b93eed0be816d14f21e739b983",
        "Review transfer specification",
    )
    roles = before("roles")
    meta, rows, files = per_library()
    discovery, deps = discovery_samples()
    samples, tests, success = evaluate(rows + discovery)
    print("Reference and transfer", tests.round(5).to_string(index=False))
    outputs = [
        tab("metabolic_sources", meta),
        tab("metabolic_samples", samples),
        tab("metabolic_tests", tests),
    ]
    finish(
        "metabolic",
        outputs,
        [
            Path(__file__),
            SOURCES,
            PLAN,
            Path(public.__file__),
            Path(panel_map.__file__),
            HERE.parent / "response/plan.json",
            HERE.parent / "response/base.py",
            roles,
            *deps,
        ],
        files,
        transferred=success,
        units="Equal-weight primary Braf tumor libraries only. Post hoc cross-model RNA association. Shared tumor origins exclude transplants from inference.",
    )


if __name__ == "__main__":
    main()
