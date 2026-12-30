"""Independent YUMMER1.7 stimulation experiment and matched panel contrasts."""

from __future__ import annotations

import gzip
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, sha, tsv

from ..core import private
from .base import BASE, GATES, HERE, READOUTS, SAMPLES, WORK, finish, load_cells, matrix
from .location import EXTRA, guarded

SITE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE206nnn/GSE206443/"
FILES = {
    "soft/GSE206443_family.soft.gz": "97b33a88a6abf008531c8681e3dae5f3ddfbdd1b39a767f7ec9cef5fcdd40df9",
    "suppl/GSE206443_est_counts.txt.gz": "d42910b0132cc2c19d6bd6fa1daba07e57b15c71aebee99dfdddca9990d6e753",
}
ARMS = ["NS", "IFNb", "IFNg"]


def fetch():
    output = private(WORK / "public")
    paths = []
    for suffix, digest in FILES.items():
        p = output / Path(suffix).name
        if not p.exists():
            t = p.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "25",
                    "--max-time",
                    "120",
                    "--max-filesize",
                    "4000000",
                    SITE + suffix,
                    "-o",
                    str(t),
                ],
                check=True,
            )
            require(sha(t) == digest, "Updated comparison dataset, review it first")
            t.replace(p)
        require(sha(p) == digest, "Comparison dataset changed")
        paths.append(p)
    return paths


def read(soft, counts):
    with gzip.open(soft, "rt") as f:
        source = f.read()
    order = [f"YUMMER1.7_{k}_rep{i}" for k in ARMS for i in (1, 2, 3)]
    meta = []
    for entry in source.split("^SAMPLE = ")[1:]:
        title = re.search(r"!Sample_title = (.+)", entry)[1]
        if title.startswith("YUMMER"):
            arm = title.split("_")[1]
            condition = arm if arm != "NS" else "no stimulation"
            require(
                "!Sample_characteristics_ch1 = treatment: " + condition + "\n" in entry
                and "!Sample_characteristics_ch1 = cell line: YUMMER1.7\n" in entry
                and "for 48h" in entry
                and "estimated counts" in entry,
                "Incorrect public comparator",
            )
            meta.append({"sample": title, "accession": entry.splitlines()[0], "group": arm})
    require(sorted(m["sample"] for m in meta) == sorted(order), "Unexpected experiment")
    a = pd.read_csv(counts, sep="\t", index_col=0, keep_default_na=False)
    require(
        len(a.columns) == 70
        and len(a) > 10000
        and a.columns.is_unique
        and sorted(c for c in a.columns if c.startswith("YUMMER")) == sorted(order),
        "Unexpected library count",
    )
    a = a.loc[:, order].astype(float)
    require(np.isfinite(a.values).all() and a.values.min() >= 0, "Invalid counts")
    total = a.sum()
    a = a.loc[~a.index.duplicated(keep=False)]
    positive = a[(a > 0).all(axis=1)]
    norm = positive.div(np.exp(np.log(positive).mean(axis=1)), axis=0).median()
    require(len(positive) > 2000 and (norm > 0).all(), "Insufficient size-factor genes")
    design = pd.DataFrame(meta).set_index("sample").loc[order]
    design["library"] = total
    design["size_factor"] = norm
    return a, design


def medians(a):
    return np.median(np.asarray(a).reshape(-1, 3, 3), axis=2)


def summary(panel, cpm, scaled, targets):
    out = []
    for name, names in targets.items():
        shared = [k for k in names if k in panel.index]
        if not shared:
            continue
        row = {"marker": name, "requested": len(names), "measured": len(shared)}
        for kind, a in [("rate", panel), ("cpm", cpm), ("scaled", scaled)]:
            y = a.loc[shared].sum().to_numpy().reshape(3, 3)
            meds = np.median(y, axis=1)
            for j, k in enumerate(ARMS):
                row[k + "_" + kind] = meds[j]
                if kind == "rate":
                    row[k + "_min"] = np.min(y[j])
                    row[k + "_max"] = np.max(y[j])
                    row[k + "_higher"] = int((y[j][:, None] > y[0]).sum())
                if j:
                    row[k + "_" + kind + "_fold"] = meds[j] / meds[0] if meds[0] else None
        out.append(row)
    return pd.DataFrame(out)


def pools():
    sources = []
    out = {}
    for side, name in zip(("S", "R"), SAMPLES, strict=True):
        c = load_cells(name)
        x, obs, g = matrix(name)
        ref, paths = guarded(name, c)
        require(c.cell_id.equals(obs.cell_id), "Cell mismatch")
        sources.extend([WORK / name / "cells.json", *paths])
        for k, u in {
            "tumor": c.region.to_numpy() & (c.group.to_numpy() == "tumor"),
            "guard": ref == "tumor",
            "concordant": (ref == "tumor") & (c.group.to_numpy() == "tumor"),
            "myeloid": c.region.to_numpy() & (c.group.to_numpy() == "myeloid"),
        }.items():
            count = np.asarray(x[u].sum(axis=0)).ravel()
            out[side + "_" + k] = pd.Series(count, index=g)
    return pd.DataFrame(out), sources


def sets(cpm, counts, exclude):
    values = cpm.to_numpy().reshape(-1, 3, 3)
    med = medians(cpm)
    rows = []
    names = []
    for cutoff in [1.5, 2, 3]:
        higher = (
            (med[:, 1:] >= 10)
            & (med[:, 1:] >= cutoff * med[:, 0, None])
            & (values[:, 1:].min(axis=2) > values[:, 0].max(axis=1)[:, None])
        )
        for key, hit in {
            "shared": higher.all(axis=1),
            "beta": higher[:, 0] & ~higher[:, 1],
            "gamma": higher[:, 1] & ~higher[:, 0],
        }.items():
            usable = hit & ~cpm.index.isin(exclude)
            genes = cpm.index[usable]
            for gene in genes:
                names.append({"cutoff": cutoff, "list": key, "gene": gene})
            for group in ["tumor", "guard", "concordant", "myeloid"]:
                sr = counts[["S_" + group, "R_" + group]]
                total = sr.sum()
                keep = sr.loc[genes].min(axis=1) >= 20
                good = sr.loc[genes[keep]]
                rates = 1e4 * good / total
                dif = np.log2(rates.iloc[:, 1] / rates.iloc[:, 0])
                if len(dif):
                    rows.append(
                        {
                            "cutoff": cutoff,
                            "program": key,
                            "group": group,
                            "panel": int(hit.sum()),
                            "fresh": len(genes),
                            "support": len(dif),
                            "higher": int((dif > 0).sum()),
                            "median": dif.median(),
                            "q25": dif.quantile(0.25),
                            "q75": dif.quantile(0.75),
                            "s": rates.iloc[:, 0].sum(),
                            "r": rates.iloc[:, 1].sum(),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(names)


def run():
    soft, book = fetch()
    a, labels = read(soft, book)
    counts, inputs = pools()
    shared = counts.index.intersection(a.index)
    require(len(shared) > 4400 and "Igf2bp1" in shared, "Exact mouse symbol overlap")
    raw = a.loc[shared]
    labels["common"] = raw.sum()
    panel = raw * 1e4 / labels.common
    cpm = raw * 1e6 / labels.library
    scaled = raw / labels.size_factor
    targets = {**READOUTS, **{k: [k] for k in EXTRA}}
    exclude = {k for v in targets.values() for k in v} | {
        k for v in GATES.values() for k in v["genes"].split()
    }
    effects = summary(panel, cpm, scaled, targets)
    signatures, membership = sets(cpm, counts, exclude)
    tab = raw.join(counts.loc[shared])
    tab.index.name = "gene"
    files = []
    for name, table in {
        "stimulation": effects,
        "stim_sets": signatures,
        "stim_members": membership,
        "stim_values": tab.reset_index(),
        "stim_samples": labels.reset_index(),
    }.items():
        p = BASE / (name + ".tsv")
        tsv(table, p)
        files.append(p)
    print("Panel intersection", len(shared), "library sizes", labels.library.to_list())
    print(
        effects.query(
            "marker in ['IFN','Igf2bp1','division','synthesis','Ccl2','Ccl7','Axl','Ngf','Cd274','processing','chemo_T','Mki67','glycolysis_hypoxia','Stat1','Ptgs2']"
        )[
            [
                "marker",
                "measured",
                "NS_rate",
                "IFNb_rate",
                "IFNg_rate",
                "IFNb_higher",
                "IFNg_higher",
                "IFNb_scaled_fold",
                "IFNg_scaled_fold",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(signatures.query("cutoff==2").round(3).to_string(index=False))
    finish(
        WORK / "stimulation.json",
        files,
        [
            *inputs,
            Path(__file__),
            HERE / "base.py",
            HERE / "plan.json",
            HERE / "discovery.json",
            HERE / "challenge.json",
            HERE / "location.py",
            soft,
            book,
        ],
        url=SITE,
        n_common=len(shared),
        accession="GSE206443",
    )


if __name__ == "__main__":
    run()
