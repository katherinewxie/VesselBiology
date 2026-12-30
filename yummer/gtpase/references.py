"""Pinned public tables and tissue-specific reference signatures. No private requests."""

from __future__ import annotations

import gzip
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from arborst.common import require, sha

from .base import HERE, PANEL, TARGETS, WORK, before, finish, loadtab, tab

BOOKS = {"P5": "GSE136996_P5_RNAseq.xlsx", "P16": "GSE215133_P16_RPKM_Table_01MMR.xlsx"}
CULTURE = "jitc-13-5-s003.csv"
EC = "GSE319704_est_counts_genes_kallisto.txt.gz"
BASE = WORK / "public"
PIN = {
    "GSE136996_P5_RNAseq.xlsx": "f6dd6acf334c14e7a8cda3f36a304de4d0b6d9205b59beed1b62fc46101aca0a",
    "GSE136996_family.soft.gz": "4fb2017387b931f5b5c1097a534d5b7150692df354c4636db7a0a47e925fc5c5",
    "GSE215133_P16_RPKM_Table_01MMR.xlsx": "5140d93c0cc77ae0da20b3d4a222721cef6df7a1da0e2fd62acec4f0e7f5691f",
    "GSE215133_family.soft.gz": "75eff02a6ae6226a7db84d012df5a66e72298db7188f85f79111366038f7ecb0",
    "GSE319704_est_counts_genes_kallisto.txt.gz": "b267a2d1b3e703329b8e456f19287a0c718a787f89814bfde7ce59a114b0db57",
    "GSE319704_family.soft.gz": "22abfe40a5c6099fd050f9f7be4720a4edbc91826575bfa8571cfdfb49e5d7e7",
    "jitc-13-5-s003.csv": "5cf6782bf345bb16e6e9ed4cdb46c968e193a5d008a5876bc5437f2e678162a6",
}
LABELS = ["DP", "DS", "DF"]


def fetch():
    BASE.mkdir(exist_ok=True)
    urls = {}
    for name, pin in PIN.items():
        acc = name.split("_")[0]
        sub = "soft" if "soft" in name else "suppl"
        url = (
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC12083385.1/"
            if name == CULTURE
            else f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/{sub}/"
        ) + name
        path = BASE / name
        if not path.exists():
            tmp = path.with_suffix(f".{os.getpid()}.part")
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
                    "30000000",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            require(sha(tmp) == pin, "Changed external table")
            tmp.replace(path)
        require(sha(path) == pin, "Re-check external table")
        urls[url] = pin
    return urls


def book(path, age):
    with ZipFile(path) as z:
        strings = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = []
        for _, e in ET.iterparse(z.open("xl/worksheets/sheet1.xml"), events=["end"]):
            if not e.tag.endswith("}row"):
                continue
            record = {}
            for c in e.findall("{*}c"):
                v = c.findtext("{*}v")
                if v is not None:
                    record[re.sub("[0-9]+$", "", c.get("r"))] = (
                        strings[int(v)] if c.get("t") == "s" else v
                    )
            if record:
                rows.append(record)
            e.clear()
    labels = rows[0]
    raw = pd.DataFrame(rows[1:]).rename(columns=labels)
    idx = "gene short name" if age == "P5" else "Gene symbol"
    t = raw.set_index(idx).loc[lambda s: ~s.index.duplicated(keep=False) & s.index.notna()]
    names = {
        f"{k}_{n}" if age == "P5" else f"P16_{k}_Rep{n}": f"{age}_{k}{n}" for k in LABELS for n in (1, 2)
    }
    f = t[list(names)].rename(columns=names).astype(float)
    require(
        set(TARGETS) <= set(f.index)
        and f.shape[0] > 10000
        and np.isfinite(f.to_numpy()).all()
        and f.min().min() >= 0,
        "Malformed source expression",
    )
    with gzip.open(BASE / (path.name.split("_")[0] + "_family.soft.gz"), "rt") as stream:
        soft = stream.read()
    require("Dermal" in soft and "FACS" in soft and age in soft, "Age or assay disagreement")
    return f


def signatures(common):
    data = pd.concat([book(BASE / f, k) for k, f in BOOKS.items()], axis=1, join="inner")
    data.index.name = "gene"
    labels = []
    ok = (
        data.index.isin(common)
        & ~data.index.str.startswith(
            (
                "mt-",
                "Rp",
                "Gm",
                "Hsp",
                "Hist",
                "Cdc42",
                "Rho",
                "Rac",
                "Pak",
                "Arhgap",
                "Arhgef",
                "Ifi",
                "H2-",
            )
        )
        & ~data.index.isin(TARGETS)
    )
    for label in LABELS:
        scores = []
        mins = []
        for age in BOOKS:
            means = {k: data[[age + "_" + k + "1", age + "_" + k + "2"]].mean(axis=1) for k in LABELS}
            main = means.pop(label)
            other = pd.DataFrame(means).max(axis=1)
            scores.append(np.log2((main + 1) / (other + 1)))
            mins.append(main)
        score = pd.DataFrame(scores).min()
        low = pd.DataFrame(mins).min()
        chosen = (
            score[ok & (low >= 5) & (score > 0.75)].sort_values(ascending=False, kind="stable").head(24)
        )
        print(label, len(chosen), " ".join(chosen.index))
        for gene, v in chosen.items():
            labels.append({"class_name": label, "gene": gene, "score": v, "min_expression": low[gene]})
    return data, pd.DataFrame(labels)


def ec_table():
    with gzip.open(BASE / "GSE319704_family.soft.gz", "rt") as stream:
        soft = stream.read()
    titles = re.findall(
        r"!Sample_title = Endothelial cells from YUMMER1.7 mouse tumor (\w+) region \(mouse (\d)\)", soft
    )
    require(
        titles
        == [
            ("core", "1"),
            ("peripheral", "1"),
            ("peripheral", "2"),
            ("core", "3"),
            ("peripheral", "3"),
            ("core", "4"),
            ("peripheral", "4"),
        ],
        "EC pairing",
    )
    a = pd.read_csv(BASE / EC, sep="\t", index_col=0, keep_default_na=False)
    require(
        list(a) == ["MH001", "MH002", "MH004", "MH005", "MH006", "MH007", "MH008"]
        and list(a) == re.findall(r"!Sample_description = Library name: (MH\d+)", soft)
        and np.isfinite(a.to_numpy()).all()
        and a.min().min() >= 0,
        "Public EC groups",
    )
    b = a[~a.index.duplicated(keep=False)]
    rows = []
    for (site, mouse), col in zip(titles, a.columns, strict=True):
        total = a[col].sum()
        for gene in b.index.intersection(PANEL):
            rows.append(
                {
                    "gene": gene,
                    "sample": col,
                    "mouse": mouse,
                    "site": site,
                    "total": total,
                    "count": b.at[gene, col],
                    "cpm": 1e6 * b.at[gene, col] / total,
                }
            )
    return pd.DataFrame(rows)


def main():
    urls = fetch()
    p = before("skin_intake")
    f = loadtab("skin_features")
    a, markers = signatures(f.gene[f.common])
    ref = a.loc[a.index.isin(set(markers.gene) | set(PANEL))]
    ec = ec_table()
    print(a.loc[TARGETS].round(2).to_string())
    print(ec[ec.gene.isin(TARGETS)].pivot(index="gene", columns="sample", values="cpm").round(1))
    files = [
        tab("sorted_skin", ref.reset_index()),
        tab("sorted_signatures", markers),
        tab("sorted_ec", ec),
    ]
    finish(
        "references",
        files,
        [p, Path(__file__), HERE / "followup.json"],
        [BASE / f for f in PIN],
        public_urls=urls,
        shared_ages=len(a),
        selected=len(markers),
    )


if __name__ == "__main__":
    main()
