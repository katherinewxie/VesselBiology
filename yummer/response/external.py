"""A different mouse melanoma model under a documented BRAF inhibitor. No clinical data."""

import functools
import gzip
import operator
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv

from ..core import private
from ..tumor.matrices import M
from .base import BASE, HERE, READOUTS, SAMPLES, WORK, finish, ratio

ACCESSION = "GSE103725"
SITE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE103nnn/GSE103725/"
FILES = {
    "soft/GSE103725_family.soft.gz": "a2524aa8d4c8834a72e7d7646355314204dcaeb6c96969b48a515d655bdcf429",
    "suppl/GSE103725_Y1.7.FPKM.batch1.2.xlsx": "143e62e246036719226ecf10a70e9784160a375175a696675d8bd4668928ca59",
}
STAGES = {"vehicle": "Veh", "regression": "Reg-", "residual": "Res-", "progression": "Prog-"}
N = [4, 4, 5, 5]


def sources():
    dest = private(WORK / "public")
    found = []
    for file, digest in FILES.items():
        path = dest / Path(file).name
        if not path.exists():
            temp = path.with_suffix(".part")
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
                    "12000000",
                    SITE + file,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            require(sha(temp) == digest, "Review updated public data before using")
            temp.replace(path)
        require(sha(path) == digest, "Changed public file")
        found.append(path)
    return found


def table(f):
    with ZipFile(f) as z:
        shared = ["".join(i.itertext()) for i in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        (sheet,) = ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
        require(sheet.get("name") == "FPKM", "Source units changed")
        records = []
        for _, row in ET.iterparse(z.open("xl/worksheets/sheet1.xml"), events=["end"]):
            if not row.tag.endswith("}row"):
                continue
            raw = []
            for i, c in enumerate(row.findall("{*}c")):
                value = c.findtext("{*}v")
                require(c.get("r") == chr(ord("A") + i) + row.get("r"), "Missing workbook columns")
                raw.append(shared[int(value)] if c.get("t") == "s" else float(value))
            if raw:
                require(len(raw) == 26, "Source sample count")
                records.append(raw)
            row.clear()
        out = pd.DataFrame(records[1:], columns=records[0]).set_index("Gene")
        require(
            out.columns.is_unique and np.isfinite(out.values).all() and (out.values >= 0).all(),
            "FPKM cells",
        )
        return out.loc[~out.index.duplicated(keep=False)]


def headings(soft, columns):
    with gzip.open(soft, "rt") as f:
        text = f.read()
    require("!Series_pubmed_id = 28864476" in text and "C57BL/6" in text, "Mouse experiment changed")
    ids = re.findall(r"\^SAMPLE = (GSM\d+)", text)
    titles = re.findall(r"!Sample_title = (.+)", text)
    descriptions = re.findall(r"!Sample_description = (.+)", text)
    require(
        titles == list(columns) and len(titles) == len(ids) == len(descriptions) == 25,
        "Sample crosswalk",
    )
    stages = {}
    for stage, tag in STAGES.items():
        stages[stage] = [s for s in titles if re.fullmatch("Y1[.]7-" + tag + "[1-5]", s)]
    require(
        [len(q) for q in stages.values()] == N
        and functools.reduce(operator.iadd, stages.values(), []) == titles[:18],
        "First batch",
    )
    metadata = []
    for i, (key, title, desc) in enumerate(zip(ids, titles, descriptions, strict=True)):
        require(("batch 2" in desc) == (i >= 18), "Excluded batch changed")
        stage = next((k for k in stages if title in stages[k]), "excluded")
        require(
            "YUMM1.7 melanoma" in desc
            and {
                "regression": "regressing",
                "residual": "residual/cytostatic",
                "progression": "resistant",
                "vehicle": "pre BRAFi",
                "excluded": "batch 2",
            }[stage]
            in desc,
            "Changed stage",
        )
        metadata.append({"accession": key, "title": title, "stage": stage})
    return stages, pd.DataFrame(metadata)


def run():
    soft, book = sources()
    a = table(book)
    stages, labels = headings(soft, a.columns)
    panel = M / SAMPLES[0] / "receipt.json"
    common = pd.Index(readj(panel)["panel"]).intersection(a.index)
    require(len(common) > 4400 and "Igf2bp1" in common, "Low symbol overlap")
    tested = {**READOUTS, **{k: [k] for k in readj(HERE / "discovery.json")["genes"].split()}}
    rows = []
    comp = []
    for name, genes in tested.items():
        measured = [k for k in genes if k in common]
        if not measured:
            continue
        raw = a.loc[measured].sum()
        norm = raw * 10000 / a.loc[common].sum()
        local = {}
        source = {}
        for stage, cols in stages.items():
            local[stage] = norm[cols].to_numpy()
            source[stage] = raw[cols].to_numpy()
            for col in cols:
                rows.append(
                    {
                        "sample": col,
                        "stage": stage,
                        "marker": name,
                        "n_genes": len(measured),
                        "fpkm_sum": raw[col],
                        "panel_sum": a.loc[common, col].sum(),
                        "per10k": norm[col],
                    }
                )
        reg, prog = local["regression"], local["progression"]
        omissions = []
        for i in range(len(reg)):
            for j in range(len(prog)):
                omissions.append(np.median(np.delete(prog, j)) - np.median(np.delete(reg, i)))
        effect = {k: np.median(v) for k, v in local.items()}
        comp.append(
            dict(
                marker=name,
                requested=len(genes),
                measured=len(measured),
                **effect,
                regression_low=min(reg),
                regression_high=max(reg),
                progression_low=min(prog),
                progression_high=max(prog),
                pair_order=int((prog[:, None] > reg).sum()),
                tie=int((prog[:, None] == reg).sum()),
                omit_low=min(omissions),
                omit_high=max(omissions),
                ratio=ratio(effect["progression"], effect["regression"]).item(),
                raw_delta=np.median(source["progression"]) - np.median(source["regression"]),
            )
        )
    frames = {
        "external_samples": labels,
        "external_values": pd.DataFrame(rows),
        "external": pd.DataFrame(comp),
    }
    files = []
    for k, frame in frames.items():
        path = BASE / (k + ".tsv")
        files.append(path)
        tsv(frame, path)
    print("Shared unique gene names", len(common))
    print(
        frames["external"]
        .query(
            "marker in ['Igf2bp1','IFN','division','synthesis','Ccl2','Ccr2','Axl','CD8','Arg1','glycolysis_hypoxia','Ngf','Mki67','Vegfa','chemo_T','Ptgs2']"
        )
        .round(3)
        .to_string(index=False)
    )
    finish(
        WORK / "external.json",
        files,
        [
            Path(__file__),
            soft,
            book,
            HERE / "base.py",
            HERE / "plan.json",
            HERE / "discovery.json",
            panel,
        ],
        url=SITE,
        n_common=len(common),
        groups=N,
        samples=len(labels),
        accession=ACCESSION,
    )


if __name__ == "__main__":
    run()
