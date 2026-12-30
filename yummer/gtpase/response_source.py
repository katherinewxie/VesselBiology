"""Prepare two public whole-melanoma RNA series for the frozen response analysis.

From the repository root run
sbatch --parsable --job-name=g-response-source --account=XHX_LAB --mem=16G \
    --time=01:00:00 yummer/run.sbatch yummer.gtpase.launch response_source

Retain every deposited sample. No response contrasts are calculated here.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import atomic, require, sha

from .base import HERE, TARGETS, WORK, finish, tab
from .public_files import fetch, field, samples

PLAN = HERE / "response_plan.json"
LOCK = "3b0812fa2558178b5512b05a825133f29faa63375344136c42b3d50a9e037b90"
SOFT = "GSE255484_family.soft.gz"
COUNTS = "GSE255484_raw_counts.txt.gz"
RPKM = "GSE255484_rpkm_expr.csv.gz"
ARRAY = "GSE172239_series_matrix.txt.gz"
ANNOT = "GPL1261.annot.gz"
PINS = {
    SOFT: "c8abdb12adb1fc2a747c7d397823202a6a351e1f1b0bc5452db7fa2479291247",
    COUNTS: "bbf13b424bc0536eb33af44c068ce903dacdfbda3a7609f221b47a344d2fae43",
    RPKM: "a149d128aeb837c49a6166d8eec995296e2fa694e3e9e584962dba8e8a9a6f33",
    ARRAY: "6486f7c2bafe529cc150fc2e9bbaabc40a1256da032972f3a715f67086cea5a0",
    ANNOT: "394c103cf4ca99500d06369e4fb2b9b9bffc2c10fd3cbeb0b0d64c51c3fc95f8",
}
URL = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL1nnn/GPL1261/annot/" + ANNOT
EXPECTED = {
    "M4": {"responder": 8, "nonresponder": 6, "stable": 6, "control": 5},
    "Study#2": {"responder": 17, "nonresponder": 14, "relapse": 3, "control": 17, "delay": 2},
    "Study#3": {"responder": 10, "nonresponder": 9, "relapse": 3, "stable": 3, "control": 12},
}


def validate_design(rows, blocks):
    """One title-derived unit, one GSM, one source file or column per tumor."""
    d = pd.DataFrame(rows)
    require(
        all(d[k].is_unique for k in ["unit", "gsm", "source_id"])
        and d.gsm.str.fullmatch(r"GSM\d+").all()
        and set(d.block) == set(blocks)
        and all(g.response.value_counts().to_dict() == EXPECTED[k] for k, g in d.groupby("block")),
        "Repeated units or response group mismatch",
    )
    return d


def m4_design(path):
    rows = []
    for gsm, s in samples(path).items():
        source_id = field(s, "description")
        title = re.fullmatch(
            r"tumor, (anti-CTLA-4|IgG2b), (responder|non-responder|stable|control), id (\d+)",
            field(s, "title"),
        )
        require(title, "Unknown B2905 treatment or designation")
        treatment, response, unit = title.groups()
        require(
            field(s, "geo_accession") == gsm
            and field(s, "source_name_ch1") == "B2905"
            and field(s, "organism_ch1") == "Mus musculus"
            and field(s, "library_strategy") == "RNA-Seq"
            and field(s, "platform_id") == "GPL13112"
            and "RSEM 1.2.22" in s
            and "mm10 with Gencode vM9 GTF" in s
            and f"!Sample_characteristics_ch1 = treatment: {treatment}\n" in s
            and (treatment == "IgG2b") == (response == "control")
            and re.fullmatch(rf"\d+_{unit}_EPG", source_id),
            "B2905 title, assay or library mismatch",
        )
        rows.append(
            {
                "series": "GSE255484",
                "gsm": gsm,
                "block": "M4",
                "response": response.replace("-", ""),
                "unit": unit,
                "treatment": treatment,
                "source_id": source_id,
                "cel_day": "",
            }
        )
    require({int(r["source_id"].split("_")[0]) for r in rows} == set(range(1, 26)), "M4 IDs")
    return validate_design(rows, ["M4"])


def m4_table(path, design, counts):
    """The two files use different column orders and either one or two underscores."""
    table = pd.read_csv(
        path,
        index_col=0,
        sep="\t" if counts else ",",
        keep_default_na=False,
        float_precision="round_trip",
    )
    if counts:
        require(table.columns.str.fullmatch(r"\d+_\d+__EPG").all(), "Unexpected RSEM headers")
        table.columns = table.columns.str.replace("__EPG", "_EPG", regex=False)
    require(
        table.index.name == ("gene_id" if counts else "GENE")
        and table.columns.is_unique
        and set(table.columns) == set(design.source_id),
        "B2905 sample linkage",
    )
    table = table[design.source_id].astype(np.float64)
    require(np.isfinite(table.values).all() and (table.values >= 0).all(), "Invalid M4 input")
    return table


def m4(files):
    design = m4_design(files[SOFT])
    raw = m4_table(files[COUNTS], design, True)
    rpkm = m4_table(files[RPKM], design, False)
    ids = raw.index.str.extract(r"^(ENSMUSG\d{11})\.\d+_(.+)$")
    require(
        len(raw) == 55450 and ids.notna().all().all() and ids[0].is_unique and len(rpkm) == 19522,
        "Expected versioned GENCODE vM9 identifiers",
    )
    # Divide by the sum over ALL RSEM rows before excluding ambiguous symbol mappings.
    total = raw.sum(axis=0)
    require((total > 0).all(), "Empty M4 library")
    raw.index = ids[1]
    unique = ~raw.index.duplicated(keep=False)
    matrix = np.log2(1.0 + raw[unique].div(total, axis=1) * 1e6)
    # The producer RPKM file includes date-like identifiers and duplicate labels.
    # Preserve missingness for any symbol without an exact one-to-one match.
    matched = rpkm[~rpkm.index.duplicated(keep=False)].reindex(matrix.index)
    valid = matched.notna().all(axis=1)
    require(
        len(matrix) == 55233 and valid.sum() == 18883 and matched.loc[~valid].isna().all().all(),
        "M4 one-to-one symbol mapping",
    )
    audit = {
        "input_features": len(raw),
        "unique_symbols": len(matrix),
        "omitted_rows": int((~unique).sum()),
        "rpkm_features": len(rpkm),
        "rpkm_matched": int(valid.sum()),
        "target_ensembl": dict(zip(ids.loc[ids[1].isin(TARGETS), 1], ids.loc[ids[1].isin(TARGETS), 0])),
        "target_rpkm": sorted(set(TARGETS) & set(matched.index[valid])),
        "scale": "log2(1 + CPM) using the sum of all deposited RSEM counts per sample. "
        "Keep only singleton GENCODE vM9 symbols. log2(1 + producer RPKM) uses exact "
        "singleton matches. Missing or ambiguous RPKM rows stay NaN.",
    }
    return design, matrix, np.log2(1.0 + matched), audit


def hgf_design(meta):
    g = meta["!Sample_geo_accession"][0]
    blocks, descriptions = meta["!Sample_description"]
    labels = {
        "Responders": "responder",
        "Non-responders": "nonresponder",
        "Relapse": "relapse",
        "Stabilization": "stable",
        "Growth Delay": "delay",
    }
    controls = {"Normal IgG 10 mg/kg": "IgG", "PBS 10ml/Kg": "PBS"}
    require(
        meta["!Series_geo_accession"] == [["GSE172239"]]
        and all(
            meta["!Sample_" + k] == [[v] * len(g)]
            for k, v in {
                "platform_id": "GPL1261",
                "organism_ch1": "Mus musculus",
                "source_name_ch1": "Subcutaneous tumor",
                "data_row_count": "45101",
            }.items()
        )
        and ["genotype: Hgftg;Cdk4R24C/R24C"] * len(g) in meta["!Sample_characteristics_ch1"]
        and all("Robust Multichip Average (RMA)" in v for v in meta["!Sample_data_processing"][0]),
        "Unexpected array series, animal model or normalization",
    )
    rows = []
    for gsm, title, block, desc, raw in zip(
        g,
        meta["!Sample_title"][0],
        blocks,
        descriptions,
        meta["!Sample_supplementary_file"][0],
        strict=True,
    ):
        m = re.fullmatch(r"(.+) \[(\d{6})\]", title)
        require(m and desc.replace(" in PBS", "") == title, "Array response designation")
        label, unit = m.groups()
        if label in controls:
            response, treatment = "control", controls[label]
        else:
            prefix, _, drug = label.partition(" to ")
            require(
                drug.replace("mousePD", "mouse PD").startswith(
                    "10mg/kg anti-mouse PD-L1 mIgG1 D265A (clone 80;"
                ),
                "Unexpected array treatment",
            )
            response, treatment = labels[prefix], "anti-PD-L1"
        source_id = Path(raw).name
        batch = {"Study#2": "RE740", "Study#3": "RE714"}[block]
        require(
            re.fullmatch(rf"{gsm}_{batch}_\d+_{unit}(?:_.*)?\.CEL\.gz", source_id),
            "Array sample ID or study block disagrees with CEL file name",
        )
        day = re.search(r"_day_(\d+)\.CEL\.gz$", source_id)
        require((day is not None) == (block == "Study#3"), "CEL day metadata")
        rows.append(
            {
                "series": "GSE172239",
                "gsm": gsm,
                "block": block,
                "response": response,
                "unit": unit,
                "treatment": treatment,
                "source_id": source_id,
                "cel_day": day[1] if day else "",
            }
        )
    return validate_design(rows, ["Study#2", "Study#3"])


def hgf(files):
    meta = defaultdict(list)
    with gzip.open(files[ARRAY], "rt") as handle:
        for line in handle:
            if line.strip() == "!series_matrix_table_begin":
                break
            if line.startswith(("!Sample_", "!Series_geo_accession")):
                key, *values = next(csv.reader([line], delimiter="\t"))
                meta[key].append(values)
        design = hgf_design(meta)
        rma = pd.read_csv(
            handle, sep="\t", index_col=0, nrows=45101, float_precision="round_trip"
        ).astype(np.float64)
    with gzip.open(files[ANNOT], "rt") as handle:
        header = []
        for line in handle:
            if line.strip() == "!platform_table_begin":
                break
            header.append(line.strip())
        require("!Annotation_platform = GPL1261" in header, "Platform mismatch")
        ann = pd.read_csv(
            handle,
            sep="\t",
            nrows=45101,
            usecols=["ID", "Gene symbol", "Gene ID"],
            quoting=csv.QUOTE_NONE,
            index_col="ID",
            keep_default_na=False,
            dtype=str,
        )
    require(
        len(ann) == len(rma) == 45101
        and rma.index.is_unique
        and ann.index.is_unique
        and set(ann.index) == set(rma.index)
        and rma.index.name == "ID_REF"
        and rma.columns.tolist() == design.gsm.tolist()
        and np.isfinite(rma.values).all(),
        "RMA matrix or GPL1261 probe mismatch",
    )
    ann = ann.loc[rma.index]
    symbols = ann["Gene symbol"].str.strip()
    keep = symbols.str.fullmatch(r"[^\s/]+") & ann["Gene ID"].str.isdigit()
    symbol = symbols[keep].rename("gene")
    require(
        ann.loc[keep, "Gene ID"].groupby(symbol).nunique().eq(1).all(),
        "Single symbols map to multiple Entrez genes",
    )
    matrix = rma.loc[keep].groupby(symbol, sort=True).median()
    require(len(symbol) == 38664 and len(matrix) == 20887, "Probe mapping changed")
    targets = symbol[symbol.isin(TARGETS)]
    probes = (
        rma.loc[targets.index]
        .rename_axis("probe")
        .reset_index()
        .melt(
            id_vars="probe",
            var_name="gsm",
            value_name="rma",
        )
    )
    probes["gene"] = probes.probe.map(targets)
    cols = ["series", "gsm", "block", "response"]
    probes = design[cols].merge(probes, on="gsm", validate="1:m")[cols + ["gene", "probe", "rma"]]
    require(len(probes) == len(targets) * len(design), "Incomplete probe table")
    audit = {
        "input_probes": len(ann),
        "mapped_probes": len(symbol),
        "unique_symbols": len(matrix),
        "no_symbol": int(symbols.eq("").sum()),
        "ambiguous": int((~keep & symbols.ne("")).sum()),
        "target_probes": targets.to_dict(),
        "scale": "Producer RMA. Use the median of all probes with a single GPL1261 symbol "
        "and Entrez ID per sample. CEL filenames encode day only for Study#3.",
    }
    return design, matrix, probes, audit


def save(name, design, matrix, rpkm=None):
    expected = design.source_id if name == "M4" else design.gsm
    require(
        matrix.index.is_unique and matrix.columns.tolist() == expected.tolist(),
        "Matrix order",
    )
    arrays = {
        "gsm": np.asarray(design.gsm, dtype=str),
        "genes": np.asarray(matrix.index, dtype=str),
        "matrix": matrix.to_numpy(dtype=np.float64).T.copy(),
    }
    require(np.isfinite(arrays["matrix"]).all(), "Non-finite bulk RNA values")
    if rpkm is not None:
        require(rpkm.index.equals(matrix.index) and rpkm.columns.equals(matrix.columns), "RPKM order")
        arrays["rpkm"] = rpkm.to_numpy(dtype=np.float64).T.copy()
    data = io.BytesIO()
    np.savez_compressed(data, **arrays)
    path = WORK / f"bulk_{name}.npz"
    atomic(path, data.getvalue())
    with np.load(path, allow_pickle=False) as check:
        for key, val in arrays.items():
            require(np.array_equal(val, check[key], equal_nan=val.dtype.kind == "f"), "Archive check")
    return path


def main():
    require(sha(PLAN) == LOCK and TARGETS == ["Cdc42", "Rhoj", "Rhoq"], "Review changed plan")
    paths, urls = fetch(PINS, {ANNOT: URL})
    files = {p.name: p for p in paths}
    a, counts, rpkm, ma = m4(files)
    b, array, probes, ha = hgf(files)
    summary = pd.concat([a, b], ignore_index=True)
    require(len(summary) == 115 and summary.gsm.is_unique, "Non-unique GSM")
    outputs = [tab("response_origin", summary), tab("response_probes", probes)]
    cache = [save("M4", a, counts, rpkm), save("HGF", b, array)]
    finish(
        "response_source",
        outputs,
        [Path(__file__), HERE / "public_files.py", PLAN],
        cache=[*cache, *paths],
        public_urls=urls,
        plan_sha256=LOCK,
        sample_counts=EXPECTED,
        GSE255484=ma,
        GSE172239=ha,
        scope="Public mouse whole tumors, all deposited samples. Unit IDs checked against "
        "library labels or CEL filenames. Response is an observational phenotype. "
        "No local specimens. No estimates or tests.",
    )


if __name__ == "__main__":
    main()
