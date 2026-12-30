"""Reconcile GSE267091 sample identities and extract the prespecified panel.

sbatch --parsable --job-name=g-pair-source --account=XHX_LAB --mem=30G --time=01:00:00 \
    yummer/run.sbatch yummer.gtpase.launch paired_source

Only the first run requires access to GEO. The R module uses the released
Seurat RNA counts directly, with no normalization or additional filtering.
"""

from __future__ import annotations

import gzip
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha

from ..core import private
from .base import HERE, TARGETS, WORK, finish, tab

STUDY = "GSE267091"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
FTP = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE267nnn/{STUDY}"
SOFT = f"{FTP}/soft/{STUDY}_family.soft.gz"
RDA = f"{FTP}/suppl/{STUDY}_Filtered_Processed_Data.rda.gz"
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC12579693/"
PINS = {
    SOFT: "798cef203957c46b2a443382339d1e584a10bacefe2e3195ef1ac4b42b9ae6d3",
    RDA: "a813ffede8804661052fe6ed94d0e9665843a45620cbd8a1806181f4b930e221",
}
DESIGN = HERE / "paired_plan.json"
FEATURES = HERE / "compartment_plan.json"
EXTRACT = HERE / "paired_extract.R"
PLANS = {
    DESIGN: "61319dea9f1b1a1826b9c40602643527258bc9e13d529bbcc3a8a283ce127dc8",
    FEATURES: "9aee033285a1984e5fb4546e20f09482afb77bf560f439ed38c06f8f48bc6618",
}
OUTPUT = WORK / "paired_cells.parquet"
ORIGINS = [
    "AI-M4-rep1",
    "AI-M6-rep1",
    "AI-M2-rep1",
    "AI-M4-rep2",
    "AI-M6-rep2",
    "AI-M2-rep2",
    "AW-M4-rep1",
    "AW-M6-rep1",
    "AW-M2-rep1",
    "AW-M4-rep2",
    "AW-M6-rep2",
    "AW-M2-rep2",
    "YI-P1",
    "YW-P1",
    "YI-M5",
    "YI-M1",
    "YI-M3",
    "YW-M1-rep1",
    "YW-M5-rep1",
    "YW-M3-rep1",
    "YW-M3-rep2",
    "YW-M5-rep2",
    "YW-M1-rep2",
]
LABELS = {
    "Fibroblast",
    "Macrophage",
    "Endothelial",
    "Neutrophil",
    "T",
    "DC",
    "Basal Keratinocyte",
    "Suprabasal Keratinocyte",
}


def fetch(url):
    dest = private(WORK / "paired_source") / Path(url).name
    if not dest.exists():
        tmp = dest.with_suffix(f".{os.getpid()}.part")
        print("Fetching", dest.name, flush=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "850",
                "--max-filesize",
                "530000000",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        require(sha(tmp) == PINS[url], f"New GEO release, review {dest.name}")
        tmp.replace(dest)
    dest.chmod(0o600)
    require(sha(dest) == PINS[url], f"Changed paired source {dest.name}")
    print("Verified", dest.name, dest.stat().st_size, "bytes", flush=True)
    return dest


def sample_sheet(path):
    with gzip.open(path, "rt") as f:
        head, *entries = f.read().split("^SAMPLE = ")
    require(
        f"^SERIES = {STUDY}" in head
        and "!Series_pubmed_id = 41175301" in head
        and RDA in head.replace("ftp://", "https://")
        and "3 female C57BL/6J wild-type young" in head
        and "Day 3 wounds" in head
        and "78670 cells" in head,
        "Unexpected paired wound series",
    )
    records = {s.splitlines()[0]: s for s in entries}
    require(len(entries) == len(records) == len(ORIGINS) == 23, "Unexpected number of libraries")
    rows = []
    for i, lib in enumerate(ORIGINS):
        gsm = f"GSM{8259836 + i}"
        entry = records[gsm]
        age, tissue, mouse, rep = re.fullmatch(r"([AY])([IW])-(M[1-6]|P1)(?:-rep([12]))?", lib).groups()
        age = "aged" if age == "A" else "young"
        condition = "intact" if tissue == "I" else "wound"
        # YW-P1 is labelled intact in GEO's characteristics. Check against all
        # independent object fields below and keep it separate from M1–M6.
        conflict = lib == "YW-P1"
        wound = condition == "wound" and not conflict
        fields = dict(re.findall(r"^!Sample_characteristics_ch1 = (.+?): (.+)$", entry, re.MULTILINE))
        raw_tissue = "Dorsal full thickness wound" if wound else "Dorsal skin"
        require(
            all(
                s in entry.splitlines()
                for s in [
                    f"!Sample_title = {lib}",
                    f"!Sample_geo_accession = {gsm}",
                    "!Sample_organism_ch1 = Mus musculus",
                    "!Sample_library_source = transcriptomic single cell",
                    "!Sample_library_strategy = RNA-Seq",
                    f"!Sample_source_name_ch1 = {raw_tissue}",
                ]
            )
            and fields["strain"] == "C57BL6/J"
            and fields["genotype"] == "WT"
            and fields["treatment"] == ("Wounded" if wound else "Intact")
            and fields["tissue"] == raw_tissue
            and fields["age"] == ("Aged (22-24 months)" if age == "aged" else "Young (8-12 weeks)")
            and "2 mm perimeter" in entry
            and "distal intact back skin" in entry
            and "v3.1" in entry
            and "Cell Ranger software v4.0.0" in entry
            and "DoubletFinder" in entry
            and "Assembly: mm10" in entry,
            f"Check GEO metadata for {gsm}",
        )
        require(
            (age == "aged") == (mouse in {"M2", "M4", "M6"}),
            "Age inconsistent with frozen design",
        )
        rows.append(
            {
                "study": STUDY,
                "gsm": gsm,
                "library": lib,
                "mouse": mouse,
                "condition": condition,
                "age": age,
                "age_as_recorded": fields["age"],
                "sex": "Female",
                "post_wound_day": 3,
                "tissue": "Wound plus 2 mm rim" if condition == "wound" else "Distal intact dorsal skin",
                "preparation": rep or "single",
                "primary": mouse != "P1",
                "geo_tissue": raw_tissue,
                "geo_treatment": fields["treatment"],
                "geo_conflict": conflict,
                "url": GEO + gsm,
            }
        )
    return pd.DataFrame(rows)


def extract(archive, panel, scratch):
    (scratch / "panel.txt").write_text("\n".join(panel) + "\n")
    subprocess.run(
        [
            "/bin/bash",
            "-lc",
            (
                "set -e; module load R/4.5.2; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1; "
                'exec Rscript --vanilla "$@"'
            ),
            "paired-source",
            str(EXTRACT),
            str(archive),
            str(scratch),
        ],
        check=True,
    )
    data = pd.read_csv(scratch / "cells.tsv", sep="\t", keep_default_na=False)
    origins = pd.read_csv(scratch / "libraries.tsv", sep="\t", keep_default_na=False)
    [audit] = pd.read_csv(scratch / "audit.tsv", sep="\t").to_dict("records")
    return data, origins, audit


def reconcile(sheet, origins):
    """Check GEO, title, sample code, group, lane and processing batch together."""
    origin = sheet.merge(origins, on="library", how="outer", validate="one_to_one", sort=False)
    require(len(origin) == 23 and not origin.isna().any().any(), "Incomplete library mapping")
    for row in origin.itertuples():
        pilot = row.mouse == "P1"
        wound = row.condition == "wound"
        code = "D3" if wound else "D0"
        if pilot:
            expected, day, lane = code + "_6K", "Pilot", "L5"
        else:
            suffix = {"1": "A", "2": "B", "single": ""}[row.preparation]
            # The numeric suffix is the original sample counter, not the sort position.
            prefix = row.age[0].upper() + code + suffix
            order = ["YD3A", "YD0", "AD0A", "AD3A", "YD3B", "AD0B", "AD3B"]
            batch = (int(row.mouse[1]) + 1) // 2
            expected = f"{prefix}_{7 * (batch - 1) + order.index(prefix) + 1}"
            day = f"Day{batch}"
            lane = "L1" if wound and row.preparation == "1" else f"L{batch + 1}"
        require(
            row.author_age == row.age.title()
            and row.author_group == ("Wounded" if wound else "Intact")
            and row.original_id == expected
            and row.collection_day == day
            and row.lane == lane,
            f"Unresolved release metadata for {row.gsm}",
        )
    require(
        origin.original_id.is_unique
        and origin.gsm.is_unique
        and origin.geo_conflict.sum() == 1
        and origin.groupby("mouse").condition.nunique().eq(2).all()
        and sorted(origin.groupby("mouse").size()) == [2, 3, 3, 3, 4, 4, 4],
        "Donor and preparation audit failed",
    )
    return origin.sort_values("gsm").reset_index(drop=True)


def subset(data, origin, audit, panel):
    present = [s for s in panel if s in data]
    missing = [s for s in panel if s not in data]
    require(
        data.columns.tolist() == ["library", "label", "total", "features", "mt_percent", *present]
        and set(data.library) == set(origin.library)
        and set(data.label) == LABELS
        and not data.isna().any().any()
        and len(data) == audit["n_cells"] == 78670
        and audit["n_features"] == 18885
        and audit["nonzero"] == data.features.sum() == 219086602
        and audit["umi"] == data.total.sum() == 1272864721
        and data.mt_percent.between(0, 15, inclusive="left").all()
        and data.features.between(300, 7500).all()
        and data.total.between(500, 75000).all(),
        "RNA cell summary readback failed",
    )
    integers = ["total", "features", *present]
    counts = data[integers].to_numpy()
    require(
        counts.dtype.kind in "iu"
        and counts.min() >= 0
        and counts.max() < 2**31
        and np.all(counts[:, 2:].sum(axis=1) <= counts[:, 0])
        and np.all((counts[:, 2:] > 0).sum(axis=1) <= counts[:, 1]),
        "Invalid selected gene counts",
    )
    data = data.astype(dict.fromkeys(integers, np.int32))
    data = data.merge(
        origin[["library", "mouse", "condition", "age"]],
        on="library",
        validate="many_to_one",
        how="left",
        sort=False,
    )
    fields = ["library", "mouse", "condition", "age", "label", "total", "features", "mt_percent"]
    data = data[fields + present]
    require(
        not data.isna().any().any()
        and data.condition.value_counts().to_dict() == {"intact": 34623, "wound": 44047},
        "Missing cell metadata",
    )
    per_library = data.groupby("library", as_index=False).agg(
        cells=("total", "size"),
        umi=("total", "sum"),
        nonzero=("features", "sum"),
        median_umi=("total", "median"),
        median_genes=("features", "median"),
        median_mt_percent=("mt_percent", "median"),
        fibroblast_labels=("label", lambda s: int((s == "Fibroblast").sum())),
    )
    summary = origin.merge(per_library, on="library", validate="one_to_one", how="left")
    require(
        summary.cells.sum() == len(data)
        and (summary.cells > 0).all()
        and summary.umi.sum() == audit["umi"]
        and summary.nonzero.sum() == audit["nonzero"],
        "Per-library source totals disagree",
    )
    return data, summary, missing


def main():
    require(all(sha(p) == digest for p, digest in PLANS.items()), "Check frozen plans")
    require(set(TARGETS) == {"Cdc42", "Rhoj", "Rhoq"}, "Unexpected target panel")
    panel = list(dict.fromkeys(" ".join(readj(FEATURES)["features"].values()).split() + TARGETS))
    meta = fetch(SOFT)
    sheet = sample_sheet(meta)
    archive = fetch(RDA)
    print("Starting extraction from 23 GEO libraries", flush=True)
    with tempfile.TemporaryDirectory(prefix="paired-", dir=os.getenv("TMPDIR")) as tmp:
        raw, origins, audit = extract(archive, panel, Path(tmp))
        origin = reconcile(sheet, origins)
        data, summary, missing = subset(raw, origin, audit, panel)
    temp = OUTPUT.with_suffix(f".{os.getpid()}.tmp")
    data.to_parquet(temp, index=False, compression="zstd")
    temp.chmod(0o600)
    require(pd.read_parquet(temp).equals(data), "Paired cells parquet readback failed")
    temp.replace(OUTPUT)
    path = tab("paired_origin", summary)
    replay = pd.read_csv(path, sep="\t")
    require(
        replay.gsm.tolist() == summary.gsm.tolist()
        and np.array_equal(replay[["cells", "umi"]], summary[["cells", "umi"]])
        and all(sha(p) == digest for p, digest in PLANS.items()),
        "Origin or plan integrity check failed",
    )
    print("Available requested features", len(panel) - len(missing), "missing", missing, flush=True)
    finish(
        "paired_source",
        [path],
        [Path(__file__), EXTRACT, DESIGN, FEATURES],
        cache=[meta, archive, OUTPUT],
        source_sha256=PINS,
        accession=GEO + STUDY,
        paper=PAPER,
        assay="RNA/counts",
        audit=audit,
        labels=data.label.value_counts().to_dict(),
        libraries=len(summary),
        cells=len(data),
        primary_cells=int(summary.loc[summary.primary, "cells"].sum()),
        primary_mice=sorted(summary.loc[summary.primary, "mouse"].unique()),
        sensitivity_mice=["P1"],
        features=panel,
        missing_genes=missing,
        columns=list(data.columns),
        sampling=(
            "Female C57BL/6J wild-type mice. Young 8–12 weeks, aged 22–24 months. Each animal "
            "had two 10 mm full-thickness dorsal wounds during telogen. Day 3 tissue included "
            "a 2 mm margin. Distal intact back skin came from the same wounded animal. No "
            "between-mouse pooling is indicated. Multiple libraries within a mouse and tissue "
            "belong to the same animal. Individual wound identity is unavailable."
        ),
        identity=(
            "Author orig.ident maps one-to-one to the 23 GSM titles. The mouse ID is extracted "
            "from that title. OriginalID, Age, Group and Status agree. GEO describes three young "
            "and three aged animals. The paper reports four young and three aged. P1 has "
            "Collection_Day Pilot. GSM8259849 is titled YW-P1 but the GEO tissue and treatment "
            "fields say intact. The Seurat object identifies D3_6K, Wounded, Wounded_Young. "
            "P1 is for sensitivity only. The six M IDs have concordant source labels."
        ),
        processing=(
            "10x Next GEM 3 prime v3.1. Cell Ranger 4.0.0, mm10. Authors used initial QC "
            "with 300–7500 genes, 500–75000 UMIs and under 15% mitochondrial RNA, "
            "DoubletFinder and further cell-type QC. All released cells retained. Every nonzero "
            "RNA entry was checked for positive integer counts. Every cell matched the released "
            "nUMI, nGenes and pMito using the full available matrix and 13 mt- genes. Exact "
            "symbols only, original major_ann labels. No normalization, imputation or cell "
            "barcodes in the private panel table."
        ),
        lane=(
            "Collection_Day indexes preparation batches. M1–M6 wound rep1 uses L1, whereas "
            "all intact and wound rep2 libraries from each mouse share a lane L2, L3 or L4. "
            "Both pilot libraries use L5."
        ),
    )


if __name__ == "__main__":
    main()
