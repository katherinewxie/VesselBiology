"""Link paired GSE205251 melanoma biopsy counts to public mouse and run identifiers.

Run from the repository root with
sbatch --parsable --job-name=g-serial-source --account=XHX_LAB --mem=16G \
    --time=01:00:00 yummer/run.sbatch yummer.gtpase.launch serial_source

This stage checks the design and marker coverage and retains unnormalized counts.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import atomic, require, sha

from .base import DEST, HERE, WORK, finish, tab
from .public_files import DIRECTORY, fetch, field, samples

PLAN = HERE / "serial_plan.json"
LOCK = "a0e85d99b467ce670aa3a211265152ac936ac9da1c2f2f1e578b6f041967e969"
SCORE = DEST / "culture_projection.tsv"
ARM_LOCK = "49fc11698dae1c4eebb32061aa815530cbdff178496d01bc4401b70c52688db8"
SOFT = "GSE205251_family.soft.gz"
COUNTS = "GSE205251_NGS446_VemuResistMelanomaGEMM_counts_gene.tsv.gz"
ANNOT = "GCF_000001635.27_RS_2024_02_GRCm39_feature_table.txt.gz"
PINS = {
    SOFT: "f5fbe1a2425ae490c4639f4a4635d8e60213e9c59c8acae45fa1679211ed105f",
    COUNTS: "860ca81b6b733a1435ccb3a4a69b3a80fed37e6d712e99943d59f0543d9796c5",
    ANNOT: "b389ec78117244575263d6edac685b06e545280995a52549a1744810ec2b6c54",
}
MAP_URL = (
    "https://ftp.ncbi.nlm.nih.gov/genomes/all/annotation_releases/10090/"
    "GCF_000001635.27-RS_2024_02/GCF_000001635.27_GRCm39_feature_table.txt.gz"
)
RUN_URL = (
    "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA844272&result=read_run"
    "&fields=run_accession,study_accession,sample_accession,experiment_accession,scientific_name,"
    "library_layout,library_strategy,read_count,base_count,experiment_title&format=tsv"
)
RUN_LOCK = "4aadfbee2422c94bf4337c9b4f55e89b49615f834479a014e8aa6c6a4e3c0388"
COMPONENTS = [
    "Cdc42",
    "Rhoj",
    "Rhoq",
    "Cdc42ep4",
    "Foxc2",
    "Ccl2",
    "Igf2bp1",
    "Has2",
    "Msln",
    "Ccr2",
    "Acp5",
    "Egln3",
    "Fam20c",
    "Csf1r",
    "Adgre1",
    "Lyz2",
    "Cd68",
    "Itgam",
    "Tyrobp",
]


def runs():
    """Pin ENA's complete 34-row report independently of its variable row order."""
    path = DIRECTORY / "PRJNA844272_ENA_runs.tsv"
    data = (
        path.read_bytes()
        if path.exists()
        else subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "150",
                "--max-filesize",
                "100000",
                RUN_URL,
            ],
            check=True,
            capture_output=True,
        ).stdout
    )
    header, *records = data.splitlines()
    canonical = b"\n".join([header, *sorted(records), b""])
    require(hashlib.sha256(canonical).hexdigest() == RUN_LOCK, "Review changed ENA run report")
    if not path.exists():
        atomic(path, data)
    t = pd.read_csv(io.BytesIO(canonical), sep="\t", dtype=str)
    require(
        len(t) == 34
        and all(t[k].is_unique for k in ("run_accession", "experiment_accession", "sample_accession"))
        and t.study_accession.eq("PRJNA844272").all()
        and t.scientific_name.eq("Mus musculus").all()
        and t.library_layout.eq("SINGLE").all()
        and t.library_strategy.eq("RNA-Seq").all()
        and (t.read_count.astype(int) * 50 == t.base_count.astype(int)).all(),
        "Unmatched RNA-seq run or unexpected read layout",
    )
    return path, t.set_index("experiment_accession")


def design(path, ena):
    """Pair only by the animal ID in GEO. Validate each identity against ENA."""
    with gzip.open(path, "rt") as f:
        header = f.read().split("^SAMPLE = ", 1)[0]
    require(
        all(
            k in header
            for k in (
                "^SERIES = GSE205251",
                "!Series_pubmed_id = 30824837",
                "bulk RNA-seq",
                "PRJNA844272",
                COUNTS,
            )
        ),
        "Serial study identity",
    )
    rows = []
    for gsm, part in samples(path).items():
        name = field(part, "title")
        description = field(part, "description")
        attributes = re.findall(r"^!Sample_characteristics_ch1 = (.+?): (.+)$", part, re.MULTILINE)
        info = dict(attributes)
        animal = info["animal id"]
        phase = {("initial", "na"): "pre", ("second", "vemurafenib"): "late"}[
            info["biopsy type"], info["treatment"]
        ]
        require(
            field(part, "geo_accession") == gsm
            and re.fullmatch(r"SAM\d+", name)
            and field(part, "organism_ch1") == "Mus musculus"
            and field(part, "source_name_ch1") == "skin"
            and field(part, "library_strategy") == "RNA-Seq"
            and field(part, "platform_id") == "GPL17021"
            and len(attributes) == len(info) == 6
            and re.fullmatch(r"\d+", animal)
            and info["background"] == "C57BL/6"
            and info["cell line"] == "Genetically engineered mouse model (GEMM) tumor"
            and "Braf;PTEN melanoma GEMM" in description
            and "before treatment with vemurafenib" in description
            and "after resistance on treatment" in description
            and "Assembly: mm9" in part
            and "Entrez gene ids are given" in part,
            "Unexpected sample identity, time point or quantification",
        )
        (bio,) = re.findall(r"^!Sample_relation = BioSample: .*/(SAMN\d+)$", part, re.MULTILINE)
        (exp,) = re.findall(r"^!Sample_relation = SRA: .*term=(SRX\d+)$", part, re.MULTILINE)
        run = ena.loc[exp]
        require(
            run.sample_accession == bio
            and run.experiment_title.endswith(f": {gsm}: {name} Mus musculus RNA-Seq"),
            "GEO and ENA disagree on sample identity",
        )
        rows.append(
            {
                "series": "GSE205251",
                "gsm": gsm,
                "animal": animal,
                "timepoint": phase,
                "biopsy": info["biopsy type"],
                "treatment": info["treatment"],
                "source_id": name,
                "biosample": bio,
                "experiment": exp,
                "run": run.run_accession,
                "raw_reads": int(run.read_count),
            }
        )
    table = pd.DataFrame(rows)
    require(
        len(table) == 34
        and table.animal.nunique() == 17
        and all(table[k].is_unique for k in ("gsm", "source_id", "biosample", "experiment", "run"))
        and table.groupby("animal").timepoint.apply(lambda x: sorted(x) == ["late", "pre"]).all(),
        "Expected 17 distinct animal IDs and exactly one biopsy of each type per animal",
    )
    return table.sort_values(["animal", "timepoint"], ascending=[True, False]).reset_index(drop=True)


def symbols(path):
    """Use the archived NCBI GeneID crosswalk, with no alias or coordinate matching."""
    a = pd.read_csv(
        path,
        sep="\t",
        usecols=["# feature", "assembly", "symbol", "GeneID"],
        dtype=str,
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
    )
    a = a[a["# feature"] == "gene"]
    require(
        len(a) == 50766
        and a.assembly.eq("GCF_000001635.27").all()
        and a.GeneID.str.isdigit().all()
        and a.symbol.str.fullmatch(r"\S+").all(),
        "Expected NCBI mouse RefSeq gene rows",
    )
    # Three loci recur in the feature table with identical GeneID and symbol.
    links = a[["GeneID", "symbol"]].drop_duplicates()
    require(
        len(links) == 50763 and links.GeneID.is_unique and links.symbol.is_unique,
        "Non-unique mouse gene symbol or GeneID",
    )
    return links.set_index("GeneID").symbol


def counts(path, table, mapping):
    # The published .tsv.gz is comma separated. Its sample order differs from SOFT.
    a = pd.read_csv(path, index_col=0, sep=",", keep_default_na=False)
    require(
        a.shape == (36528, 34)
        and a.index.name == "name"
        and a.index.is_unique
        and a.index.str.fullmatch(r"GeneID:\d+").all()
        and set(a.columns) == set(table.source_id)
        and np.issubdtype(a.values.dtype, np.integer)
        and (a.values >= 0).all(),
        "Incorrect matrix identifiers or invalid genic counts",
    )
    a = a.loc[:, table.source_id]
    require(a.columns.tolist() == table.source_id.tolist(), "Column alignment")
    table["total"] = a.sum(axis=0).to_numpy(dtype=np.int64)
    a.index = a.index.str.removeprefix("GeneID:")
    use = a.index.isin(mapping.index)
    genes = mapping.loc[a.index[use]]
    matrix = a.loc[use].to_numpy(dtype=np.int64).T.copy()
    table["mapped_total"] = matrix.sum(axis=1)
    require(
        len(genes) == 30905
        and genes.is_unique
        and (table.mapped_total > 0).all()
        and np.array_equal(
            table.total.to_numpy(), table.mapped_total.to_numpy() + a.loc[~use].sum(0).to_numpy()
        )
        and len({row.tobytes() for row in matrix}) == len(table),
        "Missing, duplicate or misaligned samples after mapping",
    )
    return genes, matrix


def coverage(genes):
    """Only read names and arms from the pre-existing local panel."""
    score = pd.read_csv(SCORE, sep="\t", usecols=["gene", "arm"], keep_default_na=False)
    keys = sorted(score.arm + "\t" + score.gene)
    require(
        score.gene.is_unique
        and score.arm.value_counts().to_dict() == {"high": 250, "low": 250}
        and hashlib.sha256("\n".join(keys).encode()).hexdigest() == ARM_LOCK,
        "Review changed serial score membership",
    )
    available = set(genes)
    arms = {}
    for label, group in score.groupby("arm"):
        missing = sorted(set(group.gene) - available)
        n = len(group) - len(missing)
        arms[label] = {
            "matched": n,
            "total": len(group),
            "missing": missing,
            "supported": n >= 0.75 * len(group),
        }
    return arms, {v: k for k, v in genes.items() if v in COMPONENTS}


def main():
    require(sha(PLAN) == LOCK, "Review changed serial plan")
    files, urls = fetch(PINS, {ANNOT: MAP_URL})
    inputs = {p.name: p for p in files}
    run_path, ena = runs()
    urls[RUN_URL] = sha(run_path)
    table = design(inputs[SOFT], ena)
    genes, matrix = counts(inputs[COUNTS], table, symbols(inputs[ANNOT]))
    arms, ids = coverage(genes)
    arrays = {
        "gsm": np.asarray(table.gsm, dtype=str),
        "genes": np.asarray(genes, dtype=str),
        "counts": matrix,
    }
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    archive = WORK / "serial_bulk.npz"
    atomic(archive, buf.getvalue())
    with np.load(archive, allow_pickle=False) as z:
        require(all(np.array_equal(z[k], v) for k, v in arrays.items()), "Serial archive mismatch")
    origin = tab("serial_origin", table)
    reloaded = pd.read_csv(origin, sep="\t", dtype={"animal": str}, keep_default_na=False)
    require(reloaded.equals(table), "Serial metadata round trip")
    finish(
        "serial_source",
        [origin],
        [Path(__file__), HERE / "public_files.py", PLAN, SCORE],
        cache=[archive, *files, run_path],
        public_urls=urls,
        plan_sha256=LOCK,
        sorted_ena_sha256=RUN_LOCK,
        arm_membership_sha256=ARM_LOCK,
        coverage=arms,
        component_entrez=ids,
        unmapped_components=sorted(set(COMPONENTS) - set(ids)),
        animals=table.animal.nunique(),
        biopsies=len(table),
        input_genes=36528,
        mapped_genes=len(genes),
        unmapped_genes=36528 - len(genes),
        paper="https://doi.org/10.1038/s41418-019-0310-0",
        scope="Serial whole-tumor biopsies from the same Braf/Pten mouse melanoma lesions. "
        "Initial pretreatment and later progression on vemurafenib. No time-matched untreated arm. "
        "No cell-specific inference or response tests.",
        counts="Deposited mm9 integer counts. The total column sums all 36,528 genic rows, "
        "including unmapped identifiers. Archived GRCm39 RS_2024_02 supplies only the "
        "one-to-one GeneID-to-symbol mapping. No remapping of reads or aliases.",
        read_metadata="GEO describes 50-base single-end reads and also a 75-base trim. "
        "All 34 ENA runs are single-end with 50 bases per read on average. "
        "No raw-read processing is inferred or repeated.",
    )


if __name__ == "__main__":
    main()
