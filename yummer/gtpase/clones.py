"""Explore acquired versus naïve YUMM1.7 within each GSE139236 clone history.

Run from the ArborST root with
`sbatch --parsable --wait yummer/run.sbatch yummer.gtpase.clones`.
Only the public GEO files below are fetched. No local specimen enters this analysis.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, sha

from ..core import CACHE, private
from .base import PANEL, TARGETS, WORK, finish, tab

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/"
SERIES = GEO + "series/GSE139nnn/GSE139236/"
FILES = {
    SERIES
    + "soft/GSE139236_family.soft.gz": "c5b7ce3f03851dbbfbee812dd95c3f4db7e28118cb05e9798ca33f26f64f4a23",
    SERIES
    + "suppl/GSE139236_RAW.tar": "36b031370e0ab5daa2e029150e753a44f1256499f35d48f5ab0b96325460e63b",
    GEO
    + "samples/GSM6338nnn/GSM6338762/suppl/GSM6338762_SC146_1_features.tsv.gz": "d036baeb13a0f7d36d13e5d527a69897e55af6950eaee302fdf3b8c0fca67f70",
}
HISTORIES = (2646, 14559)
EXPOSURE = {0: "untreated", 3: "RAFi/MEKi"}
FOCUS = TARGETS + ["Cdc42ep4", "Pak1", "Efnb2", "Foxc2", "Notch4", "Igf2bp1", "Cdc42bpb"]


def acquire():
    """Cache signed inputs and reuse the exact public feature map when already present."""
    base = private(WORK / "clones")
    paths = []
    for url, digest in FILES.items():
        path = base / Path(url).name
        if not path.exists():
            previous = CACHE / "tumor/ref" / path.name
            temp = path.with_suffix(f".{os.getpid()}.part")
            if previous.exists() and sha(previous) == digest:
                shutil.copyfile(previous, temp)
            else:
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "25",
                        "--max-time",
                        "420",
                        "--max-filesize",
                        "112000000",
                        url,
                        "-o",
                        str(temp),
                    ],
                    check=True,
                )
            require(sha(temp) == digest, f"Public data changed. Inspect {url} before use")
            temp.replace(path)
        require(sha(path) == digest, f"Incorrect cached public input {path.name}")
        paths.append(path)
        print(path.name, path.stat().st_size, digest, flush=True)
    return paths


def metadata(path):
    """Match title, series, sample characteristics and count-file identity."""
    with gzip.open(path, "rt") as src:
        series, *entries = src.read().split("^SAMPLE = ")
    require(
        all(
            key in series
            for key in (
                "^SERIES = GSE139236",
                "!Series_pubmed_id = 32719478",
                "CD45-",
                "GFP+",
                "after 3 days of RAFi/MEKi treatment",
                "3 tumors per cell line and condition",
                "2646TN exhibited a strongly reduced response",
            )
        ),
        "GSE139236 design or assay changed",
    )
    rows = []
    for entry in entries:
        gsm = entry.splitlines()[0]
        (title,) = re.findall(r"^!Sample_title = (.+)$", entry, re.MULTILINE)
        (file,) = re.findall(r"^!Sample_supplementary_file_1 = (.+)$", entry, re.MULTILINE)
        ((library, label, tx, tumor),) = re.findall(
            r"^(\d+): (312A_(?:TN|R)|314C_(?:TN|R)|Depleted1)_(UT|DT)_(\d+[LR])$", title
        )
        ((history, state),) = re.findall(
            r"^!Sample_characteristics_ch1 = clone name: (\d+)(TN|R)$", entry, re.MULTILINE
        )
        history = int(history)
        day = {"UT": 0, "DT": 3}[tx]
        stem = {2646: "312A_" + state, 14559: "314C_" + state, 13: "Depleted1"}[history]
        name = f"{gsm}_{library}Aligned.sortedByCoord.out_gene.featureCounts.txt.gz"
        require(
            label == stem
            and file.endswith("/" + gsm + "/suppl/" + name)
            and all(
                key in entry
                for key in (
                    "!Sample_geo_accession = " + gsm + "\n",
                    "!Sample_source_name_ch1 = YUMM1.7 cell line from tumor\n",
                    "!Sample_organism_ch1 = Mus musculus\n",
                    "!Sample_characteristics_ch1 = treatment: " + EXPOSURE[day] + "\n",
                    "!Sample_library_strategy = RNA-Seq\n",
                    "Genome_build: GRCm38",
                    "Ensembl 94",
                    "featureCounts (v1.6.2)",
                )
            ),
            "GEO sample or treatment mismatch",
        )
        rows.append(
            {
                "gsm": gsm,
                "title": title,
                "library": library,
                "tumor": tumor,
                "history": history,
                "state": state,
                "day": day,
                "exposure": EXPOSURE[day],
                "paired_history": history in HISTORIES,
                "member": name,
            }
        )
    design = pd.DataFrame(rows).sort_values("gsm").reset_index(drop=True)
    expected = {(h, s, d): 3 for h in HISTORIES for s in ["TN", "R"] for d in EXPOSURE}
    expected.update({(13, "TN", d): 3 for d in EXPOSURE})
    require(
        len(design) == 30
        and design.groupby(["history", "state", "day"]).size().to_dict() == expected
        and all(design[c].is_unique for c in ["gsm", "library", "tumor", "member"]),
        "Incomplete or repeated clone design",
    )
    return design


def matrix(archive, design, features):
    """Read just the two relevant featureCounts columns without extracting the tar."""
    ids = None
    rows = {}
    digests = {}
    with tarfile.open(archive, "r:") as tar:
        members = tar.getmembers()
        require(
            len(members) == len(design)
            and all(m.isfile() for m in members)
            and {m.name for m in members} == set(design.member),
            "Mismatched GSE139236 files",
        )
        for sample in design.itertuples():
            raw = tar.extractfile(sample.member).read()
            digests[sample.gsm] = hashlib.sha256(raw).hexdigest()
            df = pd.read_csv(
                io.BytesIO(raw),
                sep="\t",
                compression="gzip",
                comment="#",
                usecols=[0, 6],
                keep_default_na=False,
            )
            require(
                df.columns.tolist() == ["Geneid", sample.library + "Aligned.sortedByCoord.out.bam"]
                and df.Geneid.is_unique
                and df.iloc[:, 1].dtype.kind == "i"
                and df.iloc[:, 1].min() >= 0,
                "Unexpected gene-count format",
            )
            if ids is None:
                ids = pd.Index(df.Geneid)
                require(
                    len(ids) > 40000 and ids.str.fullmatch(r"ENSMUSG\d{11}").all(),
                    "Unexpected reference gene identifiers",
                )
            require(pd.Index(df.Geneid).equals(ids), "Different gene order across libraries")
            rows[sample.gsm] = df.iloc[:, 1].to_numpy()
    design["member_sha256"] = design.gsm.map(digests)
    counts = pd.DataFrame(rows, index=ids).loc[:, design.gsm].to_numpy()
    require(np.all(counts.sum(axis=0) > 0), "Empty clone library")
    # The mm10 feature table is a symbol lookup only. Retain every Ensembl ID in all denominators.
    key = pd.read_csv(
        features, sep="\t", header=None, names=["ensembl", "gene", "class"], keep_default_na=False
    )
    require(
        key.ensembl.is_unique and key["class"].eq("Gene Expression").all(),
        "Unexpected external annotation",
    )
    one = key.loc[~key.gene.duplicated(keep=False)].set_index("ensembl").gene
    symbols = one.reindex(ids).fillna("").to_numpy()
    require(set(FOCUS) <= set(symbols) and set(FOCUS) <= set(PANEL), "Target annotation missing")
    return counts, pd.DataFrame({"ensembl": ids.to_numpy(), "gene": symbols})


def normalize(y, meta, genes):
    """Compute CPM and a second normalization within history, excluding selected genes."""
    lib = y.sum(axis=0)
    cpm = 1e6 * y / lib
    meta["library_counts"] = lib
    meta["genes_detected"] = (y > 0).sum(axis=0)
    meta["mapped_counts"] = y[genes.gene.ne("")].sum(axis=0)
    # Divide by a per-library factor. Keep the common scale in CPM-like units so a unit
    # pseudocount in the sensitivity analysis corresponds to the same reference abundance.
    effective = np.empty(len(meta))
    refs = np.empty(len(meta), int)
    for ix in meta.groupby("history").indices.values():
        ref = (y[:, ix] > 0).all(axis=1) & ~genes.gene.isin(PANEL).to_numpy()
        a = y[ref][:, ix]
        require(len(a) >= 1000, "Few positive reference genes in this history")
        sf = np.median(a / np.exp(np.log(a).mean(axis=1, keepdims=True)), axis=0)
        effective[ix] = sf * np.exp(np.log(lib[ix] / sf).mean())
        refs[ix] = len(a)
    meta["effective_library"] = effective
    meta["reference_genes"] = refs
    scaled = 1e6 * y / effective
    require(
        np.allclose(cpm.sum(axis=0), 1e6)
        and np.isfinite(scaled).all()
        and np.allclose(scaled * effective / 1e6, y),
        "Incorrect library scaling",
    )
    return cpm, scaled


def samples(y, cpm, scaled, meta, genes):
    keep = np.flatnonzero(genes.gene.isin(PANEL))
    rows = []
    for j, rec in meta.iterrows():
        sub = genes.iloc[keep].copy()
        for k in ["gsm", "history", "state", "day", "library_counts", "effective_library"]:
            sub[k] = rec[k]
        sub["count"] = y[keep, j]
        sub["cpm"] = cpm[keep, j]
        sub["scaled"] = scaled[keep, j]
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def contrasts(y, cpm, scaled, meta, genes):
    """Saturated state × exposure contrasts within each history, equally weighting tumors."""
    tables = []
    for history in HISTORIES:
        for day in EXPOSURE:
            block = meta.history.eq(history) & meta.day.eq(day)
            ix = {s: np.flatnonzero(block & meta.state.eq(s)) for s in ["TN", "R"]}
            require(all(len(v) == 3 for v in ix.values()), "Expected triplicates per state")
            d = genes.copy()
            d["history"] = history
            d["day"] = day
            for state, indices in ix.items():
                prefix = state.lower()
                d[prefix + "_count"] = y[:, indices].sum(axis=1)
                d[prefix + "_cpm"] = np.median(cpm[:, indices], axis=1)
                d[prefix + "_ge1"] = (cpm[:, indices] >= 1).sum(axis=1)
            d["supported"] = (d.tn_count >= 10) & (d.r_count >= 10) & (d.tn_ge1 >= 2) & (d.r_ge1 >= 2)
            # Average of the nine cross-state differences equals the difference of group means.
            tn, r = ix["TN"], ix["R"]
            a, b = np.log2(1 + cpm[:, tn]), np.log2(1 + cpm[:, r])
            pairs = b[:, :, None] - a[:, None, :]
            delta = b.mean(axis=1) - a.mean(axis=1)
            require(np.allclose(delta, pairs.mean(axis=(1, 2))), "Incorrect contrast direction")
            d["delta"] = delta
            d["scaled_delta"] = np.log2(1 + scaled[:, r]).mean(axis=1) - np.log2(1 + scaled[:, tn]).mean(
                axis=1
            )
            d["r_higher"] = (pairs > 0).sum(axis=(1, 2))
            d["ties"] = (pairs == 0).sum(axis=(1, 2))
            omits = np.column_stack(
                [np.delete(pairs, i, axis=axis).mean(axis=(1, 2)) for axis in (1, 2) for i in range(3)]
            )
            require(np.allclose(delta, omits.mean(axis=1)), "Invalid tumor omission")
            d["omit_min"] = omits.min(axis=1)
            d["omit_max"] = omits.max(axis=1)
            tables.append(d)
    return pd.concat(tables, ignore_index=True)


def verify(target, table, meta, n_genes):
    """Recover all panel contrasts from the exported sample rows and dose labels."""
    require(
        len(table) == 4 * n_genes
        and not table.duplicated(["history", "day", "ensembl"]).any()
        and set(target.gsm) == set(meta.gsm)
        and not target.duplicated(["gsm", "gene"]).any()
        and np.allclose(target.cpm, target["count"] / target.library_counts * 1e6)
        and np.allclose(target.scaled, target["count"] / target.effective_library * 1e6),
        "Clone ledger dimensions or sample totals",
    )
    keys = ["history", "day", "gene"]
    sub = target[target.history.isin(HISTORIES)].copy()
    sub[["cpm", "scaled"]] = np.log2(1 + sub[["cpm", "scaled"]])
    groups = sub.groupby(keys + ["state"])[["cpm", "scaled"]]
    avg = groups.mean().unstack()
    picked = table.loc[table.gene.isin(PANEL)].set_index(keys).sort_index()
    require(
        groups.size().eq(3).all()
        and picked.index.equals(avg.index)
        and np.allclose(avg.cpm.R - avg.cpm.TN, picked.delta)
        and np.allclose(avg.scaled.R - avg.scaled.TN, picked.scaled_delta),
        "Panel readback differs from clone effects",
    )


def main():
    files = acquire()
    soft, archive, features = files
    meta = metadata(soft)
    y, genes = matrix(archive, meta, features)
    cpm, scaled = normalize(y, meta, genes)
    target = samples(y, cpm, scaled, meta, genes)
    table = contrasts(y, cpm, scaled, meta, genes)
    verify(target, table, meta, len(genes))
    paths = [tab("clone_samples", meta), tab("clone_targets", target), tab("clone_contrasts", table)]
    verify(
        pd.read_csv(paths[1], sep="\t"),
        pd.read_csv(paths[2], sep="\t", keep_default_na=False),
        pd.read_csv(paths[0], sep="\t"),
        len(genes),
    )
    print(table[table.gene.isin(FOCUS)].to_string(index=False))
    finish(
        "clones",
        paths,
        [Path(__file__)],
        cache=files,
        accession="GSE139236",
        publication="https://pmc.ncbi.nlm.nih.gov/articles/PMC7616981/",
        source_sha256=FILES,
        n_libraries=len(meta),
        contrasted_libraries=meta.paired_history.sum(),
        gene_ids=len(genes),
        mapped_symbols=genes.gene.ne("").sum(),
        panel_genes=target.gene.nunique(),
        unavailable=sorted(set(PANEL) - set(target.gene)),
        n_histories=len(HISTORIES),
        design=(
            "Independent public YUMM1.7 tumor-cell preparations. Sorted CD45-negative GFP-positive "
            "tumor cells. Three tumors per history, line state and exposure. Two clone histories in "
            "one experiment. Untreated at engraftment or three days of RAFi/MEKi. State R is acquired "
            "resistance, TN is treatment-naïve. 2646TN already responded poorly. 13TN has no "
            "resistant counterpart and contributes descriptive data only."
        ),
        assay=(
            "QuantSeq 3-prime. Ensembl 94 gene counts on GRCm38. Attach unique symbols by exact "
            "Ensembl ID in the GSM6338762 feature map. Unmatched IDs remain in the all-gene table "
            "with blank symbol and contribute to library size."
        ),
        contrast=(
            "Separate saturated R minus TN effects for each history and day on mean log2(1 + CPM). "
            "tn_cpm and r_cpm are untransformed group medians. Omission bounds remove each tumor in "
            "turn. r_higher counts strict increases in nine dependent comparisons. The support flag "
            "requires 10 total reads and at least two tumors with CPM >= 1 per state. No pooled test."
        ),
        sensitivity=(
            "For each history, divide counts by each library's median ratio to gene geometric means "
            "over all genes positive in every library in that history, omitting selected panel genes. "
            "Rescale the factors to the geometric mean of actual library sizes. Repeat the same "
            "contrast using one million times counts divided by this effective library size."
        ),
    )


if __name__ == "__main__":
    main()
