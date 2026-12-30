"""External mouse melanoma contrast, GSE101859 (SRP113541).

Run with sbatch --parsable --wait yummer/run.sbatch yummer.gtpase.knockout
from the repository root. Downloads only the pinned public files when missing.
No local spatial or skin measurements enter any statistic here.

The Ruiz et al. constitutive Rhoj knockout affects tumor and host alike. The
recount3 unit is base coverage. Two paired-end runs per tumor are summed before
normalizing by total mapped base coverage. Magnitudes are gene-length dependent.
The ten-gene family was selected for exploratory comparison after viewing the
local tissue results and the literature. It does not define a prospective test.
"""

from __future__ import annotations

import csv
import gzip
import math
import re
import subprocess
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import require, sha

from ..core import private
from .base import PANEL, WORK, bh, div, finish, tab

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE101nnn/GSE101859/"
R3 = "https://recount-opendata.s3.amazonaws.com/recount3/release/mouse/"
SRA = R3 + "data_sources/sra/"
MD = SRA + "metadata/41/SRP113541/"
PUB = "https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1006913"
FOCUS = ["Cdc42", "Rhoj", "Rhoq", "Cdc42ep4", "Notch4", "Foxc2", "Efnb2", "Pak1", "Igf2bp1", "Bad"]
PUBLIC = {
    "geo": (
        GEO + "matrix/GSE101859_series_matrix.txt.gz",
        "f80d09fdade219fa4166bb30adccb4a0518d31abc12ca63cadd4bae5e212a4b7",
    ),
    "subset": (
        GEO + "suppl/GSE101859_sorted_genelist.csv.gz",
        "bb969e13c5ba66110ee6b94eded7c1d844c1a7670877c110cd526a9330131d44",
    ),
    "runs": (
        MD + "sra.sra.SRP113541.MD.gz",
        "bbabded2484474b9c6f04af8b5ae4429a9757c2000b41c1ee1ab8bfbb38eacc8",
    ),
    "qc": (
        MD + "sra.recount_qc.SRP113541.MD.gz",
        "120159fc3394ef3d50d80c6966ddbcf65bf7ac6ececf8e011c025a5d5b271e1e",
    ),
    "genes": (
        SRA + "gene_sums/41/SRP113541/sra.gene_sums.SRP113541.M023.gz",
        "152492bdcb5c8510b949fac89533679322ea8ef933844969c0bc1533a3af0c74",
    ),
    "gtf": (
        R3 + "annotations/gene_sums/mouse.gene_sums.M023.gtf.gz",
        "bb4e41893a8c3aef5ee543def18840654786508329f7d20c59166ccc64b2b57a",
    ),
    "exons": (
        SRA + "exon_sums/41/SRP113541/sra.exon_sums.SRP113541.M023.gz",
        "34d4b3d2465ad9a65d3dc8eb707e8fba54fcb19f342eed39a844ddce65ea8a77",
    ),
    "exon_gtf": (
        R3 + "annotations/exon_sums/mouse.exon_sums.M023.gtf.gz",
        "1309e9ee3f862dba16a097291e0cad086ebf7bc7e2a6a028f9b7bc072b92bf97",
    ),
}


def inputs():
    root = private(WORK / "knockout")
    paths = {}
    for key, (url, digest) in PUBLIC.items():
        path = root / url.split("/")[-1]
        if not path.is_file():
            tmp = path.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "25",
                    "--max-time",
                    "180",
                    "--max-filesize",
                    "44000000",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            require(sha(tmp) == digest, f"Review changed public input for {key}")
            tmp.replace(path)
        require(sha(path) == digest, f"Changed cached GSE101859 input for {key}")
        paths[key] = path
    return paths


def roster(files):
    """Validate GEO genotype, specimen, protocol, SRA and recount3 keys jointly."""
    with gzip.open(files["geo"], "rt") as f:
        rows = [row for row in csv.reader(f, delimiter="\t") if row]

    def field(key, prefix=""):
        (values,) = (r[1:] for r in rows if r[0] == "!Sample_" + key and r[1].startswith(prefix))
        require(len(values) == 10, f"Unexpected record count for {key}")
        return values

    require(
        field("organism_ch1") == ["Mus musculus"] * 10
        and field("source_name_ch1") == ["mouse primary tumor"] * 10
        and field("characteristics_ch1", "strain") == ["strain: C57BL/6"] * 10
        and all("Skin samples were homogenized" in s for s in field("extract_protocol_ch1", "Skin"))
        and all("4-hydroxytamoxifen" in s for s in field("treatment_protocol_ch1")),
        "Review study identity and tissue",
    )
    labels = ["WT"] * 5 + ["KO"] * 5
    names = [f"{label}{i % 5 + 1}" for i, label in enumerate(labels)]
    geno = field("characteristics_ch1", "genotype")
    gsm = field("geo_accession")
    title = field("title")
    srx = [s.split("=")[-1] for s in field("relation", "SRA:")]
    require(
        geno == [f"genotype: Braf CA/+; PTEN fl/+; Cre; RhoJ {g}" for g in ["+/+"] * 5 + ["-/-"] * 5]
        and title == [f"RhoJ {g} rep {i % 5 + 1}" for i, g in enumerate(labels)]
        and gsm == [f"GSM{2717318 + i}" for i in range(10)]
        and srx == [f"SRX{3033803 + i}" for i in range(10)],
        "GEO identity check failed",
    )
    specimens = pd.DataFrame(
        {"sample": names, "group": labels, "gsm": gsm, "title": title, "genotype": geno, "srx": srx}
    )
    runs = pd.read_csv(files["runs"], sep="\t", keep_default_na=False)
    qc = pd.read_csv(files["qc"], sep="\t")
    r = runs.merge(qc, on=["study", "rail_id", "external_id"], validate="1:1")
    require(
        len(qc) == len(runs) == len(r) == r.external_id.nunique() == 20
        and r.sample_acc.nunique() == 10
        and r.study.eq("SRP113541").all()
        and r.library_layout.eq("paired").all()
        and r.library_strategy.eq("RNA-Seq").all()
        and r.run_total_spots.eq(r["star.number_of_input_reads_both"]).all()
        and r.run_total_bases.eq(200 * r.run_total_spots).all(),
        "Run and instrument counts disagree",
    )
    links = []
    for x in specimens.itertuples():
        m = r[r.sample_name.eq(x.gsm)].sort_values("external_id")
        require(
            len(m) == 2
            and m.sample_acc.nunique() == 1
            and m.experiment_acc.eq(x.srx).all()
            and m.sample_title.eq(x.title).all()
            and m.sample_attributes.str.contains(x.genotype.split(": ")[-1], regex=False).all(),
            f"Check sample {x.gsm}",
        )
        for y in m.to_dict("records"):
            links.append(
                {
                    "gsm": x.gsm,
                    "sample": x.sample,
                    "group": x.group,
                    "srx": x.srx,
                    "srr": y["external_id"],
                    "srs": y["sample_acc"],
                    "pairs": y["run_total_spots"],
                    "mapped_pairs": int(y["star.all_mapped_reads_both"]),
                    "mapped_percent": y["star.%_mapped_reads_both"],
                    "auc": y["bc_auc.all_reads_all_bases"],
                    "mitochondrial_pct": y["aligned_reads%.chrm"],
                }
            )
    links = pd.DataFrame(links)
    require((links.auc > 0).all() and links.srr.is_unique, "Run coverage")
    sums = links.groupby("gsm", sort=False)[["pairs", "mapped_pairs", "auc"]].sum()
    specimens = specimens.join(sums, on="gsm")
    specimens["mapped_percent"] = 100 * specimens.mapped_pairs / specimens.pairs
    return specimens, links


def gene_matrix(files, links, samples):
    y = pd.read_csv(files["genes"], sep="\t", comment="#", index_col=0)
    gt = pd.read_csv(files["gtf"], sep="\t", comment="#", header=None)
    require(len(gt) == len(y) == 55421 and gt[2].eq("gene").all(), "Unexpected M23 feature set")
    genes = pd.DataFrame(
        {
            "gene": gt[8].str.extract(r'gene_name "([^"]+)"', expand=False),
            "gene_id": gt[8].str.extract(r'gene_id "([^"]+)"', expand=False),
            "gene_type": gt[8].str.extract(r'gene_type "([^"]+)"', expand=False),
            "chrom": gt[0],
        }
    )
    genes["unique_symbol"] = ~genes.gene.duplicated(keep=False)
    require(
        not genes.isna().any().any()
        and y.index.is_unique
        and y.columns.is_unique
        and set(genes.gene_id) == set(y.index)
        and set(y.columns) == set(links.srr)
        and set(FOCUS) <= set(genes.gene[genes.unique_symbol]),
        "Annotation, run or target mismatch",
    )
    y = y.loc[genes.gene_id, links.srr].to_numpy()
    require(y.dtype.kind in "iu" and np.min(y) >= 0, "Invalid coverage sums")
    # Assure the closest technical profile is the other run of each library.
    c = np.corrcoef(np.log2(1 + 1e6 * y / links.auc.to_numpy()).T)
    np.fill_diagonal(c, -1)
    links["mate_r"] = c[np.arange(20), np.arange(20) ^ 1]
    links["nearest_is_mate"] = c.argmax(1) == (np.arange(20) ^ 1)
    require(links.nearest_is_mate.all(), "Review discordant paired runs before use")
    bases = y.reshape(len(y), 10, 2).sum(2)
    require(
        np.array_equal(bases.sum(1), y.sum(1))
        and np.array_equal(links.auc.to_numpy().reshape(10, 2).sum(1), samples.auc),
        "Aggregation failed",
    )
    return genes, bases


def log_delta(values):
    return values[:, 5:].mean(1) - values[:, :5].mean(1)


def test(values):
    """All 252 five-versus-five assignments. Count ties in both tails."""
    choices = list(combinations(range(10), 5))
    weights = np.full((len(choices), 10), -0.2)
    weights[np.arange(len(choices))[:, None], choices] = 0.2
    y = values @ weights.T
    d = np.abs(log_delta(values))
    require(np.allclose(np.abs(y[:, 0]), d) and np.allclose(y, -y[:, ::-1]), "Permutation order")
    p = (np.abs(y) >= d[:, None] - 1e-12).mean(axis=1)
    require(p.min() >= 2 / 252 and p.max() <= 1, "Exact reference probability")
    return p


def bootstrap(values):
    """Central 95% of all 5^10 resamples using multiplicities of count patterns."""
    k = np.array([np.bincount(v, minlength=5) for v in combinations_with_replacement(range(5), 5)])
    counts = np.array([math.factorial(5) // math.prod(map(math.factorial, row)) for row in k])
    freq = np.outer(counts, counts).ravel()
    require(len(k) == 126 and freq.sum() == 5**10, "Bootstrap multiplicities")
    result = []
    for v in values:
        dif = np.subtract.outer(k @ v[5:], k @ v[:5]).ravel() / 5
        order = dif.argsort()
        cuts = np.searchsorted(np.cumsum(freq[order]), np.array([0.025, 0.975]) * freq.sum())
        result.append(dif[order[cuts]])
    return np.array(result)


def marker_sensitivity(genes, bpm, samples):
    """Post hoc sensitivity to the imbalance in sex-chromosome transcripts.

    These strata are expression summaries, not verified sex metadata. Match the
    pooled proportions in both groups. Preserve the observed 4:3 and 1:2 splits
    for all 105 permutations. Do not apply to X- or Y-linked outcomes.
    """
    for g in ("Xist", "Eif2s3y", "Ddx3y", "Uty"):
        index = genes.index[genes.gene.eq(g)].item()
        samples[g] = bpm[index]
    female_pattern = (samples.Xist > 10).to_numpy()
    require(
        np.array_equal(female_pattern, (samples[["Ddx3y", "Eif2s3y"]] < 1).all(axis=1)),
        "Ambiguous sex-chromosome transcript patterns",
    )
    samples["marker_stratum"] = np.where(female_pattern, "Xist-high", "Y-marker-high")
    strata = [np.flatnonzero(~female_pattern), np.flatnonzero(female_pattern)]
    ko = samples["group"].eq("KO").to_numpy()
    nko = [int(ko[idx].sum()) for idx in strata]
    require([len(idx) for idx in strata] == [7, 3] and nko == [3, 2], "Review marker strata")
    labels = list(product(*(combinations(idx, n) for idx, n in zip(strata, nko, strict=True))))
    weights = np.zeros((len(labels), 10))
    for i, draws in enumerate(labels):
        for idx, selected in zip(strata, draws, strict=True):
            share = len(idx) / 10
            weights[i, idx] = -share / (len(idx) - len(selected))
            weights[i, list(selected)] = share / len(selected)
    observed = np.flatnonzero(((weights > 0) == ko).all(axis=1)).item()
    use = ~genes.chrom.isin(["chrX", "chrY", "chrM"])
    perm = np.log2(1 + bpm[use]) @ weights.T
    genes.loc[use, "log2_marker_std"] = perm[:, observed]
    focus = genes.gene.isin(FOCUS)
    focused = perm[focus[use]]
    genes.loc[focus, "p_marker_std"] = (np.abs(focused) >= np.abs(focused[:, [observed]]) - 1e-12).mean(
        1
    )
    genes.loc[focus, "q_marker_std"] = bh(genes.loc[focus, "p_marker_std"])
    require(len(labels) == 105 and np.allclose(weights.sum(1), 0), "Check constrained permutation")


def contrasts(genes, bases, samples):
    bpm = 1e6 * bases / samples.auc.to_numpy()
    log = np.log2(1 + bpm)
    # Composition sensitivity. Median ratios among genes positive in all tumors,
    # re-centered to the geometric mean of the original coverage denominator.
    positive = bpm[(bpm > 0).all(1)]
    factors = np.median(positive / np.exp(np.log(positive).mean(1, keepdims=True)), axis=0)
    factors /= np.exp(np.log(factors).mean())
    samples["relative_median_factor"] = factors
    genes["positive_samples"] = (bpm > 0).sum(1)
    # Genotype-blind coverage filter for genome-wide multiplicity.
    genes["tested"] = (bpm >= 1).sum(1) >= 5
    genes["wt"] = bpm[:, :5].mean(1)
    genes["ko"] = bpm[:, 5:].mean(1)
    genes["fold"] = div(genes.ko, genes.wt)
    genes["log2"] = log_delta(log)
    genes["log2_median_ratio"] = log_delta(np.log2(1 + bpm / factors))
    genes["log2_small_offset"] = log_delta(np.log2(0.1 + bpm))
    leave = np.column_stack(
        [
            log[:, [j for j in range(5, 10) if i != j]].mean(1)
            - log[:, [j for j in range(5) if i != j]].mean(1)
            for i in range(10)
        ]
    )
    genes["omit_min"] = leave.min(1)
    genes["omit_max"] = leave.max(1)
    target = genes.gene.isin(FOCUS)
    use = genes.tested | target
    genes.loc[use, "p"] = test(log[use])
    genes.loc[genes.tested, "q"] = bh(genes.loc[genes.tested, "p"])
    genes.loc[target, "q_focus"] = bh(genes.loc[target, "p"])
    marker_sensitivity(genes, bpm, samples)
    profiles = pd.concat([genes[["gene", "gene_id"]], pd.DataFrame(bpm, columns=samples.gsm)], axis=1)
    pos = [genes.index[genes.gene.eq(g)].item() for g in FOCUS]
    focus = genes.iloc[pos].copy()
    focus[["boot_low", "boot_high"]] = bootstrap(log[pos])
    # Independent scalar replay on the ten selected rows, including the low-coverage target.
    for j in pos:
        obs = genes.log2.iat[j]
        signs = []
        for group in combinations(range(10), 5):
            signs.append(sum(log[j, i] * (1 if i in group else -1) for i in range(10)) / 5)
        require(
            math.isclose(signs[-1], obs, abs_tol=1e-12)
            and np.mean(np.abs(signs) >= abs(obs) - 1e-12) == genes.p.iat[j],
            "Focused contrast replay failed",
        )
    selected = set(PANEL + FOCUS + ["Xist", "Ddx3y", "Eif2s3y", "Uty"])
    targets = []
    for j in genes.index[genes.gene.isin(selected) & genes.unique_symbol]:
        for x in samples.itertuples():
            targets.append(
                {
                    "gene": genes.gene.iat[j],
                    "gene_id": genes.gene_id.iat[j],
                    "sample": x.sample,
                    "gsm": x.gsm,
                    "group": x.group,
                    "coverage": bases[j, x.Index],
                    "auc": x.auc,
                    "bpm": bpm[j, x.Index],
                    "log2p1": log[j, x.Index],
                }
            )
    return profiles, pd.DataFrame(targets), focus


def exon_audit(files, links, samples):
    """Check residual Rhoj RNA by principal transcript intervals, never by protein."""
    coords = {}
    with gzip.open(files["exon_gtf"], "rt") as f:
        for row in f:
            if 'transcript_id "ENSMUST00000055390.5"' not in row:
                continue
            key = re.search(r'recount_exon_id "([^"]+)"', row)[1]
            number = int(re.search(r"exon_number (\d+)", row)[1])
            require(
                'gene_name "Rhoj"' in row and 'tag "appris_principal_1"' in row and key not in coords,
                "Check principal Rhoj interval",
            )
            coords[key] = number
    require(sorted(coords.values()) == list(range(1, 6)), "Incomplete principal transcript annotation")
    rows = {}
    with gzip.open(files["exons"], "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            key, data = line.split("\t", 1)
            if key.startswith("chromosome"):
                order = pd.Index(data.strip().split("\t"))
                require(order.is_unique and set(order) == set(links.srr), "Exon run identifiers")
                ix = order.get_indexer(links.srr)
            if key in coords:
                x = np.array(data.split(), dtype=np.int64)[ix].reshape(10, 2).sum(1)
                require(key not in rows or np.array_equal(x, rows[key]), "Inconsistent duplicate exons")
                rows[key] = x
    require(set(rows) == set(coords), "Missing principal exon")
    out = []
    for key, number in sorted(coords.items(), key=lambda t: t[1]):
        bpm = 1e6 * rows[key] / samples.auc.to_numpy()
        out.append(
            dict(
                exon=number,
                interval=key,
                wt=bpm[:5].mean(),
                ko=bpm[5:].mean(),
                fold=bpm[5:].mean() / bpm[:5].mean(),
                **dict(zip(samples.gsm, bpm, strict=True)),
            )
        )
    return pd.DataFrame(out)


def main():
    files = inputs()
    samples, links = roster(files)
    genes, bases = gene_matrix(files, links, samples)
    profiles, targets, focus = contrasts(genes, bases, samples)
    exons = exon_audit(files, links, samples)
    # A directional check on the authors' selected list. Same samples, not independent evidence.
    subset = pd.read_csv(files["subset"], index_col=0).rename_axis("gene").reset_index()
    require(len(subset) == 50 and subset.log2FoldChange.gt(0).all(), "Check authors' selected set")
    subset = subset.merge(
        genes.loc[genes.unique_symbol, ["gene", "gene_id", "log2", "fold"]],
        on="gene",
        how="left",
        validate="1:1",
    )
    n_compared = int(subset.log2.notna().sum())
    n_positive = int(subset.log2.gt(0).sum())
    print(f"Selected list, same sign {n_positive} / {n_compared} unique exact M23 symbols")
    print(samples.to_string(index=False))
    print(focus.to_string(index=False))
    print(exons.to_string(index=False))
    paths = [
        tab("ko_" + name, df)
        for name, df in [
            ("genes", genes),
            ("profiles", profiles),
            ("targets", targets),
            ("focus", focus),
            ("samples", samples),
            ("runs", links),
            ("exons", exons),
            ("selected", subset),
        ]
    ]
    finish(
        "knockout",
        paths,
        [Path(__file__)],
        cache=list(files.values()),
        publication=PUB,
        geo="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE101859",
        recount="https://research.libd.org/recount3/reference/transform_counts.html",
        urls={k: url for k, (url, _) in PUBLIC.items()},
        cohort="GSE101859 / SRP113541. Braf CA/+ Pten fl/+ Cre, WT vs constitutive Rhoj knockout. "
        "Primary mouse melanoma tissue in skin homogenates. Five tumors per genotype, no pairing.",
        design="Public genetic comparator. The global genotype can affect both tumor and host. "
        "Composition and tumor stage may differ. This does not replicate a treatment contrast.",
        scale="recount3 M23, GRCm38. Sum gene base coverage over both paired-end runs per GEO sample. "
        "BPM = 1e6 times coverage divided by summed bc_auc.all_reads_all_bases. "
        "Not length adjusted. No molecule or protein estimates.",
        statistics="Equal tumors. wt and ko are linear means, fold is ko/wt when defined. "
        "log2 is KO minus WT of mean log2(1+BPM). Also use offset 0.1 and median ratios. "
        "Omit one tumor at a time. Focused intervals cover the central 95% of the exact "
        "empirical tumor bootstrap distribution resampled within arms. Small n limits coverage.",
        inference="Assuming tumors exchangeable under a null of no genotype association, exact p is the "
        "fraction of all 252 allocations with an absolute mean log contrast at least as large. "
        "BH q over genes with BPM >=1 in at least five tumors, q_focus separately over all ten "
        "exploratory targets including low coverage. No mouse-level test of local study labels.",
        marker_sensitivity="Post hoc marker strata. Xist >10 BPM and Eif2s3y and Ddx3y below 1 BPM "
        "in one WT and two KO tumors. Sex metadata are unverified. Reweight the strata to pooled "
        "shares of 30% and 70% for the log2 estimates. Hold observed group sizes fixed within strata "
        "for 105 assignments, exact tests and BH over ten targets. Tiny strata limit interpretation.",
        exon_audit="Follow-up after residual gene-level RNA. GRCm38 one-based inclusive intervals of "
        "ENSMUST00000055390.5, duplicates checked then counted once. Overlaps with other "
        "transcripts preclude isoform assignment. Signal does not imply intact protein.",
        selected_check="GEO supplies a selected 50-row positive fold list. Direction is inferred from "
        "published Foxc2 elevation. Only unique exact M23 names are matched. The data "
        "come from the same study. Differences in alignment and scaling are expected.",
        focus=FOCUS,
        runs=len(links),
        tumors=len(samples),
        features=len(genes),
        tested=genes.tested.sum(),
        selected_matched=n_compared,
        selected_agree=n_positive,
        min_mate_r=links.mate_r.min(),
        unique_name_features=genes.unique_symbol.sum(),
        permutations=252,
        bootstrap_draws=5**10,
    )


if __name__ == "__main__":
    main()
