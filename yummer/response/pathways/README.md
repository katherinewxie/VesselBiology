# Exploratory pathway analysis in the two YUMMER sections

This directory contains methods and reproduction instructions for the [offline study report](../../../reports/index.html). The unit of observation is one post-treatment section per label. Positive changes indicate a higher RNA share in the resistant-labeled section (R) relative to the sensitive-labeled section (S). The labels alone cannot identify a treatment effect or a mechanism of resistance. Cell counts describe the sampled regions. The biological sample size remains one per label.

## Reproduce on HPC3

Start in the repository root with the verified YUMMER intake, expression matrices, tumor masks, and [response plan](../plan.json) in place. Both `yummer.response.cells` and `yummer.response.expression` must be current for both samples. The former supplies `cells.parquet` and `cells.json` in each sample's private cache. The latter supplies independent per-gene counts and rates in each sample's results directory. If rebuilding these, run the following **after** both upstream stages finish.

```bash
bash yummer/response/pathways/run.sh --reuse-public
```

This option reuses the checked public files and their mappings for the same Xenium panel. For the first run, or to rebuild the mappings, set `YUMMER_ROOT` to the authorized run directory containing both Xenium output directories and the study workbook. Then run

```bash
bash yummer/response/pathways/run.sh
```

The script submits XHX_LAB CPU jobs with Slurm, waits for each stage and stops on errors. Initial setup runs [fetch.py](fetch.py) and [references.py](references.py) to parse public data, downloading missing files to `runs/cache/yummer/response/pathways/`. Each file must match its pinned SHA-256. No private gene list or sample data enter these requests. Both options run [aggregate.py](aggregate.py) for two samples, [screen.py](screen.py) for three strata, [context.py](context.py) for the three strata and one lineage comparison, [verify.py](verify.py), then [tests](tests/test_pathways.py). Job logs are in the same restricted cache. Rerun the parent report pipeline after a new verified result.

## Inputs and pathway coverage

The [screen specification](plan.json) followed review of earlier cluster and tissue summaries and a coverage count. It preceded these pathway rankings. The [follow-up specification](followup.json) and additional [chromosome controls](locus_controls.py) were developed after seeing the screen. All are exploratory.

[Reactome release 99, Ensembl2Reactome_All_Levels.txt](https://download.reactome.org/99/Ensembl2Reactome_All_Levels.txt) was retrieved on 2026-12-24. See [Reactome downloads](https://reactome.org/download-data), the [data license](https://reactome.org/about/license) and [inference from human pathways](https://reactome.org/documentation/inferred-events). We kept distinct mouse Ensembl gene IDs attached to mouse pathways at any hierarchy level. Every retained annotation had the IEA evidence code for electronic inference. There were 1,855 pathway identifiers and 9,493 mouse genes. Exact, unversioned Xenium panel IDs linked 3,218 of the 5,006 measured genes. No symbol aliases or cross-species substitutions were used.

[Aggregation](aggregate.py) checks both cell order and cell identities, native coordinates, transcript counts and signed tumor regions. The primary region requires the cell centroid to lie within the locked mask and belong to the main tissue. The bulk pool includes every selected cell, including mixed or unassigned cells. The other pools use the exclusive tumor-like and myeloid marker labels. These labels can be sensitive to state, depth and RNA assignment between adjacent cells.

| Pool | S cells | R cells | Supported panel genes | Supported Reactome genes | Eligible pathways |
|---|---:|---:|---:|---:|---:|
| Bulk | 75,391 | 62,517 | 4,236 | 2,786 | 664 |
| Tumor-like | 56,809 | 32,677 | 3,876 | 2,596 | 645 |
| Myeloid | 2,895 | 4,815 | 2,904 | 2,052 | 566 |

The screen excludes the union of all gate and both territory-marker lists (89 genes), then requires 50 or more pooled S+R molecules per gene within a pool. A pathway must retain 10–100 genes and at least 20% of its full mouse membership. Membership stays fixed in sensitivity checks. Related pathways often contain the same genes. Coverage and eligibility differ by pool.

## Measures and ranking

- Each gene rate is 10,000 times its assigned molecules divided by all assigned genic molecules in the pool. The denominator retains marker counts. Gene change is `log2((R_rate + 0.05) / (S_rate + 0.05))`. The pathway effect is the median of member changes. The table separately gives the change in the sum of unregularized rates, which can be dominated by highly expressed members.
- Divide the supported Reactome background into 12 equal-count bins by mean S and R rate, with stable ordering of ties. Within each bin of size `n`, use the centered percentile `100 × (midrank − (n+1)/2) / n` of each gene change. A pathway's rank shift is its member mean. The reference variance of the **sum** is the sum over bins of `k(n−k)V/(n−1)`, where `k` is the member count in a bin and `V` is its population variance. Rank by absolute standardized displacement, keeping its sign.
- Jointly shuffle scores among the genes of each abundance bin 4,096 times. This leaves overlapping memberships intact and breaks gene co-regulation. `matched_exceed` counts shuffles whose absolute standardized score for that set was at least as large. `screen_exceed` counts those where any eligible set in the pool was at least that extreme. Neither count estimates between-mouse uncertainty. Zero exceedances means zero in this finite reference run.
- Recompute the median using each signed territory, equal weighting of cells with nonzero counts, and alternative offsets of 0.01 and 0.20. Drop each member individually and each occupied 400, 800 or 1,200 µm square individually from either section, holding the other section fixed. Four origins per width shift each axis by zero or half a square. Ranges indicate spatial sensitivity. These deletions cannot create biological replication.
- A stable candidate has at least two thirds of members aligned with the rank shift and concordant directions for every preceding check and the pooled member rate. Select at most three per direction by absolute standardized shift, skipping a candidate if at least half the smaller membership overlaps a previously selected one in that direction. Additional diagnostics vary the label gate, exclude a bright DAPI strip, compare the background of all supported panel genes and drop prior response readouts when at least five members remain. Every eligible pathway is retained in the full table.

## Follow-up checks

**Division and DNA repair.** Use cells with at least 50 genic molecules. Remove all division and synthesis matching genes from outcomes, then split [homology-directed repair](https://reactome.org/content/detail/R-MMU-5693538) by overlap with [cell cycle](https://reactome.org/content/detail/R-MMU-1640170). Calculate equal-cell mean rates, reweighting shared bins of depth alone, depth with combined cycle rate, depth with separate division and synthesis rates, or depth with detected marker counts. The bin cuts are in [followup.json](followup.json). Bins require at least five cells in each section. Each section contributes the same total fraction of weight to a bin in proportion to the smaller of its two cell counts. The balance table records cell counts, retained cells, common mass, effective sample sizes and weighted marker means. Conditioning on post-treatment expression can remove a biological difference and can leave residual imbalance. A smaller conditional RNA contrast supports overlap with proliferation. It cannot quantify repair function.

**Low-oxygen expression in a different melanoma model.** Use [GSE33607](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33607) B16-F10 cells. For each platform, keep probe rows with one unambiguous symbol and use the median of probes within each gene and array. For each of three experiments compare mean RMA values from three low-oxygen arrays with two controls, excluding chemical mimics. Require at least 1.5-fold induction on geometric average and 1.2-fold in each experiment, or reciprocal repression. In [GSE14727](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE14727), median-center each array's log2(GCOS+1) values. Compare one chronic and one cyclic hypoxia sample with the same normoxic baseline, omitting reoxygenated samples. Of 228 induced and 292 repressed symbols in the first study, 158 of 225 and 93 of 284 available in the second agreed in both comparisons. The repressed set has weaker external agreement. `*_both` requires this directional agreement. `*_strict` additionally omits prior response targets and all annotated cell-cycle genes. Transfer uses exact symbols and the same YUMMER support and exclusions as above, without requiring Reactome annotation. Cell culture and tissue differ. This comparison cannot establish tissue oxygen levels.

**Chromosomal distribution.** [GENCODE mouse M39](https://www.gencodegenes.org/mouse/releases.html) from the [UCSC mm39 tables](https://hgdownload.soe.ucsc.edu/goldenPath/mm39/database/) located 5,005 measured genes using stable Ensembl IDs with version suffixes removed. Use the span of transcripts on a single canonical chromosome, with zero-based starts and exclusive ends. Group genes by chromosome or by the 25 Mb interval containing their midpoint. Require 40 or 12 supported loci respectively. Calibrate families separately as above using all supported mapped loci. A second calculation subtracts the myeloid R/S log change from the tumor-like change for each shared gene. The control table extends this comparison to endothelial and stromal labels on chromosomes with at least 25 jointly supported genes. Strict contrasts remove the four genes that prompted inspection, cell-cycle genes and prior targets. An extra diagnostic subtracts each gene's chromosome median calculated from at least 30 supported genes outside the set. Co-regulation can produce regional RNA differences. No DNA dosage, mutation, clonality or sex inference follows from these data.

## Inspect and verify locally

Private outputs reside under `results/yummer/response/pathways/`. Keep all cache and results files within authorized storage.

| File | Contents and lookup |
|---|---|
| `summary.json`, `verification.json` | Selected results, balance, counts, provenance, run IDs, checks and input/output digests |
| `all.tsv`, `coverage.tsv` | Ranked sets and the complete catalog. Join on `stratum` and `id`. `panel_genes` lists measured members and `genes` lists supported members. |
| `genes.tsv`, `matched_rates.tsv` | All measured genes by stratum with exact Ensembl ID, raw counts, rates and changes, then conditional rates. Join on `stratum` and `gene`. |
| `followup.tsv`, `b16.tsv` | Follow-up sets, their individual members and effects, and both public contrasts by symbol. |
| `genome.tsv`, `loci.tsv`, `controls.tsv`, `locus_sensitivity.tsv` | Exact panel gene locations, chromosome and interval screens, within-gene lineage contrasts and chromosome-centered sensitivity. |

For a gene-level source audit, split the space-separated `genes` field from a given pathway row. Look up each member in `genes.tsv` for that stratum, then match its `ensembl` value and the pathway `id` to the first two tab-separated columns of the original Reactome release file. The private cache's `catalog.json` also lists every full mouse member under `sets[id].ids`. For public arrays, `b16.tsv` uses the exact platform symbol. Array accessions and inclusion are in `summary.json` under `public`. The pinned source URLs and hashes are in the two specifications.

The verifier independently matches pooled and equal-cell changes for all measured genes against the response expression ledger, replays the ranks and membership, checks weighted contrasts, and recalculates spatial deletions for the highlighted and follow-up sets. The test suite checks ties, exact reference variance, normalization, coarsened balancing, centroid-based spatial deletions and the result ledger when private outputs are present.
