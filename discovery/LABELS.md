# Cell identities and RNA evidence for the exploratory study

[Aggregate measurements](../results/discovery/labels.json) · [Interactive report](../reports/index.html) · [Extraction](labels.py) · [Verification](label_audit.py) · [Tests](tests/test_labels.py)

**The 20 archived method A test sections contain 344,696 segmented cells.
278,510 have a verified link to an atlas label.** These are full section input
counts across eight donors, before vascular, tissue or distance restrictions.
A verified link establishes which label accompanied a given cell in the atlas.
It does not establish that the label is biologically correct. These diagnostics
do not clear the [original qualification decision](../results/decision.json).

## What the labels mean

The [published dataset](https://doi.org/10.1038/s41591-026-04738-3) links the
[raw archive](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788)
and [processed skin atlas](https://cellatlas.io/spatial-skin-atlas).
The worker uses the signed Stage I subset of the atlas observation table,
specifically `lvl5_annotation` in `Validation_dataset`. It recomputes the link
using the native barcode and both centroid coordinates rounded to 0.001 µm.
The final Euclidean separation must also be at most 0.001 µm. Any ambiguous
match, changed retained row, changed annotation, inconsistent group count or
unexpected atlas sample fails verification against the frozen crosswalk.
The maximum observed regional discrepancy was below 10⁻¹² µm.

Fourteen raw regions contained 346,264 segmented cells. The original section
masks and component assignments retained 344,696. The worker verifies native
coordinates, area and barcode against the Stage I inputs and prevents reuse of
a raw cell across components in shared regions. Of 278,586 regional atlas links,
278,510 survived the original component restrictions. There is no transfer to
a nearby cell or copy across levels.

The [original class map](../src/arborst/crosswalk.py) identifies T cells,
fibroblasts, dendritic cells and blood endothelium. The dendritic class includes
Langerhans cells. The broad myeloid group joins dendritic cells, macrophages,
monocytes and neutrophils. The immune group additionally includes T cells,
mast cells, other innate lymphoid cells, NK cells, B cells and plasma cells.
Pericytes include the mixed pericyte and vascular smooth muscle annotation.
These groups can overlap by construction. For instance, every atlas T cell
also belongs to the immune group.

**Use atlas identity only where `matched` is true.** Unmatched cells have a
missing `annotation` and false membership flags. Including those rows as known
negatives would bias composition. Coverage was 80.8% overall and ranged from
61.3% to 93.9% across sections. Matched cells averaged 385.8 assigned Q20
gene molecules per cell, compared with 11.9 for the 66,186 unmatched cells.
The summary reports the unmatched total in the assignment table. Selection
into the atlas is strongly associated with RNA yield.

## RNA definitions that exclude CCL19

Each worker checks the hAtlas_v1.1 panel for all 38 selected genes. It streams
the original transcript file once, retains genic molecules with quality value
at least 20, separates unassigned molecules and verifies the total count in
every raw cell. It also checks regional CCL19 totals against the earlier
independent count in the Stage I panel audit. Across all 14 regions there
were 108,252,082 assigned and 12,983,587 unassigned Q20 genic molecules.
The retained section inputs had 108,230,715 assigned molecules.

The following sensitivity rules were specified before the spatial analysis.
They avoid atlas membership, coordinates, CCL19 and the endothelial marker
panel. Neither rule uses a fitted threshold or imputes missing molecules.

- The T-cell rule requires at least one CD3E or CD3G molecule and at least
  two molecules in total across CD3E, CD3G, CD2, CD5, CD7 and CD247.
- The fibroblast rule requires a detected PDGFRA, DPT or PI16 transcript
  and detection of at least two distinct genes across PDGFRA, DPT, PI16,
  COL5A1, COL5A2 and CDH11. Any CD3E or CD3G detection excludes that cell.

| Rule | All positive | Positive with atlas link | Corresponding atlas class | Both positive | Atlas class among linked rule positives | Rule positive among atlas class |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T cell | 11,431 | 11,428 | 25,827 | 9,951 | 87.1% | 38.5% |
| Fibroblast | 31,256 | 31,028 | 46,405 | 23,088 | 74.4% | 49.8% |

The atlas transfer and marker rules reuse the same assay. Atlas annotations
may encode the gene or gene program being tested. The RNA gates select cells
with sufficient detected molecules and include some cells with discordant
atlas annotations. Their overlap measures agreement on a selected population.
Neither provides an independent reference for accuracy.

## Why cell assignment matters for CCL19

The 46,959 assigned CCL19 molecules occur in 15,552 input cells. Only 1,429
of these cells meet both fibroblast definitions. Grouping by the cell that
received the molecule gives the following mutually exclusive counts.

| Atlas label group | Cells with ≥1 CCL19 | Cells with ≥2 CCL19 | CCL19 molecules |
| --- | ---: | ---: | ---: |
| T cell | 4,213 | 2,179 | 13,145 |
| Fibroblast | 2,674 | 1,400 | 9,710 |
| Dendritic | 2,266 | 1,215 | 9,179 |
| Keratinocyte | 2,485 | 768 | 6,105 |
| Pericyte | 1,700 | 752 | 4,832 |
| Blood endothelial | 928 | 280 | 1,646 |
| Macrophage | 549 | 213 | 1,159 |
| Other immune | 222 | 87 | 464 |
| Smooth muscle | 22 | 2 | 26 |
| Other matched | 257 | 57 | 448 |
| Unmatched | 236 | 9 | 245 |

These pooled counts describe segmentation assignments. They cannot identify
the producing cell or prove a signaling mechanism. Potential explanations
include mixed local neighborhoods, segmentation spillover, labeling error and
true expression in several classes. An analysis of stromal RNA should examine
the stricter fibroblast intersection, molecule threshold and local transcript
yield. A lack of eligible fibroblasts leaves the positive fraction undefined.

## Reproduction and traceability

From the project root on HPC3, use the existing restricted Stage I cache and
run the following commands in order. The wrapper loads the cluster Miniconda
module and uses the XHX_LAB CPU account.

```bash
sbatch --parsable --wait --job-name=ar-dlabels --array=0-13%7 --cpus-per-task=2 --mem=6G --time=00:20:00 visual_review/review.sbatch -m discovery.labels
sbatch --parsable --wait --job-name=ar-dlcheck --cpus-per-task=2 --mem=6G --time=00:15:00 visual_review/review.sbatch -m discovery.label_audit
sbatch --parsable --wait --job-name=ar-dltest --cpus-per-task=2 --mem=5G --time=00:10:00 visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_labels.py
```

Slurm array 60828501 verified the raw files. Job 60828529 performed the
initial aggregate audit. Job 60828550 repeated it with the CCL19 assignment
table. Job 60828554 passed all eight tests. The 17 allocations consumed
388 allocated CPU-seconds.

For each section, the private Parquet file under `runs/cache/discovery/labels/`
uses an integer `cell_id` equal to the zero-based input row in
[the assignment loader](../biology/allocation.py). Join on both section and
integer ID. Coordinates use µm and areas use µm². Uppercase gene columns count
assigned Q20 molecules. The `q20` column counts all assigned Q20 gene molecules.
Each private region receipt records input and output SHA-256 digests. The public
aggregate binds the input and output manifests by digest and includes the
analysis source hashes. Preserve the private receipts and tables in the
authorized workspace.
