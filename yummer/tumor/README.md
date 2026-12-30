# Tumor-rich tissue in two YUMMER1.7 sections

[Open the mouse analysis](../../reports/yummer.html#ym-tumor) or [the complete report](../../reports/index.html#yummer). The [aggregate estimates](../../results/yummer/tumor/contrasts.tsv) compare resistant minus sensitive. Keep both pages, receipts, screenshots, derived data and cache on authorized storage. They contain information from the private slides. The main report is tracked by Git. Do not push these materials.

## Question and scope

Does the resistant section have more predicted blood vessel wall per unit tumor-rich area? Profile anchors per mm² and multicell evidence are secondary outcomes. The [region plan](plan.json) follows the first whole-section comparison. It preceded within-region vascular measurements. The [additional checks](checks.json) followed the initial results. The [nearby patch analysis](fragmentation.json) is a subsequent check of sensitivity to small detection gaps. We have one sample per label. The spatial blocks, 1:1 field matches, transcript draws and reference pools are diagnostics within the observed material. They supply no biological replication, population p-value or causal effect.

## Reproduce the analysis

Run the [whole-section pipeline](../README.md) through `yummer.verify` first. From the repository root on HPC3 set `YUMMER_ROOT` to the approved Xenium run folder containing the original workbook and region directories. Use the same project environment. The wrapper sources `scripts/env.sh` on the standard CPU partition with XHX_LAB. Use a fresh output tree for a new dataset. Keep previous verified versions of the private outputs before an intentional rebuild. The first two calls download public references from NCBI if absent. All specimen analysis is local.

```bash
set -eo pipefail
umask 077
test -d "$YUMMER_ROOT"
test -s results/yummer/verification.json
export YUMMER_ROOT
mkdir -p runs/cache/yummer/logs runs/cache/yummer/tumor/ref results/yummer/tumor
sbatch --parsable --wait --array=0-5%2 yummer/run.sbatch yummer.tumor.fetch
sbatch --parsable --wait yummer/run.sbatch yummer.tumor.skin
sbatch --parsable --wait --array=0-8%7 --mem=16G yummer/run.sbatch yummer.tumor.matrices
sbatch --parsable --wait --array=0-3 --mem=16G yummer/run.sbatch yummer.tumor.pilot_clusters
sbatch --parsable --wait yummer/run.sbatch yummer.tumor.discover
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.tumor.domains
sbatch --parsable --wait yummer/run.sbatch yummer.tumor.domains freeze
sbatch --parsable --wait yummer/run.sbatch yummer.tumor.challenge
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.tumor.molecule_audit
sbatch --parsable --wait --array=0-1 --mem=14G yummer/run.sbatch yummer.tumor.measure
sbatch --parsable --wait --array=0-6 --mem=14G yummer/run.sbatch yummer.tumor.measure stress
sbatch --parsable --wait yummer/run.sbatch yummer.tumor.spatial
sbatch --parsable --wait --array=0-39%8 --mem=14G yummer/run.sbatch yummer.tumor.equalize
sbatch --parsable --wait --array=0-1 --mem=14G yummer/run.sbatch yummer.tumor.spread
sbatch --parsable --wait yummer/run.sbatch yummer.tumor.pairs
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.tumor.fragmentation
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.tumor.export
sbatch --parsable --wait --mem=14G yummer/run.sbatch yummer.tumor.verify
sbatch --parsable --wait visual_review/review.sbatch -m pytest -q -p no:cacheprovider yummer reporting/test_mouse.py
sbatch --parsable --wait --cpus-per-task=8 --mem=32G --time=01:30:00 --export=ALL,ARBOR_SCREEN_WORKERS=7 visual_review/review.sbatch reporting/build.py
python3 -B reporting/check_links.py
```

The common score and boundary are defined without reading vascular outcomes. The initial assay, overall vessel findings, expression and DAPI were known. `domains freeze` records the two panels, shared thresholds and masks in `boundary.json` and the section folders. Do not tune the boundary to the observed vascular difference. The mask is an RNA proxy including stroma, and it may vary with tumor state. Verify viable tumor, dermis, necrosis and artifacts independently by registered histology.

## Source materials and measurements

1. [GSE208205](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208205) provides six public whole-tumor count matrices from GSM6338762 through GSM6338767. The proxy labeling follows the Bmp2/Ptprc contrast in [Savage et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10527747/). We cluster and classify cells ourselves. [GSE129218](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE129218) supplies five-week skin backgrounds, with nine-week skin held out. We reserve [GSM2945922](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM2945922) for a separate challenge. No treatment status from these studies is used to estimate resistance.
2. `matrices.py` aligns mouse symbols. `pilot_clusters.py` generates public discovery clusters plus exploratory summaries of the specimens. `discover.py` uses the public references for its rank screen. The 12 primary and 35 alternative genes are disjoint and exclude positive vascular markers. `challenge.py` reports gene coverage and draws 500 pools of 35 cells per reference group. Pools can share cells. This check lacks independent spatial ground truth.
3. `domains.py` aggregates the local signature in 100 µm disks sampled every 25 µm. The shared area-weighted split gives both sections equal mass. Cleanup removes small islands and fills small supported holes. An included square contributes only its actual supported pixels. `measure.py` intersects the 1 µm blood-only Method A output with each region. A profile contributes all of its shape to its original anchor, but only wall pixels within the region contribute to coverage. Counts use area as the exposure. The outside complement in the sensitive section is too small for a comparison of adjacent skin.
4. `spatial.py` estimates overlap-weighted contrasts, spatial resampling ranges, sensitivity to an unusual band of nuclear signal, and worst-case bounds for inclusion of disputed 100 µm groups. `pairs.py` matches features without using wall or profile outcomes. `equalize.py` subsamples counts with fixed outlines then retraces both whole sections. `molecule_audit.py` and `spread.py` use raw Q20 coordinates, including unassigned molecules. For the proximity curves both endpoints must lie in the selected region. In `contrasts.tsv`, distance columns refer to the nearest wall in the full section. The two proximity definitions can differ near a boundary.
5. `fragmentation.py` counts groups of nearby 2D patches under four vascular rules, two region definitions and three original cell thresholds. At each of six separation limits it groups pixels by minimum Euclidean distance and counts connected groups once, preserving the original mask. It adds no wall area. The verifier repeats the analysis with boundary pixels, a spatial tree and single linkage. The 288 rates are in the two sample-specific `fragmentation.tsv` files and the interactive grouping graph.
6. `export.py` produces native-coordinate outputs and an aligned atlas overlay. `verify.py` checks previous receipts, matrices, reference sources, masks, the measurements and spatial diagnostics. It invokes `summary.py` and signs a selected list of results. `reporting/tumor.py` independently reconciles areas, profile locations and matched fields from the compressed display planes. See the [reporting guide](../../reporting/README.md) for the final receipts, screenshots and secure loopback route.

## Files in results/yummer/tumor

- `verification.json` identifies the validated analysis, predecessor, scripts, report inputs and local artifacts. `contrasts.tsv` records each denominator, contrast direction, units and support for 55 analyses. Weighted rows use the effective field count where available. Field matching averages rates with equal weight per pair. Listed areas describe support.
- `reference.json`, `reference.tsv`, `localization.tsv`, `boundary.json` and `bounds.tsv` describe the region choice. `blocks.tsv`, `omissions.tsv`, `position.tsv`, `fields.tsv`, `matching.tsv`, `pairs.tsv`, `weighted.tsv` and `equalized.tsv` record spatial and technical checks. `decomposition.tsv` reconciles the section and within-region results.
- Per sample, `territory.geojson` gives the exact primary tissue intersection in original µm coordinates. `territory_grid.tsv` gives the 25 µm grid and scores. `profile_membership.tsv` links profile IDs to the primary boundary. Overlay it with the earlier profile table and `walls.geojson`. `territory_groups.csv` is keyed to the original cell IDs. The labels record the region containing each centroid. They do not identify cell type. Desktop import has yet to be tested. Keep these files on the authorized filesystem. They are excluded from the loopback server.
- The per-sample `measured.tsv`, `sensitivity.tsv`, `molecules.tsv` and `spread.tsv` record the underlying measurements. Inside the interactive atlas the resistant image alone is rotated 90° counterclockwise. All reported field coordinates use the original image system.

