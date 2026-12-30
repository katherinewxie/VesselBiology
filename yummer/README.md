# Yummer1.7 mouse blood-wall pilot

[Open the standalone report](../reports/yummer.html) or [the mouse chapter](../reports/index.html#yummer) on an authorized computer. Both files contain internal derived spatial data and nuclear image previews. Open the HTML directly in a recent browser with JavaScript and DecompressionStream. Keep both pages, receipts, screenshots and all mouse outputs private. Do not push them to an external remote. No raw input, barcode list or patient data are needed to view the pages.

[The analysis plan](plan.json) was written after inspection of the assay and workbook. It specifies the main area measurement, broad common bins, contrast direction, marker sets and intended checks. Continuous balancing, tighter pairs, disjoint positive genes and circular context checks explore residual differences observed during analysis. They have no confirmatory status. Each label refers to one observed region. The workbook does not establish a pairing or identify the experimental animals. The blood-only mouse application leaves the historical human studies and clinical eligibility decisions unchanged.

## Cdc42 family and wound repair

The [new study guide](gtpase/README.md) documents sample identification, analysis plans, follow-up tests and private HTML generation. Open the [GTPase results](../reports/yummer.html#gt) or the [skin gene explorer](../reports/yummer.html#gt-search). For a clean rebuild, use the analysis-only option for the response and perivascular workflows before generating the integrated edition.

## Within-tumor follow-up

Use the [tumor-rich tissue guide](tumor/README.md) after the whole-section verification below. It records the public RNA references, within-region controls, spatial sensitivities and blinded validation needs. The current report requires both signed measurement sets. It keeps this original whole-section analysis as context.

## Reproduction on HPC3

From the checkout root, export YUMMER_ROOT as the authorized directory containing the unmodified Xenium run and workbook. The two exact directory keys are `yummer_tumor` and `yummer_resistance`. The simulation-free analysis requires the project's locked environment and the archived Steele inputs for the marker deletion audit. Slurm jobs use XHX_LAB and source `scripts/env.sh`. Run the following in a fresh shell. Each array performs its elements in parallel. A failed job stops the sequence.

```bash
set -eo pipefail
umask 077
test -d "$YUMMER_ROOT"
export YUMMER_ROOT
mkdir -p runs/cache/yummer/logs results/yummer
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.prepare
sbatch --parsable --wait --array=0-31%8 yummer/run.sbatch yummer.infer
sbatch --parsable --wait --array=0-19%5 yummer/run.sbatch yummer.transfer
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.molecules
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.native
sbatch --parsable --wait yummer/run.sbatch yummer.compare
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.alternative
sbatch --parsable --wait --array=0-5 yummer/run.sbatch yummer.stress
sbatch --parsable --wait yummer/run.sbatch yummer.robust
sbatch --parsable --wait yummer/run.sbatch yummer.circles
sbatch --parsable --wait yummer/run.sbatch yummer.context_audit
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.evidence
sbatch --parsable --wait --array=0-1 yummer/run.sbatch yummer.views
sbatch --parsable --wait yummer/run.sbatch yummer.verify
# Continue with the commands in yummer/tumor/README.md for the report and tests.
```

See [reporting instructions](../reporting/README.md) for the HTML-only build, local viewing and the browser receipts. With verified outputs already present the final build does not need raw CRSP access. A data change requires rerunning the affected stages and verifying all inputs. Review the interpretation and assertions before applying the code to any other run.

## Audit trail

- `prepare.py` reads the two exact records, checks the panel, validates cell keys and counts and compares native, flipped and swapped nuclear coordinates with DAPI. The measured panel is shared. We use the official cell boundaries and the full nuclear table. The vendor scan area can contain substantial blank space. We derive the main tissue from all cell centroids with the unchanged ArborST tissue grid. Keep 4 µm bins within 35 µm of populated bins, apply a nine-bin elliptical closing, rasterize at 1 µm and retain the largest eight-connected component. Holes and tears count as tissue edges.
- `core.py` implements the measured mouse subset of the human Q20 rule. Missing markers have no measured values. `infer.py` uses the existing geometry implementation and validates the blood outputs. Primary predictions use the 8 µm gap in all eight held-donor choices. All geometry precedes tiling. A profile represents a connected 2D wall. The wall pixel nearest the component mean gives its single anchor. Total counts, direct support, inferred pixels and uncertain area are separate. No inner contour or network identity is assumed. `transfer.py` replays the frozen human sections with and without the three missing markers, with competing calls marked uncertain in both runs.
- `molecules.py` streams raw transcript records and checks the matrix marker counts per cell. `native.py` reconciles native segment labels, their areas and their overlap with the unbridged cell polygons. `evidence.py` checks additional marker expression, summarizes shapes and exports the cell labels, coordinate table and wall polygons. This corroboration has no independent truth labels.
- `tiles.py` and `compare.py` account for actual 1 µm wall area in each field, including pieces of crossing profiles. Counts use the unique anchor. Cell features are grouped by centroid. Fields are indexed from zero within each sample in ledger order. Shared weights give a common contribution to each tissue stratum proportional to the harmonic mean of the two areas. `balance.py` separately balances weighted field means. This conditions on potentially biological variation and changes the target populations. Effective fields equal 1 / Σw² and effective mm² equal 1 / Σ(w² / area in mm²) for normalized weights w. Neither measures independent replicates.
- `stress.py`, `robust.py`, `alternative.py` and `circles.py` change the links, marker evidence, supported tissue, context, weighting and field size. Thinning applies to the 15 call genes with a fixed seed. Spatial omission drops one 400, 800 or 1,200 µm block in either region before recomputing the contrast. Circular neighborhoods overlap only for estimating context. Unsupported combinations are missing. See the sample counts, calibration checks and limitations in the report.
- `views.py` encodes the complete tissue, uncertainty and labeled wall rasters. `verify.py` checks raw hashes, reconciles the location and area of every profile, recomputes estimates for all saved field weights and writes `results/yummer/verification.json`. Full source checks are separate from the smaller report-time ledger replay. Check the verification receipt before interpreting any files left by an interrupted run.

## Additional comparability checks

[The context audit](context_audit.py) follows [its own plan](context_plan.json), recorded after viewing the primary measurements and DAPI. The nuclear check ranks fields by mean DAPI inside the tissue mask for each section. It repeats area aggregation and mean balancing after dropping bright or dim fields.

The molecular comparison pools 4,946 genic features per eligible square after excluding the original 60 selected genes. It compares the square roots of normalized profiles by Euclidean distance divided by √2. Compare cases with equal molecule depth first, then all counts. Within-section neighbors must be at least 400 µm apart, and all comparisons enforce a 100 µm caliper on mean distance to the tissue mask edge. The more restrictive section-specific 90th percentile of within-section nearest distances sets the cross-section limit. This exploratory choice tests how well field matching is supported by the rest of the transcriptome. Genuine biological differences can also separate the sections.

The outputs under `results/yummer/` include `brightness.tsv`, the rank and count ledger `context_fields.tsv`, the distance ledger `context_nearest.tsv` and `context_audit.json`. The pair file `context_pairs.tsv` has only a header when the comparison admits no pairs. In that case no molecularly matched effect is reported.

## Local files

The aggregate `results/yummer/comparison.tsv` contains all 13 square-field designs and 14 outcomes, with values in both samples, the resistant minus sensitive difference, the difference unit and the resistant to sensitive ratio. It contains the actual area of fields with positive weight and separate effective field counts. The two HTML pages also embed this table for offline download.

The exchange polygons follow the 1 µm pixel grid exactly. [The exporter](outline.py) unions horizontal pixel runs and checks every exported shape after reading it back. The exported area includes any added wall pixels. Point contacts can produce multiple polygons in one profile. The outer contour length remains the measurement on the original Method A outline, which uses a 0.75 µm simplification tolerance. Do not interpret the boundary of the pixelated export as a smoothed perimeter.

Under `results/yummer/<sample>/`, `profile_table.tsv` has one row per component. Anchor coordinates are pixel centers in micrometres in the original Xenium image with x rightward and y downward. `walls.geojson` is a local image coordinate feature collection. Use the coordinate system specified in the file and preserve holes. Geographic software may misinterpret these coordinates. `cell_groups.csv` gives one exclusive group per vendor cell for the [Xenium Explorer cell group workflow](https://www.10xgenomics.com/analysis-guides/xenium-cell-type-annotation). Load each CSV only for its own region. The CSV was checked for barcode coverage. Its import into the desktop application has not been tested here.

`base/maps.npz` holds the integer profile IDs, direct polygon union before small-object filtering, uncertain mask and conditional openings. Use `ids > 0` for retained wall and `raw & (ids > 0)` for retained direct wall. `base/profiles.parquet` links the identifiers to source cells. `base/edges.parquet` records the link decisions. Full cell data, barcodes, source locations, original masks and the human section ledger are excluded from the loopback allowlist.

`results/yummer/fields.tsv` contains the field numerators, covariates and normalized weights. `design.json` and `balanced.json` contain all square-field estimates. `sensitivity.tsv`, `circles.tsv` and `influence.tsv` contain aggregate sensitivity checks. Columns prefixed with `s_` and `r_` refer to sensitive and resistant tissue. A wall delta is resistant minus sensitive in percentage points. A profile delta is in counts per mm². The eligible population and the unit of weighting change across designs. Do not use field variation to calculate uncertainty across mice.
