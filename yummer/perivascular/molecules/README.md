# Raw RNA near predicted YUMMER blood walls

This exploratory study compares one post-treatment sensitive section (S, `yummer_tumor`) and one resistant section (R, `yummer_resistance`). It asks where measured RNA is found. Tissue composition, RNA preservation and the layout and detection of the landmarks all affect the result. The primary counts include assigned and unassigned Q20 genic calls at their own locations. The tumor masks and predicted walls were previously built from RNA and segmentations. This check therefore avoids assigning the outcome to a cell, while retaining that dependence in the reference geometry. It cannot identify a source cell, distinguish luminal from abluminal locations, establish perfusion, measure oxygen or drug delivery, or attribute a difference to treatment.

The original exploratory choices appear in [plan.json](plan.json). The additional analyses in [followup.json](followup.json) were chosen after viewing the panel search and local summaries. The two sections do not estimate between-animal variation. All internal partitions are spatial diagnostics.

## Reproduction

Run from the repository root on HPC3 with access to both vendor folders, the signed YUMMER blood predictions, the frozen tumor territories and the earlier coordinates analysis, including its two private extraction receipts. The final reference checks require the parent study’s panels.tsv and expression.json from the cell-based gene summaries. Use the same environment as the previous study. The wrapper loads the cluster Miniconda module through `scripts/env.sh`, limits computational threads and disables bytecode. Restricted data must remain on the cluster.

```bash
set -eu
umask 077
test -d "${YUMMER_ROOT:?Set YUMMER_ROOT to the authorized Xenium run}"
export YUMMER_ROOT
folder=runs/cache/yummer/perivascular/molecules
mkdir -p "$folder"
options=(--parsable --account=XHX_LAB --kill-on-invalid-dep=yes --mem=18G --output="$folder/%x-%A_%a.log")
job=$(sbatch "${options[@]}" --job-name=pv-tests yummer/run.sbatch pytest -q -p no:cacheprovider yummer/perivascular/molecules)
for stage in extract measure shifts local screen followup audit spatial reference reference_pair verify
do
    tasks=(--array=0-1)
    case "$stage" in
        screen|spatial|reference_pair|verify) tasks=() ;;
    esac
    if [[ $stage == verify ]]; then tasks=(--wait); fi
    job=$(sbatch "${options[@]}" --dependency="afterok:${job%%;*}" --job-name="pv-$stage" "${tasks[@]}" yummer/run.sbatch "yummer.perivascular.molecules.$stage")
    printf '%s job %s\n' "$stage" "$job"
done
```

The two sections run in parallel. A failed stage can be restarted from its verified upstream products. The initial extraction authenticates the same parquet bytes consumed by Arrow. It checks all 5,006 genes by quality and assignment against the previous ledgers. A second scan in `audit.py` uses a different Arrow decoder, batch length, coordinate conversion and counting routine, compares every cached supported RNA position, and repeats band counts directly from the source. A SciPy Euclidean distance transform checks all pixels independently of OpenCV. The verifier also rechecks pair calipers, count totals, rates, interval centers, file hashes and exported table round trips. No stochastic simulation is used to replace observations.

## Reading the tables

All paths below are in `results/yummer/perivascular/molecules/`. The verification receipt has repo-relative SHA-256 dictionaries `inputs` and `files` for offline checks. The `cache` dictionary records the private upstream and intermediate artifacts. The `raw` dictionary gives the SHA-256 of each sample's vendor `transcripts.parquet`. No native coordinate table is exported. The summary lists the genes, audit counts and screen selection.

* **bands.tsv** gives marker counts, genic calls, tissue area in µm², rates per 10,000 genic calls and counts per mm². Coordinates are floored to the native 1 µm raster. Distance is the Euclidean separation between the outcome pixel center and the closest archived Method A wall pixel center on the full tissue. The 8 µm value is the method's gap parameter. The primary tumor mask restricts the outcome. The four primary bands are [0,25], (25,50], (50,100] and >100 µm. The fine design splits the nearest band into footprint, (0,10] and (10,25]. Exposure by six-band index 0 through 5 is in **exposures.tsv**.
* **gradients.tsv** compares near [0,25] with far (50,100] µm. The `fold` is the ratio of near to far rates per 10,000 genic calls. The `fold_area` uses counts per mm². Deltas subtract the far rate. A zero denominator gives a blank. A sparse flag means fewer than 20 marker molecules in either arm. Pooling sums counts before dividing. The field and matched estimates instead average local rates with common weights. Their counts and exposure columns still describe the unweighted support.
* **gradients.tsv** includes the outer `ring` (10,25], `inner` (0,10], `wall` footprint, `no_wall` (0,25] and `combined50` [0,50]. The `clean` design also removes uncertain pixels from the no-wall comparison. `uncertain10` and `uncertain25` exclude all locations within the named distance of uncertain pixels. The `multi` and `four` designs retain components with at least two and four source cells. `direct` uses only direct pixels inside accepted components. `clipped` restricts landmarks to the tumor mask. `inner100`, `panel_b` and `intersection` use alternate locked regions. `interior` uses the shift support.
* The assignment, nuclear and Q30 variants use their own genic denominator. The `exclude_calls` denominator omits 15 wall-selection genes. Technical controls are separate Q20 categories with the same areas and genic exposures as primary RNA. Probe, negative codeword and genomic controls have different origins. They indicate possible technical gradients and are never subtracted. The `tumor12` panel is a composition diagnostic.
* **support.tsv** reports fields or pairs, area and genic coverage in each arm, and balance. Field weights are proportional to the harmonic mean of the eligible near and far area in the same square. The effective number is the squared sum of weights divided by their sum of squares. Origin offsets are in µm. Matched estimates pair disjoint 25 µm tiles in the same 400 µm block, each contributing >half a tile and at least 1,000 genic calls to its arm. Center distance is at most 150 µm, depth ratio at most 1.25 and absolute tumor12 difference at most 50 per 10,000. The `density` variant omits the last criterion. Pairs maximize eligible matches, then minimize squared scaled caliper distances. The objective uses absolute log ratios for depth. Each pair has equal weight.
* **uncertainty.tsv** gives central 95% ranges over 3,000 independent, within-section resamples of contributing 800 µm squares. Fixed pair and field weights are preserved within squares. For `R_over_S`, the fold columns are ratios of gradients and delta columns subtract S deltas from R deltas. The block count belongs to each section's own rows. Finite draws are counted. **omissions.tsv** summarizes the range after dropping one contributing block, pooling omissions across four grid origins separately for each width. These are location sensitivities conditional on the observed sections and geometry.
* **shifts.tsv** compares the native gradient on tissue ≥201 µm inside the tumor domain with 16 translations at each radius. Positions and support stay fixed. The archived full distance map is sampled at translated points with no wrap. An `above` count is the number of finite translated ratios below the native ratio. There is no permutation p value.
* **screen.tsv** retains the entire descriptive search. `primary` and the alternative columns are R/S ratios of near/far genic gradients. Excluded genes have count records only. An eligible gene has ≥60 molecules per arm in both sections and ≥10 per arm in each checkerboard half. Consistency requires the same direction in both halves, Q30, the outer ring and the multi-cell alternative. Rank is by absolute log2 change among consistent genes. Selection and checks reuse the same tissue and do not control a false discovery rate.
* **distance_mix.tsv** reapplies common harmonic exposure weights in individual 1 µm distance shells within each arm. **context.tsv** compares rematching with additional RNA composition calipers. These post-screen analyses can alter support and condition on downstream biology. They provide sensitivity checks only. The pooled marker panels can overlap and do not measure a cell fraction.

* **reference.tsv**, **reference_gradients.tsv** and **reference_uncertainty.tsv** are post hoc checks using the same three gene lists as the cell analysis. [reference.json](reference.json) defines the scope. Here `primary` means pooled raw positions, `field200` denotes common-area weighting, and `matched` uses the fixed disjoint tile pairs. In the first table `outer` means the far arm. The `positive` and `negative` columns count genes for which the near-minus-far per-10k difference is higher or lower in R than S. Drop extrema omit one gene at a time. Only median gene log2 ratios use the 0.05 per-10k continuity offset from the comparator. The 52-gene induced program, 83-gene mitosis panel and 57-gene gamma program exclude their corresponding primary targets but share two genes across sets. These checks retain mixed tissue sources.

The project’s private YUMMER HTML workflow integrates the aggregate results and their scientific interpretation.
