# Stage II exploratory anatomy

[Open the spatial findings](../reports/index.html#biology) · [Inspect tissue](../reports/index.html#dx-tissue) · [Compare positions](../reports/index.html#dx-order) · [Check epithelial context](../reports/index.html#dx-context) · [Review every comparison](../reports/index.html#dx-family) · [Get the estimates](../results/discovery/effects.tsv)

## Question and scope

Given the original Stage I blood profiles from geometry A, which cells occupy the tissue nearest the wall? Do composition and molecular signal vary with the state of individual endothelial profiles? These computations treat the segmentation as fixed. They are exploratory, separate from the [planned patient analyses](../biology/README.md). The [eligibility decision](../runs/biology/admissibility.json) is unchanged. No clinical contrasts, treatment effects or independent anatomical readings are inferred here.

The [source study](https://www.nature.com/articles/s41591-026-04738-3) already describes perivascular T cells, F3 fibroblasts and CCL19. [Whole-mount skin imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC3961477/) localized T cells and macrophages around dermal vessels, and the [human fibroblast atlas](https://www.nature.com/articles/s41590-025-02267-8) describes an F3-like population in a superficial perivascular niche. Our contribution is quantitative. No claim of discovery priority is intended. This analysis adds distance estimates with local tissue controls, comparisons within an assigned profile and tests of how much more is learned from a reconstructed wall. It uses registered data from [BioImage Archive S-BIAD3788](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788) and the [skin atlas](https://cellatlas.io/spatial-skin-atlas). See the [cell-label audit](LABELS.md), [additional donors](ATLAS.md), [follow-up analyses](ATLAS_EXTRA.md) and [fluorescence checks](PROTEIN.md) for retrieval, measurement and sampling details.

## How to read the findings

The 20 held-out sections cover eight donors and two tissue scans. The analysis includes 127,177 assigned non-input cells and 4,755 profile fragments across 58.69 mm² of eligible exterior tissue. Atlas identities were available for 94,126 assigned cells. D1 through D8 are study-specific codes, with the same mapping across the discovery tables and tissue illustrations. Several visits and conditions can contribute to one donor. Neither cells nor profiles count as independent replicates.

- **Immune balance.** In the exploratory family, T cells accounted for 14.4 percentage points more of the immune and fibroblast pool at 0–20 than at 40–80 µm from a blood profile. The macrophage share of immune cells fell 10.5 points, even though both cell densities rose. A post hoc comparison using only T cells and macrophages gave 76.9% T cells near and 63.5% far, a difference of +13.4 points (95% donor interval +6.9 to +21.1). All eight donors agreed, but the two scan means were +5.0 and +21.8 points. The nine additional donors gave +17.3 points with endothelial centers. A cell type's share and its absolute density answer different questions.
- **Stromal position.** Near the wall, the F3 fibroblast share was 19.9 points higher and CCL19 detection in fibroblast candidates identified without CCL19 rose 14.3 points. In the post hoc analysis of 1,234 profiles with both populations within 40 µm, F3 cells averaged 6.1 µm closer than other fibroblasts. They were closer in 67.4% of weighted comparisons (64.7–70.1%). At additional-donor endothelial centers this was 70.0%. T and F3 radial positions overlapped. F3 cells more often had nearby T cells or macrophages in the wall data. Among fibroblasts with either, the T-cell share was similar (−0.2 points, −4.3 to +2.7). An independent recruitment mechanism remains unestablished.
- **Tentative regional pattern.** Farther from epithelium, the near-minus-far contrast in F3 share was 15.5 points larger (12.8–18.3) and the additional donors gave +20.7 points. Both F3 and other fibroblast densities changed, and the ratio of fold enrichments in the wall data was 1.10 (0.54–1.65). When all four groups had to be in the same 250 µm square, the difference weakened to +3.8 points (−4.2 to +11.5) in six donors. Repeating the original weights on those seven sections gave +15.0 points. The analogous local estimate in seven additional donors was +10.2 points (+3.9 to +16.5). This post hoc pattern is sensitive to scale and cannot establish dermal depth or a mechanism.

**Weaker leads and controls.** The T-cell share in the immune and fibroblast pool was 5.0 points higher near profiles with detectable SELE, SELP or ICAM1 in a source cell. With 108 strict profile pairs, the difference in near-minus-far T density was +3 cells/mm² (−220 to +235). Ranking the busiest fifth of profiles after local randomization recovers much of the observed T-cell concentration. For CCL19-positive versus negative fibroblasts, requiring comparable profile, wall distance and RNA yield reduced the difference in T-cell neighbor prevalence. Much of this reduction also occurred on the smaller subset without extra matching. Prioritize the first two patterns for independent validation.

Additional atlas donors provide a separate check of proximity to endothelial cell centers. They share the original technology and annotation. The measurements cannot establish incremental value of exact walls. Protein fluorescence has weak cell specificity. Image examples include a near-median window and an intentionally enriched non-overlapping window per donor. They are for inspection only. Do not show this unblinded material to independent readers.

## Design and audit trail

The [search plan](plan.json) and [source fingerprints](../runs/discovery/plan.json) were recorded after inspecting assay information and before summarizing the 18 wall-based comparisons. The plan was informed by the source publication. This is an exploratory search. No new test was registered as confirmatory.

1. Replay geometry and mask assignment using [space.py](space.py). Interior, unresolved and censored positions are withheld. Each exterior point is assigned at most once. Distances are continuous at cell centroids and sampled at 1 µm pixel centers for area. Omit all blood input calls from outcomes.
2. Link cells via [core.py](core.py). Compute [radial, profile-state and stromal comparisons](contrasts.py) on common support. Stratum weights are `n1*n0/(n1+n0)`. Both arms receive identical weights. A section contributes only if its total overlap weight reaches 5, or 1 for the same-profile fibroblast contrast. The [top-fifth statistic](focal.py) reranks profiles in every local randomization, including zero-count profiles.
3. Average sections equally within donor and donors equally across people. The [donor estimates](../results/discovery/donors.tsv) include section counts and matched cell counts. Use a two-sided exact sign test after removing ties and report BH and Holm over all 18 tests. The smallest possible p with eight donors is 0.0078125. Nine comparisons have BH q below 0.05 and none pass Holm. Percentile intervals use 20,000 donor bootstrap draws conditional on the estimated maps. They omit reconstruction and selection uncertainty. Two scans cannot resolve batch effects.
4. Check [distance summaries](../results/discovery/bands.tsv) and [sensitivity estimates](../results/discovery/sensitivity.tsv). The [independent replay](verify.py) checks all primary section estimates, donor reductions, sensitivity summaries and both conditional nulls. [Molecular positions](molecules.py), [profile pairing](adhesion.py) and the [post hoc analyses](posthoc.py) are descriptive checks prompted by the observations. These are separate from the 18 tests. The nine additional donors and two protein stains have their own stated families. Shared assay effects and exploratory selection remain important.
5. [Check exact positions](area_check.py) by replaying every supported 1 µm center against the individual contour segments. There was no duplicate tissue or band assignment error. Of 121,235,669 genic Q20 molecules, 70 were outside the native images and none of these were CCL19, CD3E or CD3G. Exclude them before indexing spatial data. Retain all original per-cell counts, including 64 assigned molecules with invalid positions. The [native-coordinate RNA check](TRANSCRIPTS.md) includes 23,354,127 eligible molecules, with 4,306,912 unassigned. Marker shares can change because the numerator, denominator or both change. These data share the cell study's assay.
6. The [within-profile analysis](ordering.py) uses its [post hoc design](ordering_plan.json). For two cell types within 40 µm of a common exterior, give each type pair a win, loss or half win in a radial tie. Verify the rank sum by comparing every pair. Weight eligible profiles by count overlap and combine sections by donor. Repeat for 45 µm around a shared annotated endothelial center in the nine additional donors. The [second check](neighbors_plan.json) asks whether the composition of cells in a 30 µm disk around each fibroblast differs within a shared profile and 10 µm distance band. [Its code](neighbors.py) compares cell counts from a spatial tree against direct distances. Disks can overlap and the conditional proportions require nonempty disks. [Results](../results/discovery/neighbors.json) include the 20 and 40 µm checks, alternative radial matching and separate RNA-defined fibroblast analysis.
7. The [epithelial distance check](context_plan.json) was motivated by the primary depth sensitivity. Compare 20 < distance < 150 µm with finite distance ≥150 µm from an epithelial mask. Require both local near–far contrasts within each section, then subtract the first from the second. [Repeat with centroids](ATLAS_CONTEXT.md) in separate donors. [Scale checks](context_scale.py) use ratios of donor-averaged matched fractions, preserving the four fractions in every bootstrap draw. Report undefined draws explicitly and avoid pseudocounts. The density calculation includes zero cell counts and uses all qualifying tissue within the paired sections. The [joint spatial check and selection replay](CONTEXT_LOCAL.md) show all settings, support losses and the original estimates in the same sections. Epithelial landmarks can include skin appendages. No extra p-values were assigned.
8. [Gallery code](gallery.py) creates crop-local markers and image planes. Data in [views.npz](../results/discovery/views.npz) are ordered as 16 fields × 5 planes × 224 rows × 224 columns. [Metadata](../results/discovery/views.json) describe plane order and scaling. The last plane encodes excluded positions, interior and the four exterior bands with values 0 through 5. Distances and positions in the marker arrays are in tenths of a µm. Zero as the last marker value means no owner contour is visible in the crop.

## Reproduction on HPC3

Run from the project root in an authorized checkout with the Stage I frozen inputs, original masks and private tissues needed by [geometry](../biology/README.md). To **view or rebuild only the HTML**, use the [reporting guide](../reporting/README.md). That step uses aggregate evidence and the packaged illustrations and requires no raw patient data or network retrieval.

For a new analysis run use a separate working copy to retain the original receipts. The CPU wrapper loads the cluster module and the project environment. Each array task handles one section except where indicated. Start with [RNA labels and their audit](LABELS.md), then run the following stages in order. Stop if any stage fails.

```bash
set -e
sbatch --parsable --wait --array=0-19%12 --mem=9G visual_review/review.sbatch -m discovery.space
sbatch --parsable --wait --array=0-19%9 --mem=9G visual_review/review.sbatch -m discovery.space --variants
sbatch --parsable --wait --array=0-19%12 --mem=5G visual_review/review.sbatch -m discovery.section
sbatch --parsable --wait --mem=4G visual_review/review.sbatch -m discovery.summary
sbatch --parsable --wait --mem=8G visual_review/review.sbatch -m discovery.verify
for analysis in molecules posthoc adhesion
do
  sbatch --parsable --wait --array=0-19%8 --mem=6G visual_review/review.sbatch -m discovery."$analysis"
  sbatch --parsable --wait --mem=4G visual_review/review.sbatch -m discovery."$analysis" --summary
done
```

Run the [additional atlas analysis](ATLAS.md) and [post hoc checks](ATLAS_EXTRA.md), then the [protein acquisition and verification](PROTEIN.md). Follow the sections below in order. The last array is by donor.

```bash
set -e
sbatch --parsable --wait --cpus-per-task=5 --mem=24G --time=00:40:00 visual_review/review.sbatch -m discovery.area_check
sbatch --parsable --wait --array=0-19%5 --mem=6G visual_review/review.sbatch -m discovery.transcripts
sbatch --parsable --wait --mem=5G visual_review/review.sbatch -m discovery.transcripts --summary
sbatch --parsable --wait --array=0-19%6 --mem=6G visual_review/review.sbatch -m discovery.ordering
sbatch --parsable --wait --mem=8G visual_review/review.sbatch -m discovery.ordering --extra
sbatch --parsable --wait --mem=5G visual_review/review.sbatch -m discovery.ordering --summary
sbatch --parsable --wait --array=0-19%10 --mem=7G visual_review/review.sbatch -m discovery.context
sbatch --parsable --wait --mem=5G visual_review/review.sbatch -m discovery.context --summary
sbatch --parsable --wait --mem=10G visual_review/review.sbatch -m discovery.atlas_context
sbatch --parsable --wait --mem=4G visual_review/review.sbatch -m discovery.context_scale
sbatch --parsable --wait --cpus-per-task=4 --mem=10G visual_review/review.sbatch -m discovery.context_local
sbatch --parsable --wait --cpus-per-task=4 --mem=10G visual_review/review.sbatch -m discovery.context_selection
sbatch --parsable --wait --array=0-19%12 --mem=5G visual_review/review.sbatch -m discovery.neighbors
sbatch --parsable --wait --mem=9G visual_review/review.sbatch -m discovery.neighbors --extra
sbatch --parsable --wait --mem=5G visual_review/review.sbatch -m discovery.neighbors --summary
sbatch --parsable --wait --array=0-7%6 --mem=7G visual_review/review.sbatch -m discovery.gallery
sbatch --parsable --wait --mem=4G visual_review/review.sbatch -m discovery.gallery --summary
sbatch --parsable --wait visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests
sbatch --parsable --wait --time=01:30:00 visual_review/review.sbatch reporting/build.py
sbatch --parsable --wait visual_review/review.sbatch reporting/check_links.py
sbatch --parsable --wait --time=01:30:00 visual_review/review.sbatch reporting/portable.py
```

Keep the private caches under `runs/cache/discovery/` and the acquired data under their original access controls. The numerical results can be checked using the aggregate outputs and the [report input verifier](../reporting/anatomy.py). New retrievals and job identifiers can change run metadata. Rebuild every dependent receipt when its inputs change. Preserve all frozen Stage I and clinical records.
