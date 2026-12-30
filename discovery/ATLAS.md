# A second anatomical reference from additional skin sections

This sensitivity analysis asks which spatial patterns recur around blood
endothelial **centroids** in other samples from the same [Steele skin
atlas](https://cellatlas.io/spatial-skin-atlas). The nearest annotated
endothelial cell provides an alternative anatomical landmark. It gives no
information on the exact vessel edge, continuity, lumen, flow or transport.
All comparisons are exploratory. They leave the [Stage I decisions](../results/decision.json)
and [formal Stage II plan](../configs/biology.yaml) intact.

## Samples and coordinates

The [selection script](atlas_data.py) uses the signed Stage I metadata, the
[Stage II inventory](../biology/EXTENSION.md) and [archived raw centroid
tables](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788).
It requires the hAtlas v1.1 panel, fresh-frozen tissue, the lower back/buttock
site category and a barcode-plus-coordinate link to the stated atlas sample.
It excludes level conflicts, recorded donor holds, psoriasis stem conflicts,
technical repeats and all regions used for the 20 original method A sections.
Only the triad screen includes donors already in the method A study. Those
donors are summarized separately.

| Group | Donors | Samples | Matched atlas observations |
|---|---:|---:|---:|
| Additional AD triads | 3 | 9 | 100,782 |
| Additional AD remission samples | 4 | 8 | 121,430 |
| Additional psoriasis samples | 2 | 5 | 51,970 |
| Subtotal, donors absent from the method A study | 9 | 22 | 274,182 |
| Additional AD triads from previously seen donors | 3 | 9 | 148,206 |

AD means atopic dermatitis. Triads include lesional, non-lesional and week
12 labels. Remission samples include past- and never-lesional labels. The
psoriasis samples include lesional and non-lesional labels. This mixed set
supports within-sample anatomical comparisons only. It cannot identify an
effect of treatment, timing, disease, site or severity. The project contains
no independent clinical verification of these visits. A published stem
conflict excludes one non-lesional psoriasis block. Week 8, relapse and
pre-recurrence samples fall outside this screen.

Across 27 regions with 614,620 raw segmented cells, 422,388 of 422,395
observations in the intended samples matched barcode and both coordinates
rounded to 0.001 µm with Euclidean error at most 0.001 µm. Four incidental
matches outside the approved region–sample links were excluded. No labels
were inferred for unmatched raw cells. Atlas filtering can select tissue or
cell types differently. Spatial matching cannot recover the missing cells.
Four regions contained two samples each. Distances use only observations
matched to the same sample. There is no automatic assignment of unanchored
tissue in a shared region.

## Landmarks and interpretation

The [distance calculation](atlas_position.py) finds the nearest VE1, VE2,
VE3 (including VE3 APLN+) or VE4 centroid within each sample. The full atlas
annotation pertains to an individual segmented cell. An atlas VE3 assignment
at the closest anchor does not establish that an entire profile is a venule.
The nearest keratinocyte or sweat gland centroid gives an epithelial proximity
proxy. There is no registered compartment mask, depth map or wall on these
additional samples. Intravascular and extravascular positions cannot be
distinguished reliably. Cell fractions are conditional on the observed
denominator labels and do not estimate density per tissue area.

These donors come from the same published study. Shared handling, technology,
label transfer and run-level shifts could drive a recurrent finding. The extra
samples check reproducibility across tissue, donors and landmark definitions.
Independent data, an orthogonal cell readout and adjudicated vessel anatomy
would strengthen interpretation.

## Eight exploratory contrasts

Our [analysis script](atlas.py) specifies the full family and [statistical
routines](atlas_stats.py) before estimation. These choices are exploratory.
They do not implement either frozen clinical endpoint.

1. Restrict to the same sample and connected island of atlas observations,
   joining neighbors up to 40 µm apart. We censor a nearest centroid on
   another island without assigning the cell to a more distant one. Many
   biological boundaries can still be traversed by this graph. The analysis
   requires the nearest epithelial centroid to be farther than 20 µm.
2. Compare cells within (0, 25] µm against (45, 85] µm of the closest blood
   endothelial centroid. In the other contrast, keep only distances in (0, 45]
   µm and compare VE3 against VE4 nearest neighbors, excluding VE1, VE2 and
   exact distance ties.
3. Match within fixed 250 µm squares and epithelial-distance bands with upper
   bounds of 50, 100, 200 µm and infinity. Also match VE3 and VE4 cells by
   centroid distance with upper bounds of 15, 30 and 45 µm. All distance bins are
   right-closed. No cases with a missing epithelial reference were present.
4. In each contrast, measure T cells among immune cells, immune cells in the
   combined immune and fibroblast pool, T cells in that pool, and F3 FRC-like
   cells among fibroblasts. These use the [same annotation rules](labels.py)
   as the main study. The F3 group uses only the exact F3 FRC-like label. A
   combined F2/3 designation contributes to fibroblast counts without
   entering the F3 numerator.
   F3 is a transferred cell state, with no direct CCL19 test in this analysis.
   Every requested label was present in each additional sample.
5. For eligible left and right denominator counts $a_s,b_s$ in stratum $s$,
   use overlap weight $w_s=a_sb_s/(a_s+b_s)$. Both standardized fractions
   use these identical weights. Empty or one-sided strata receive zero
   weight. Zeros in outcome counts are retained. Require total weight of at
   least 5 per sample, equivalent to 20 denominator cells with perfect balance.
   Average eligible samples within donor, then donors equally. Each proportion
   uses the support of its own denominator. Consequently the two standardized
   component fractions generally do not multiply to the direct T-cell fraction.
6. Use a two-sided exact donor sign test, excluding ties within $10^{-12}$.
   Apply Holm adjustment across all eight tests, including related outcomes.
   This family covers only this atlas check. The 95% intervals resample whole
   donors with replacement 20,000 times (seed 989230), using percentiles of
   the mean difference. They are descriptive intervals for an average. The
   test compares the chances of positive and negative signs. Neither the
   small sample nor the shared acquisition runs support precise population
   inference. Four runs span the nine donors. All four runs agreeing would
   give a minimum two-sided sign probability of 0.125 at the run level.

### Results in the nine additional donors

The [aggregate results](../results/discovery/atlas.json) give contributing
samples, common support, coded donor values, the three new-donor groups,
previously seen donors and all sensitivity variants. Differences and intervals
are in percentage points. The fractions refer to standardized cell composition.

| Comparison | Outcome / denominator | Samples | Left % | Right % | Difference (95% interval) | Positive | Raw p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Near vs far | T / immune | 21 | 46.67 | 35.95 | +10.73 (8.10, 13.46) | 9/9 | 0.0039 | 0.03125 |
| Near vs far | Immune / pool | 22 | 58.21 | 32.70 | +25.52 (22.16, 28.97) | 9/9 | 0.0039 | 0.03125 |
| Near vs far | T / pool | 22 | 27.51 | 12.58 | +14.93 (13.41, 16.58) | 9/9 | 0.0039 | 0.03125 |
| Near vs far | F3 / fibroblasts | 22 | 21.67 | 2.56 | +19.11 (16.31, 21.84) | 9/9 | 0.0039 | 0.03125 |
| VE3 vs VE4 | T / immune | 21 | 46.42 | 45.27 | +1.15 (−5.62, 6.60) | 6/9 | 0.5078 | 1 |
| VE3 vs VE4 | Immune / pool | 21 | 51.72 | 47.80 | +3.92 (0.78, 7.76) | 8/9 | 0.0391 | 0.15625 |
| VE3 vs VE4 | T / pool | 21 | 24.32 | 21.84 | +2.48 (−0.53, 5.64) | 6/9 | 0.5078 | 1 |
| VE3 vs VE4 | F3 / fibroblasts | 20 | 19.96 | 17.17 | +2.79 (0.85, 4.95) | 7/9 | 0.1797 | 0.5391 |

Cell types segregated more consistently by radial position than by nearest
endothelial subtype. T-cell representation increased even when restricting
the denominator to immune cells. The F3 radial gradient concerns atlas labels
and may partly reflect their definition. It cannot independently confirm a
chemokine mechanism. These are correlated patterns in the same samples.
None of the subtype differences passed family correction. Weak evidence for
a VE3–VE4 contrast leaves open a role for endothelial state or other features
poorly represented by the nearest centroid.

The radial contrasts kept their positive mean across 125 and 500 µm blocks,
a half-block shift on both axes, stricter epithelial exclusion (>40 µm), a
5 µm exclusion around endothelial centroids, alternative distances (20, 40
and 80 µm) and single-sample regions. Leaving out one run yielded +10.05 to
+11.05 points for T / immune and +18.04 to +20.14 for F3 / fibroblasts.
Removing shared regions changed the T / immune sign in one donor, leaving
eight positive. The VE3–VE4 T / immune contrast changed sign with the 125 µm
grid, the shifted grid and the single-sample restriction. Requiring the two
closest blood endothelial cells within 45 µm to agree on VE3 or VE4 reduced
T / immune support to six donors. These checks describe sensitivity only.

## Verification and reproduction

The [calculation check](atlas_verify.py) recomputed the first two blood
endothelial distances and closest epithelial distance by direct pairwise
comparison in all 138,453 immune and fibroblast cells. The maximum
discrepancy was zero. It also refitted each of the 248 sample contrasts
by subtracting the stratum exposure mean before fitting a linear model.
The maximum absolute difference in estimated proportions was below
$3\times10^{-16}$. The [verification record](../results/discovery/atlas_verify.json)
checks aggregation, sign tests, bootstrap intervals and multiplicity across
the eight planned atlas contrasts. These are computational checks on the
same observations.

From the repository root on HPC3 with the original study files present,
run each command after the previous job succeeds.

```bash
sbatch --parsable --wait visual_review/review.sbatch -m discovery.atlas
sbatch --parsable --wait visual_review/review.sbatch -m discovery.atlas_verify
sbatch --parsable --wait visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_atlas*.py
```

The first job rechecks the metadata ledger, creates all centroids in memory,
and writes the aggregate record. Its input digest covers the private raw
files and release manifests without disclosing the linkage. The second job
reads those same inputs and the sealed first record. The public tests read
only the code, synthetic examples and aggregate outputs.

The initial linkage and coordinate checks ran as CPU jobs 60828400 and
60828518. The analysis ran as 60828535 and verification as 60828610.
Development tests ran as 60828435, 60828487, 60828499, 60828521 and
60828543. The final atlas suite passed all 19 tests as 60828623.
