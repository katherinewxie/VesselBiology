# Do the independent immune stains follow the radial pattern?

This is a measurement check in the original sections. Protein images are a second
modality from the same donors. The analysis assumes geometry A and uses its
existing valid tissue and cell assignment. It cannot qualify that geometry for
patient estimates. No treatment outcomes are analyzed.

## What the measurements support

**CD3e and CD45 fluorescence rose near reconstructed walls in all eight
donors. The images gave weak evidence for individual cell identity.** The
[aggregate measurements](../results/discovery/protein.json) cover 20
sections and 126,471 of 127,177 assigned centroids after excluding one
blood input cell. Of these, 42,524 near and 20,095 farther centroids
contributed on shared support across 1,995 strata.

| Difference in mean percentile points | CD3e | CD45 |
|---|---:|---:|
| Near (0, 20] minus farther (40, 80] µm | +13.12 | +12.41 |
| Donor bootstrap interval, 95% | +10.23 to +15.55 | +10.54 to +14.63 |
| Omit the first 5 µm | +10.48 | +10.61 |
| Match additionally on DAPI | +10.73 | +9.88 |
| Restrict to complete shift support | +12.95 | +11.99 |
| Same support, shift by 40 µm | +7.11 | +4.90 |
| Baseline AD lesions only, five donors | +10.47 | +11.21 |
| VE3 versus VE4 within 40 µm | +2.95 | +1.24 |
| Any adhesion transcript versus none detected within 40 µm | +1.25 | +2.93 |

For each marker the unadjusted sign test gave *p* = 0.0078125 and
the two-marker Holm value was 0.015625. DAPI itself increased by 11.05
percentile points. Even displaced measures retained a gradient, consistent
with broad regional differences in tissue or staining. The unshifted AUC
for separating atlas T labels by CD3e was 0.565. For RNA T calls it was
0.636, and for atlas immune labels by CD45 it was 0.539. On the subset
supporting all shifts, these AUCs were 0.558, 0.604 and 0.550 compared
with 0.582, 0.602 and 0.548 after displacement. The median section had
32.7% zero-valued CD45 pixels on registered tissue. These controls limit
the interpretation to regional fluorescence. They provide no independent
verification of immune-cell counts or the precise location of those cells.

### Why the cell-level check is weak

The two scans show **opposite patterns after a 40 µm shift**. In S1 every
label comparison scored higher after shifting the sampling positions. In
S2 every comparison scored higher at the original positions. The changes
are descriptive. Each scan contains a different set of four donors, so
scan effects and donor composition cannot be separated.

| Diagnostic | S1, 7 sections | S2, 13 sections |
|---|---:|---:|
| Measured non-input centroids | 63,715 | 62,756 |
| With atlas links | 46,177 | 47,512 |
| CD3e vs atlas T, AUC | 0.545 / 0.540 / 0.612 | 0.586 / 0.576 / 0.551 |
| CD3e vs RNA T, AUC | 0.627 / 0.602 / 0.629 | 0.646 / 0.606 / 0.575 |
| CD45 vs atlas immune, AUC | 0.527 / 0.540 / 0.567 | 0.551 / 0.560 / 0.530 |
| Near minus farther, CD3e / CD45 / DAPI, percentile points | +11.21 / +10.28 / +11.33 | +15.03 / +14.55 / +10.78 |
| Median fraction of registered tissue with zero CD45 | 31.5% | 33.2% |
| Range of section 90th percentile DAPI landmark errors, µm | 0.85–1.09 | 0.87–2.34 |

Each AUC row gives all eligible centroids, then the original positions on
common support, then the four shifts averaged on that same support. Only
the last two values are directly comparable. Sections receive equal weight
within each donor and donors receive equal weight within each scan. The
table can be reconstructed from the private `review.json` section records,
grouping `agreement` and `assays` by `unit.scan` and `unit.donor`.
No valid pixel in the three registered channels reached 65,535. DAPI
landmark precision checks the nuclear registration. It cannot verify that
each antibody cycle has the same alignment or that a centroid disk captures
the relevant cell membrane.

## Design

These rules refine the protein sensitivity in the [exploratory plan](plan.json).
They were specified while retrieving the image strips, before assessing either
immune stain. The primary comparison uses all cells assigned to supported blood
profiles except Stage I blood input calls. No atlas label is required for this
comparison. Compare centroids at distances in (0, 20] µm with those in
(40, 80] µm. A section's rank for each marker is the mid-distribution percentile
of its valid disk means among **all** assigned non-input centroids. Use the
average rank for ties and divide (rank − 0.5) by the number of observations. The
scale runs from 0 to 1. Multiply the reported differences by 100 for percentile
points. A contrast of 0.05 means five percentile points, with no direct
conversion to a cell count or a fold change.

Use common strata of connected support, 250 µm squares in Xenium coordinates
anchored at the coordinate origin, and distance to the epithelial proxy
binned at 50, 150, 300 and 600 µm. Values at each cut enter the higher bin.
Weight each stratum by the product of the two arm sizes divided by their sum.
Discard a section when these weights sum to less than five. Average section
contrasts equally within donors, then donors equally. Use two-sided donor sign
tests and Holm adjustment for the two markers. Use a 20,000-draw percentile
bootstrap at donor level, delete one donor at a time, and describe the two
scans and the baseline AD-lesional subset separately. No adjustment across
the atlas, RNA and protein families is implied by the two-marker adjustment.
Intervals are descriptive with very few donors.

For stratum $s$, let $n_s$ and $m_s$ count supported near and far
centroids and let $R$ denote the marker percentile. The section contrast is

$$
\Delta = \frac{\sum_s w_s (\bar R_{s,\mathrm{near}}-\bar R_{s,\mathrm{far}})}
{\sum_s w_s}, \qquad w_s = \frac{n_s m_s}{n_s+m_s}.
$$

Only strata containing both groups contribute. Because the analysis conditions
on centroid locations and weights local overlap, it cannot estimate immune
cell density per area. Fluorescence ranks also depend on staining, membrane
position, the abundance of neighboring cells and local autofluorescence.

Report the probability that a randomly chosen near-wall measurement exceeds
a farther measurement in the same stratum, with ties counting half. Use the
same overlap weights. Repeat the radial rank contrast using 2 and 6 µm disks,
omitting distances ≤5 µm, and additionally matching on within-section nuclear
stain quintiles. Compare with DAPI, a nonspecific nuclear stain, which can
itself reflect biological differences. Shift **only** the sampling locations
by 40 µm in each of four cardinal directions and average their rank contrasts.
Compare with the unshifted contrast restricted to that same complete subset.
This check probes local specificity. Shifted positions can still be near
vessels. They are neither randomized null draws nor biological negatives.

Separately, assess whether CD3e intensity tends to be higher for atlas T cells
and RNA T calls, and CD45 intensity for atlas immune cells. For each comparison,
calculate the probability that a positive label has higher fluorescence than a
negative label in the same section, with ties counting half (AUC). Use only
matched cells for atlas comparisons. Repeat against the shifted values with
common support. This checks correspondence with existing labels. It does not
establish sensitivity or specificity against a true cell identity.

Two further descriptive comparisons use cells within 40 µm. Compare
VE3-associated with VE4-associated profiles, and profiles whose blood source
cells have any assigned SELE, SELP or ICAM1 transcript with those that have
none detected. Match within component, 500 µm square, depth bin and 10 µm
distance band. Also match the number of input blood cells for the adhesion
comparison. The [cell analysis](contrasts.py) defines these profile labels.
The endpoint here is immune-protein intensity among all assigned non-input
centroids. No significance test was added for the profile comparisons.

## Images and support

The [retrieval code](protein_ranges.py) uses the original publicly archived
[S-BIAD3788](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788)
Akoya QPTIFFs. Level 1 has a pixel pitch of about 1.01 µm. Channel names,
orientation, offsets, file size and entity tags come from the pinned
headers and archive catalog. Reuse only verified strips. Keep the new
ranges and their receipts in a separate, private cache. No cell coordinates
or tissue labels are sent with the image requests.

An independent walk of the raw BigTIFF directories in both headers
confirmed the following zero-based image file directory (IFD) numbers.
The thumbnail at IFD 61 separates the 61 native and 61 half-scale planes.
CD3e occurs exactly once per level. The CD45RO plane was excluded.

| XML biomarker | XML name | Native IFD | Half-scale IFD |
|---|---|---:|---:|
| DAPI | DAPI | 0 | 62 |
| CD31 | ATTO 550 | 4 | 66 |
| CD45RO | Cy5 | 12 | 74 |
| CD45 | ATTO 550 | 16 | 78 |
| CD3e | Cy5 | 44 | 106 |

Both levels use 16-bit images. Header pixel pitches are 0.505345 and
1.010690 µm, respectively. The XML marks autofluorescence subtraction
as applied. Residual background remains possible. All 182 requested
strips matched the designated half-scale tile offsets and byte counts.

An initial multipart response contained a 201-byte XML error inside one
compressed CD3e tile despite the expected byte count. The original strip and
its receipt are preserved. The [tile audit](protein_tiles.py) attempted to
decode all 4,550 tiles and found one failure. Two independent single-range
repeats retrieved identical decodable bytes for the affected strip, both with
the original entity tag. The [checked reader](protein_checked.py) verifies
those two copies before using the first, checks strips for embedded error
messages, and rejects missing or conflicting evidence. The second extraction
covered all 20 sections. No interpolation of a missing tile was required.

The [measurement code](protein.py) replays registered CD31 exactly as a check
on the Stage I transform and bilinearly resamples CD3e and CD45 onto the same
1 µm grid. Measure raw intensity means within 4 µm of each Xenium centroid
without rounding its position. Require the pixel containing the centroid to
have valid registration and tissue, with at least 80% of the pixel centers in
the disk also supported. Missing support yields missing intensity. No hard
protein cell calls are made. Registration and antibody performance can vary
by marker. Local disks sample nearby fluorescence and may straddle more
than one cell or extend over a reconstructed wall.

The final audit matched all 344,696 input rows back to native centroids
by barcode and checked the atlas annotations against the archived
crosswalk. The geometry and protein tables preserved those row identities.
Among 126,471 eligible measurements, 93,689 had atlas labels. An independent
Mann–Whitney calculation reproduced every section AUC to within 10⁻¹².
For 32 sampled centroids per section, the audit separately inverted the
saved registration, decoded the original tiles, and interpolated the
pixel containing each centroid for each marker. All 1,280 values agreed
within the half-unit rounding error of the stored integer intensity.
These software checks cannot establish biological alignment.

## Reproduce on HPC3

From the project root use the original authenticated Stage I cache, together
with the [cell labels](LABELS.md), assigned method A
[geometry](space.py) and [analysis plan](../runs/discovery/plan.json).
These sequential commands use the standard CPU account and cap the largest
array at six simultaneous jobs. The second command retrieves the two public
channels once, checking the saved receipts on subsequent runs.

```bash
set -e
sbatch --parsable --wait --mem=4G visual_review/review.sbatch -m discovery.protein_ranges list
sbatch --parsable --wait --array=0-3 --mem=4G --time=02:00:00 visual_review/review.sbatch -m discovery.protein_ranges fetch
sbatch --parsable --wait --array=0-3 --mem=5G visual_review/review.sbatch -m discovery.protein_tiles --recheck
sbatch --parsable --wait --array=0-19%6 --mem=7G visual_review/review.sbatch -m discovery.protein
sbatch --parsable --wait --mem=7G visual_review/review.sbatch -m discovery.protein_review
sbatch --parsable --wait --mem=4G visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_protein*.py
```

The [statistical implementation](protein_stats.py) reuses the
[donor summaries](stats.py). The [verification step](protein_review.py)
independently recomputes the main disk support on 128 sampled centroids
per section, checks raw intensity means where supported, and re-estimates
the two primary contrasts using an independent grouping calculation.
The [public record](../results/discovery/protein.json) contains aggregate
results, source hashes and the digests of private manifests. The integer
links, registered planes, cell measurements and section-level records
remain under `runs/cache/discovery/protein/`. Execution metadata such as
job IDs changes with a new retrieval or extraction.

The final extraction and analysis ran as jobs 60828887 and 60828895.
All 19 protein tests passed in 60828911. Job 60828987 ran the independent
header, pixel, barcode and AUC checks using the private audit script
`runs/cache/discovery/protein/verify_controls.py`. The complete job list,
including failed diagnostics and retries, is in the adjacent `jobs.tsv`.
