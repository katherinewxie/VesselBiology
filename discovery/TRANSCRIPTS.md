# Do the vascular gradients depend on the RNA denominator?

[Measured aggregates](../results/discovery/transcripts.json) · [Analysis](transcripts.py) · [Tests](tests/test_transcripts.py) · [Interactive review](../reports/index.html)

This post hoc check revisits the same eight donors and 20 held-out sections
using method A. It tests the sensitivity of the descriptive gradients to cell
assignment, marker choice and spatial alignment. It adds no hypothesis tests
or patient estimates. The [Stage I qualification decision](../results/decision.json)
still applies.

## What the molecule locations show

**Both target fractions were higher near the reconstructed wall. Their
comparator genes showed different patterns.** Relative to broad RNA, CD3
increased while the CD68 and CD163 sum changed little after local
matching. CCL19 also increased, while the six fibroblast markers together
fell substantially. The larger CCL19 fraction therefore combines a
numerator increase with a comparator decrease. A change in cell
composition or expression of the reference genes could contribute.

| Marker share | Near | Farther | Difference in percentage points, 95% donor interval | Positive donors | Sections | Local strata |
|---|---:|---:|---:|---:|---:|---:|
| CD3E + CD3G among the four immune markers | 65.44% | 45.75% | +19.69 (+9.63 to +29.78) | 7/8 | 19 | 629 |
| CCL19 among CCL19 and the six fibroblast markers | 17.47% | 8.28% | +9.19 (+7.97 to +10.68) | 8/8 | 20 | 1,763 |

| Contributing raw target / marker counts | Near | Farther |
|---|---:|---:|
| CD3E + CD3G | 11,928 / 15,951 | 2,293 / 3,751 |
| CCL19 | 22,022 / 89,989 | 3,332 / 41,353 |

The fractions are averages over matched strata, sections and donors.
The counts are pooled for transparency. One section lacked the minimum
overlap weight for the CD3 analysis. No donor was lost from either
primary marker comparison.

### Rates against a broader RNA denominator

| Molecules per 10,000 non-input Q20 molecules | Unadjusted near / farther | Matched near / farther | Matched difference, 95% donor interval | Positive donors |
|---|---:|---:|---:|---:|
| CD3E + CD3G | 15.68 / 6.94 | 13.13 / 7.12 | +6.01 (+3.17 to +9.22) | 7/8 |
| CD68 + CD163 | 6.63 / 5.11 | 6.50 / 6.36 | +0.14 (−0.97 to +1.12) | 5/8 |
| CCL19 | 18.19 / 9.62 | 15.79 / 11.08 | +4.71 (+0.38 to +7.87) | 7/8 |
| Six fibroblast markers | 70.77 / 121.97 | 73.09 / 141.03 | −67.94 (−99.00 to −38.30) | 0/8 |

The 14 raw regions contained 121,235,669 genic Q20 molecules. Of the
23,354,127 non-input molecules in eligible exteriors at any distance,
4,306,912 were unassigned. The near and farther bands contained
11,803,592 and 3,809,870 molecules. Local matching retained 11,301,993
and 3,493,096 across 2,528 strata and all 20 sections. Each denominator
determines its own eligible strata and weights. Dividing two rows from
this rate table does not recover the matched marker share.

### How sensitive were the contrasts?

| Near minus farther, percentage points | CD3 share | CCL19 share |
|---|---:|---:|
| Omit first 5 µm | +20.08 | +8.48 |
| Also match the nearest profile | +17.93 | +8.63 |
| Leave one donor out, range | +16.00 to +23.16 | +8.56 to +9.54 |
| Scan S1 / S2 | +7.68 / +31.70 | +7.86 / +10.53 |
| Intact positions, restricted shift support | +11.07 | +14.70 |
| Average after moving 80 µm on that support | +1.69 | −0.94 |

- **CCL19** retained eight positive donors when any single comparator
  was omitted, with mean differences from +9.27 to +11.47 points. On
  the restricted shift support, 219 strata in 19 sections from eight
  donors remained. The interval was +12.15 to +16.95 points at the
  original positions and −2.52 to +0.91 points after displacement.
  These data support a local excess of CCL19 relative to the selected
  stromal transcripts. They do not identify which cell type produced it.
- **CD3** varied more by scan and marker choice. Each scan contains
  different donors. Omitting CD68 gave +19.17 points in eight donors,
  while omitting CD163 gave +8.92 in seven donors. The strict shift
  comparison retained only 46 strata in ten sections from six donors.
  Its intact interval was −4.01 to +26.59 points and its displaced
  interval was −0.77 to +3.81. This control leaves the precise spatial
  localization of the CD3 composition change uncertain.

## Which quantities are compared?

Each numerator counts individual Q20 gene molecules, including molecules
the segmentation left unassigned. A near location is in (0, 20] µm from a
supported blood profile exterior. A farther location is in (40, 80] µm.
The bands are disjoint. The first contrast is the fraction

$$
\frac{N_{CD3E}+N_{CD3G}}{N_{CD3E}+N_{CD3G}+N_{CD68}+N_{CD163}}.
$$

The second uses the [six fibroblast markers](labels.py) as a comparator

$$
\frac{N_{CCL19}}{N_{CCL19}+N_{PDGFRA}+N_{DPT}+N_{PI16}
  +N_{COL5A1}+N_{COL5A2}+N_{CDH11}}.
$$

These fractions describe transcript composition. Marker expression per
cell and detection efficiency vary. CD68 and CD163 incompletely represent
myeloid states. The six stromal genes can vary by fibroblast subtype and
occur in other cell types. CCL19 can have other sources. Its
[cell assignments](LABELS.md) span multiple classes. An increase in the
fraction could arise from a larger numerator or a smaller comparator.
For context, each sum is also expressed per 10,000 Q20 genic molecules
after excluding the 19 vascular input genes specified in
[the metadata](../src/arborst/metadata.py). This broader normalization
still cannot measure density per unit area, per-cell expression, secretion
or recruitment.

## Spatial design and uncertainty

The input is the [S-BIAD3788 archive](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788).
Each raw molecule retains its native Xenium XY location for the
[nearest exterior calculation](../biology/geometry.py). Only the support
mask and epithelial depth use the containing 1 µm pixel. The earlier
[RNA sensitivity](molecules.py) projected occupied pixel centers. Small
count differences at boundaries are expected. Both analyses reuse the
same underlying RNA assay and fixed anatomy. This check is independent
of assigning RNA to cells and of atlas identity.

Eligibility follows the [frozen allocation](../biology/allocation.py).
Restrict to viable registered dermis and a nearest supported exterior in
the same connected piece. Exclude interiors and molecules nearest a
censored profile. A stratum combines the connected component, a 250 µm
square anchored at the Xenium coordinate origin, and an epithelial
distance bin split at 50, 150, 300 and 600 µm. Values at each cut enter
the higher bin. For each stratum with both arms present, use

$$
w_s=\frac{n_{s,N}n_{s,F}}{n_{s,N}+n_{s,F}},\qquad
\Delta=\frac{\sum_s w_s (Y_{s,N}/n_{s,N}-Y_{s,F}/n_{s,F})}
{\sum_s w_s}.
$$

Here $n$ counts molecules in the chosen denominator and $Y$ counts
numerator molecules. The unadjusted rates pool each arm within a section
without spatial strata. Require summed overlap weight ≥5 for marker
fractions and ≥100 for broad RNA rates. Average eligible sections equally
within each donor, then average donors equally. The descriptive 95%
intervals use 20,000 whole-donor bootstrap draws with seed 583492.
Leave-one-donor ranges and scan means describe sensitivity to donor mix.
The intervals condition on reconstructed geometry, marker selection and
capture. Eight donors give limited precision. They do not account for the
exploratory search.

### Controls

- Omit the closest 5 µm, or retain all near molecules while also requiring
  the same nearest profile within the original local stratum.
- Remove one comparator gene at a time and recompute the marker metric,
  including its weights and eligible sections.
- Displace marker locations by 80 µm east, west, north or south. Keep the
  original stratum and require a supported exterior in the same connected
  tissue at all five locations, including the intact location. Retain
  strata with both arms in every placement. Use a single weight per
  stratum, the harmonic mean of the five original and displaced overlap
  weights. Compare the intact contrast with the average of the four
  displaced contrasts on this restricted support. Shifts can place
  molecules near other vessels. They measure sensitivity to local
  alignment without constituting a randomized null.

## Reproduction and verification

Run the following sequentially from the project root on HPC3 with the
original authenticated Stage I inputs. The launcher uses CPU account
`XHX_LAB`. The array uses at most five simultaneous workers.

```bash
set -e
sbatch --parsable --wait --array=0-19%5 --time=00:12:00 --mem=6G visual_review/review.sbatch -m discovery.transcripts
sbatch --parsable --wait --time=00:10:00 --mem=5G visual_review/review.sbatch -m discovery.transcripts --summary
sbatch --parsable --wait --time=00:06:00 --mem=4G visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_transcripts.py
```

The private cache in `runs/cache/discovery/transcripts/` holds hashed
section summaries and compact membership masks indexed by raw row.
The summary checks mask intersections across sections sharing a raw file.
Each worker checks the panel, raw Q20 and unassigned totals against the
frozen regional audit, recomputes the two marker comparisons using a
second grouping calculation, and verifies 64 sampled positions against
all candidate contour segments. The public aggregate stores counts,
analysis settings, source digests and hashes of the private manifests.
It contains no cell or donor keys.

The section array ran as job 60830408. In the initial synthetic test
job 60830407, a displacement fixture left one coordinate unchanged and
therefore retained a stratum it was intended to exclude. Correcting the
fixture and adding a separate unequal-weight check gave eight passing
synthetic tests in job 60830511. The analysis code was unchanged.
Job 60830434 verified the 20 section records and wrote the aggregate.
There was no duplicate molecule across sections. All 1,280 sampled
projections agreed with exhaustive segment searches to within 6 × 10⁻¹⁴ µm.
Job 60830443 passed all nine tests, including the sealed result check.

For `results.CD3` and `results.CCL19`, `left` is near, `right` is farther
and `mean` is their difference. The `base`, `gap`, `within`, `common`,
`shift80` and `omit_*` entries are fractions. The entries ending in
`_per_10k` are rates per 10,000 non-input RNA molecules. The fields
`used1` and `used0` count contributing denominator molecules in each arm
and `y1` and `y0` count their numerator molecules. For `shift80` the
counts sum placements across the four directions. Totals describe
available evidence. Their pooled ratios need not equal the weighted means.
