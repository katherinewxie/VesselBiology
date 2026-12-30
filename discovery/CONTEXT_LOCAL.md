# Local support for the epithelial context comparison

**Post hoc descriptive check.** Do F3 FRC-like fibroblasts show a larger
near-vessel enrichment farther from epithelial landmarks when all four
groups occur in the same 250 µm square and connected tissue island?

For method A, the extra enrichment **fell from +15.04 to +3.79 percentage
points** on exactly the same seven sections. Three donors showed an increase
and three a decrease. In nine samples from additional donors the centroid
estimate fell from +18.62 to +10.16 points, with six of seven donors positive.
The contrast appears sensitive to which areas enter each comparison and
their weights. Both analyses still show higher near-vessel F3 fractions in
each epithelial context. CCL19 had only two eligible donors at the main
threshold. Its negative difference changed to near zero with a lower
support requirement. The data do not establish a local CCL19 reversal.

## Separating sample selection from spatial weighting

At the 150 µm cut we repeated the [wall](context.py) and
[centroid](ATLAS_CONTEXT.md) calculations before changing weights. Both
original and local aggregates reproduced exactly. The middle estimate
keeps the original within-context weights in precisely the samples eligible
for local matching. The last estimate then requires the same tiles and
weights in both contexts. All estimates are remote minus adjacent differences
of near-minus-far fractions in percentage points. Counts are donors/samples.

| Measure | Floor | Original count | Original | Local count | Original weights on local sample set [95% interval] | Local weights |
|---|---:|---:|---:|---:|---:|---:|
| Wall F3 | 5 | 8/20 | +15.54 | 6/7 | +15.04 [+9.62, +20.05] | +3.79 |
| Wall F3 | 1 | 8/20 | +15.54 | 8/16 | +14.66 [+10.91, +17.83] | +9.43 |
| Atlas F3 | 5 | 9/21 | +20.74 | 7/9 | +18.62 [+14.00, +23.26] | +10.16 |
| Atlas F3 | 1 | 9/21 | +20.74 | 8/16 | +18.00 [+13.34, +22.91] | +10.36 |
| Wall CCL19 | 5 | 8/18 | +2.97 | 2/2 | +2.55 [-3.59, +8.68] | -15.62 |
| Wall CCL19 | 1 | 8/19 | +3.10 | 7/13 | +1.73 [-6.68, +9.13] | +0.21 |

## Jointly supported tiles

F3 is a share of atlas-annotated fibroblasts. Wall CCL19 is the share of
[RNA-defined fibroblasts](labels.py) with at least one assigned Q20 CCL19
transcript. Method A has 20 sections from eight donors. Near and far are
(0, 20] and (40, 80] µm from the reconstructed wall. The [additional
atlas cohort](ATLAS.md) has 22 samples from nine other donors in the same
study. Its bands are (0, 25] and (45, 85] µm from a blood endothelial
centroid. Epithelial distance uses the epithelial mask for the walls and
keratinocyte or sweat gland centroids for the atlas. These two-dimensional
proxies can include appendages and cannot identify anatomical depth.

For finite epithelial distance $e$ and cut $c$, use $20 < e < c$ versus
$e \geq c$ in µm. Within each sample, square, island and context, match
near and far counts $a,b$ within the original epithelial distance bins.
The bin edges in µm are 50/150/300/600 for walls and 50/100/200 for the
atlas. Matched bins contribute $ab/(a+b)$ to the context-specific mean
fractions. If the two sums of bin weights are $A,R>0$, assign the tile
weight $AR/(A+R)$ to **both** contexts. Only samples with total tile
weight at least 5 enter, except at floor 1. The shifted grid adds 125 µm
to both coordinates before binning. Tiles can include multiple vessels.

Average eligible samples equally within each donor, then donors equally.
Intervals are 2.5th and 97.5th percentiles from 20,000 whole-donor draws
paired across contexts, with seeds 583492 for walls and 989230 for atlas.
A single donor has no interval. The interval for two donors reflects only
their two observed values and their average. A dash indicates no eligible
sample. No significance tests were performed.

| Measure | Cut and variation | Donors | Samples | Tiles | Adjacent | Remote | Remote − adjacent [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|
| Wall F3 | 150 µm | 6 | 7 | 67 | +24.93 | +28.72 | +3.79 [-4.20, +11.51] |
| Wall F3 | 150 µm, floor 1 | 8 | 16 | 112 | +21.16 | +30.59 | +9.43 [+0.51, +18.08] |
| Wall F3 | 100 µm | 7 | 10 | 103 | +13.76 | +27.67 | +13.91 [+8.09, +20.44] |
| Wall F3 | 200 µm | 1 | 1 | 8 | +32.55 | +26.52 | -6.03 |
| Wall F3 | 150 µm, shift 125 | 8 | 10 | 85 | +20.03 | +30.51 | +10.48 [+3.10, +18.30] |
| Atlas F3 | 150 µm | 7 | 9 | 81 | +18.97 | +29.13 | +10.16 [+3.91, +16.46] |
| Atlas F3 | 150 µm, floor 1 | 8 | 16 | 110 | +20.06 | +30.42 | +10.36 [+2.87, +17.89] |
| Atlas F3 | 100 µm | 8 | 17 | 198 | +13.99 | +22.17 | +8.18 [+2.24, +14.15] |
| Atlas F3 | 200 µm | 1 | 1 | 6 | +36.13 | +54.96 | +18.83 |
| Atlas F3 | 150 µm, shift 125 | 5 | 6 | 70 | +17.72 | +31.44 | +13.72 [+10.92, +17.31] |
| Wall CCL19 | 150 µm | 2 | 2 | 20 | +17.58 | +1.96 | -15.62 [-22.60, -8.65] |
| Wall CCL19 | 150 µm, floor 1 | 7 | 13 | 66 | +16.83 | +17.03 | +0.21 [-21.68, +25.80] |
| Wall CCL19 | 100 µm | 0 | 0 | 0 | — | — | — |
| Wall CCL19 | 200 µm | 0 | 0 | 0 | — | — | — |
| Wall CCL19 | 150 µm, shift 125 | 0 | 0 | 0 | — | — | — |

## Reproduction

The [local results](../results/discovery/context_local.json) and
[sample-selection results](../results/discovery/context_selection.json)
retain masked donor values, counts and uncertainty. To rerun the
[local comparison](context_local.py) and [selection replay](context_selection.py)
with the verified inputs on HPC3, run from the repository root.

```bash
sbatch --parsable --wait --cpus-per-task=4 --mem=10G visual_review/review.sbatch -m discovery.context_local
sbatch --parsable --wait --cpus-per-task=4 --mem=10G visual_review/review.sbatch -m discovery.context_selection
sbatch --parsable --wait visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_context_local.py discovery/tests/test_context_selection.py
```
