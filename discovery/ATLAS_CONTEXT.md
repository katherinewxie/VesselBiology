# Epithelial proximity and the F3 gradient

**Post hoc sensitivity analysis.** In 21 paired samples from nine additional
donors, the near-minus-far difference in F3 FRC-like share among fibroblasts
was **20.74 percentage points larger** in regions farther from epithelial
centroids (95% donor bootstrap interval 16.40–25.66). All nine donors showed
this direction. Distance to the nearest atlas keratinocyte or sweat gland
centroid is an epithelial proximity proxy. It cannot establish an anatomical
skin depth, a vascular mechanism or a gradient in expression.

| Epithelial distance | F3 near blood endothelium | F3 far from blood endothelium | Difference in points (95% interval) | Matched near / far cells |
|---|---:|---:|---:|---:|
| >20 to <150 µm | 13.87% | 1.67% | +12.20 (9.65–14.79) | 5,054 / 3,806 |
| ≥150 µm | 37.23% | 4.29% | +32.94 (27.72–38.81) | 2,176 / 1,352 |

The [original centroid comparison](ATLAS.md) defines near as (0, 25] µm
and far as (45, 85] µm from an annotated blood endothelial centroid.
We retained its connected islands, 250 µm squares, finite epithelial
distances and matching bins with edges at 50, 100 and 200 µm. Within each
epithelial context, both fractions use identical overlap weights
$ab/(a+b)$ for near and far fibroblast counts $a,b$ in each stratum.
Each context must reach the weight threshold **in the same sample**.
Subtracting adjacent from remote gives one paired difference per sample.
We average these within donor, then equally across donors. Percentile
intervals use 20,000 paired donor draws with seed 989230.

| Context cut | Weight floor per context | Paired samples | Adjacent only | Remote minus adjacent in points (95% interval) |
|---|---:|---:|---:|---:|
| 150 µm | 5 | 21 | 1 | +20.74 (16.40–25.66) |
| 100 µm | 5 | 21 | 1 | +19.89 (16.59–24.13) |
| 200 µm | 5 | 18 | 4 | +15.23 (12.15–18.23) |
| 150 µm | 1 | 21 | 1 | +20.74 (16.40–25.66) |

All four settings had nine positive donor differences. At 150 µm and weight
5 the mean paired differences were +20.34 points for three atopic dermatitis
triad donors, +19.86 for four remission donors and +23.09 for two psoriasis
donors. These groups share the source atlas and processing pipeline. The
[sealed output](../results/discovery/atlas_context.json) records every
donor and every support category. No new hypothesis tests were run.

Run the [analysis](atlas_context.py) followed by the
[checks](tests/test_atlas_context.py) on HPC3 from the project root with
the previous atlas records and signed inputs available.

```bash
sbatch --parsable --wait visual_review/review.sbatch -m discovery.atlas_context
sbatch --parsable --wait visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_atlas_context.py
```
