# Additional atlas checks after reviewing the method A results

**Post hoc, descriptive only.** The earlier [centroid comparison](ATLAS.md)
and main method A screen motivated these follow-up questions. The new
contrasts do not enter the earlier test family. There are no new significance
tests. The additional sections come from the same skin atlas. All analyses
reuse transferred cell annotations. No new RNA counts, stain measurements,
wall maps or treatment comparisons enter this analysis.

[Code](atlas_extra.py) · [Aggregate results](../results/discovery/atlas_extra.json)
· [Checks](tests/test_atlas_extra.py)

## Immune composition around blood endothelial centroids

The nine additional donors contribute 22 matched samples in four Xenium
acquisition runs. Twenty-one samples passed the minimum overlap for each
of the following comparisons. The macrophage fraction uses exactly the
same denominator cells as the [original T / immune comparison](../results/discovery/atlas.json).
Of 7,111 cells with labels beginning with Mac in the 22 samples, 7,060 were
Mac2. Other macrophage states have limited representation. Mast cells,
monocytes and dendritic cells do not count as macrophages.

| Outcome | Near % | Far % | Difference (points) | Donors positive / negative | Matched near / far cells |
|---|---:|---:|---:|---:|---:|
| Macrophage / immune | 16.18 | 29.14 | −12.96 | 0 / 9 | 9,511 / 3,144 |
| T / (T + macrophage) | 73.45 | 56.11 | +17.34 | 9 / 0 | 5,518 / 1,874 |

Near means (0, 25] µm from the closest annotated blood endothelial cell.
Far means (45, 85] µm. The [original matching algorithm](atlas.py)
restricts both groups to the same sample, observed tissue component, 250 µm
block and epithelial-distance bin, excluding cells within 20 µm of an
epithelial centroid. For each denominator the two groups use identical
stratum weights $ab/(a+b)$, where $a$ and $b$ count near and far cells in
the stratum. Strata lacking either group receive zero weight. The radial
contrasts require total weight of at least 5 in a sample. Each denominator
has its own weights, so the second row cannot be derived by dividing average
cell fractions. The
macrophage difference ranged from −14.20 to −11.61 points after dropping one
acquisition run. The T-cell difference among T cells and macrophages ranged
from +15.36 to +18.07 points. A smaller 125 µm grid preserved the mean
direction but the latter contrast was positive in eight of nine donors.
All estimates compare composition. A lower share cannot establish fewer
macrophages per unit area.

## Does an F3 fibroblast have a nearby T cell?

Among the same 22 samples, 20,294 fibroblasts (3,727 F3 FRC-like) and
12,642 T cells were eligible within 45 µm of a blood endothelial centroid.
We retain the epithelial and island restrictions and remove nearest-centroid
ties. For each fibroblast, the event is at least one eligible T cell within
30 µm sharing the closest blood endothelial centroid. This criterion was met
by 7,160 fibroblasts. The same T cell may neighbor multiple fibroblasts.
Treating them as independent replicates would overstate the evidence.
Independent pairwise distance calculations checked all 20,294 responses.

The contrast compares the F3 FRC-like annotation with the combined set of
other fibroblast annotations, reusing the overlap weights with F3 and other
fibroblast counts. Local matching uses the previous island, block and epithelial
strata plus distance to the endothelial centroid in 15 µm bands. Same-centroid
matching uses the exact nearest endothelial cell. The tightest comparison
additionally matches the radial band. The **event definition remains fixed**
across these three comparisons. Matching requires overlap weight of at least
5 per sample locally and 1 within centroids. Increasing the latter minimum
to 5 did not change the tightest estimate.

| Fibroblast match | Samples | Matched F3 / other | F3 % | Other % | Difference (points) | Positive donors |
|---|---:|---:|---:|---:|---:|---:|
| Same centroid and band | 21 | 1,094 / 1,281 | 52.61 | 52.31 | +0.31 | 6/9 |
| Same centroid alone | 22 | 2,063 / 3,068 | 48.41 | 44.55 | +3.86 | 9/9 |
| Local block and band | 21 | 2,950 / 4,888 | 48.38 | 41.76 | +6.62 | 9/9 |

**Common support is sparse.** Matching on the same centroid and radial
band retained 2,375 of 20,294 fibroblasts (11.7%). Only 88 of 937 matched
strata had variation in the presence of a T-cell neighbor. Those strata represented
10.7% of the pooled overlap weight. The remaining strata had identical
outcomes across both arms and contributed zero difference. They stayed in
the analysis. This matters when several fibroblasts share the same proximate
T cells. Very small neighborhoods can give an entire stratum the same
response by geometry alone.

After seeing the attenuation, we repeated the same-centroid-only comparison
on the exact 2,375 fibroblasts with joint support. That estimate was +0.41
points, close to +0.31 with the additional radial matching. The unrestricted
+3.86 points was therefore sensitive to the observations and strata retained
in the tighter comparison. Simply adjusting the distance within the retained
cells changed the estimate little.

With the joint match, a T-cell radius of 20 µm gave −0.35 points and 40 µm
gave +0.86. Narrowing the matching bands to 10 µm gave +0.99. Dropping the
requirement that the T cell and fibroblast share their nearest endothelial
centroid, while retaining matching between fibroblasts, gave +4.45 points
(8/9 donors positive). A 2D endothelial centroid can mark part of a larger
vascular structure. Two adjacent cells can be assigned to different centroids
along one vessel. The results leave open a broader neighborhood association
and do not establish preferential contact at the same local anchor.

## Donor directions and acquisition sensitivity

Every column below is a difference in percentage points. A positive value
indicates greater representation near the endothelial landmark (first two
columns) or a higher fraction of F3 fibroblasts with a T-cell neighbor
(remaining columns).
Coded donors correspond to the [earlier centroid comparison](ATLAS.md).
The aggregation weights eligible samples equally within donor and donors
equally, regardless of the number of cells. Differences are calculated
before rounding.

| Donor | Mac / immune | T / (T + Mac) | Centroid and band | Centroid | Local and band |
|---|---:|---:|---:|---:|---:|
| X01 | −9.82 | +16.97 | +1.05 | +4.26 | +8.44 |
| X02 | −13.28 | +21.16 | +3.25 | +6.95 | +2.43 |
| X03 | −7.54 | +10.73 | −0.24 | +3.83 | +5.15 |
| X06 | −10.23 | +13.47 | +0.83 | +4.56 | +12.90 |
| X07 | −17.65 | +23.82 | +0.53 | +5.43 | +9.46 |
| X08 | −22.27 | +26.66 | −0.29 | +2.70 | +2.59 |
| X10 | −13.18 | +14.45 | +2.54 | +1.68 | +6.18 |
| X11 | −9.68 | +18.81 | −6.28 | +3.50 | +4.26 |
| X12 | −12.97 | +9.96 | +1.35 | +1.86 | +8.16 |

These samples lack paired protein scans. As technical sensitivity checks,
we removed one Xenium run or slide at a time, then repeated the sample and
donor aggregation. The ranges also show omission of individual donors and
samples. Four runs and five slides contribute to each comparison. One run
or slide can affect several donors.

| Unit omitted | Mac / immune | T / (T + Mac) | Centroid and band | Centroid | Local and band |
|---|---:|---:|---:|---:|---:|
| Donor | −13.64 to −11.79 | +16.17 to +18.26 | −0.06 to +1.13 | +3.48 to +4.14 | +5.84 to +7.14 |
| Run | −14.20 to −11.61 | +15.36 to +18.07 | −0.76 to +1.32 | +3.78 to +3.93 | +5.84 to +7.99 |
| Slide | −14.20 to −11.76 | +16.38 to +18.07 | +0.13 to +1.32 | +3.77 to +4.10 | +5.78 to +8.01 |
| Sample | −13.50 to −12.13 | +16.31 to +18.36 | −0.47 to +1.08 | +3.39 to +4.28 | +5.73 to +7.51 |

The strongest pattern concerns relative T-cell and macrophage representation.
The tightly matched F3 result is small and sensitive to the definition of a
neighbor. All labels derive from the same assay and annotation pipeline.
The F3 assignment supplies no direct measurement of cellular CCL19. These
data cannot validate RNA attribution, chemokine action, cell trafficking or
clinical effects.

## Reproduction

Using the same signed inputs and verified [atlas study](ATLAS.md), run
the following CPU jobs in order from the project root.

```bash
sbatch --parsable --wait visual_review/review.sbatch -m discovery.atlas_extra
sbatch --parsable --wait visual_review/review.sbatch -m pytest -q -p no:cacheprovider discovery/tests/test_atlas*.py
```

Job 60828729 computed the initial checks. Job 60828764 added the restricted
comparison and outcome-variation diagnostics. All shared estimates were
unchanged. Job 60828790 passed all 26 atlas tests, including seven new
checks for this follow-up. The original result and its verification record
remain intact.
