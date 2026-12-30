# Assigning tissue and cells to blood vessel exteriors

This directory separates a reusable geometry calculation, a numerical check on archived
maps and an analysis of simulated data. The archived check grants no permission for
biological inference. The [Stage I decision](../results/decision.json) and
[release](../results/stage1_release.json) still control eligibility. There are no
independent reader labels for qualifying the historical contours. A correct distance to
an inaccurate contour can still give an inaccurate biological measurement.

## Coordinate and support rules

Use [`geometry.allocate`](geometry.py) once per section. Supply planar coordinates in
µm with x increasing to the right and y down. The origin is the **upper left corner**
of the first grid square, with arrays in row, column order. For pitch $h$, its
sample point is $(x_0+h/2,y_0+h/2)$. A point on a shared grid edge belongs to the
square on the right or below. Cell centroids retain their original floating-point
coordinates for distance calculations.

1. The caller supplies a Boolean viable mask. A qualified analysis would first remove
   epidermis, appendage interiors, damaged tissue, missing registration and other QC
   exclusions according to [the plan](../configs/biology.yaml). Label four-connected
   support components before excluding vascular interiors. A diagonally adjacent
   tissue island cannot borrow a wall. Within each component we use straight-line
   Euclidean distances. A shortest line may cross an indentation in the support.
2. Fill all holes in each exterior silhouette. Blood wall pixels and enclosed lumens
   are both inside. Perimeter counts only the outer boundary. The distance metric
   uses every segment of the piecewise-linear exterior. GEOS searches indexed
   polygons for the minimum. Outside a closed filled polygon, distance to the polygon
   equals distance to its exterior. A point inside or exactly on a silhouette is
   excluded. A profile touching the field boundary, an excluded grid square, or a
   second filled profile is censored. The same applies to predeclared truncations and
   contours spanning disconnected support components. Intersecting profiles are
   censored on both sides.
3. Find the nearest silhouette among all profiles touching the point's component.
   Resolve exact equidistance by lexical profile ID. A censored winner retains its
   territory as an exclusion. This avoids transferring its cells to a more distant
   neighbor. Censored profiles contribute zero eligible length. A tissue component
   without a candidate receives no owner.
4. Each eligible grid center contributes $h^2$ µm² to one owner and each eligible
   centroid contributes one cell. Use the same spatial index and support for both.
   Five shells partition the assigned domain, with zero excluded and finite upper
   bounds included. Primary observations use $0 < d \le 40$ µm. The checks enforce
   conservation separately for all pixels and all cells.

The two identities below apply to each section. The full input includes off-support
locations and the total eligible area includes the farthest shell.

$$
N_{\mathrm{input}}=N_{\mathrm{off\ support}}+N_{\mathrm{interior}}+N_{\mathrm{unowned}}
              +N_{\mathrm{censored}}+N_{\mathrm{assigned}}.
$$

$$
A_{\mathrm{eligible}}=h^2N_{\mathrm{assigned\ pixels}}
                 =\sum_i \sum_{b\ \mathrm{disjoint}} A_{ib}.
$$

## Input and output contract

```python
from biology.geometry import allocate

result = allocate(
    profiles,
    cells,
    viable,
    section=section,
    pitch_um=1.0,
    origin_um=(x0, y0),
    return_partition=True,
)
```

The profile table requires unique `profile_id` values and a `geometry` column of valid
Shapely polygons or multipolygons. Supply upstream `truncated` flags when present.
If supplied, `lineage` must be blood. The cell table requires unique `cell_id` values
and `x_um`, `y_um`. Supplied section IDs must match the current section. Use
composite section and record IDs across sections. Additional covariates such as
source, fold, biopsy, depth, appendage distance, subtype and local inflammation pass
through for use by the qualified analysis. The geometry code does not derive those
covariates.

| Returned field | Interpretation |
|---|---|
| `profiles` | One row for each intact profile, including true zero counts. Filled-silhouette centroid, exterior `outer_wkb`, `length_um`, QC flags, and all primary-band counts and `area_um2`. A profile without sampled primary area has `unusable_area=True` and requires exclusion from the planned analysis. |
| `cells` | One row per assigned cell. `profile_id`, `support_component`, `distance_um`, `wall_x_um`, `wall_y_um`, `shell`, `within_40`, `tied` and, for one closed ring, the projection's `arc_um` along the exterior. |
| `shells` | Profile × band table. Disjoint `0-20`, `20-40`, `40-80`, `80-150`, `150+` rows have `cumulative=False`. Additional `0-40` and `0-80` rows are cumulative. Profile length repeats on each row. Sum length once per profile. |
| `censored` | Excluded profiles, original lengths and nonexclusive `truncated`, `clipped` and `intersecting` flags. |
| `audit` | Counts by mutually exclusive reason, retained profiles, total eligible length, exact ties, `viable_area_um2` before geometric exclusions and `eligible_area_um2` after exclusions. |
| `partition` | Optional spatial index and component grid for projection or illustration. Set `return_partition=True` to retain it. |

The output always includes `n_cells`. Complete binary columns `t_cell`, `immune`,
`fibroblast`, and `ccl19_positive` enable `n_t`, `n_immune`, `n_fibroblast`, and
`n_ccl19` respectively. T cells must be immune cells when both flags are present.
Only CCL19-positive fibroblasts count toward the numerator and the proportion
is undefined when the denominator is zero. Missing label columns give no count
column. For the pooled density decomposition, use the same assigned support and
eligible profiles for area, length and unique cells. Divide µm² by $10^6$ and µm by
$10^3$ to express area in mm² and length in mm.

For simulated or independently qualified segment analyses,
[`geometry_arcs.arc_areas(result, bins=8)`](geometry_arcs.py) recomputes primary
area by nearest-point projection into equal arclength segments. The first point
and direction come from the stored ring. `arc_indices` applies the same rule to
eligible `within_40` cells given `arc_um` and the profile's full perimeter.
Bins start at zero and are left-closed. An exact terminal arclength goes to the
last bin. Disconnected rings have no single circular order and are omitted.
Zero-area arcs are retained for QC. A complete profile's arc areas must sum to
its primary area. The [circular shift analysis](stats_count.py) additionally
requires qualified segments, positive areas and informative density patterns.

## What the archived check measures

[The worker](allocation.py) verifies the original Step 07 receipt chain, frozen
prediction manifest, test roles, held-out donor for each fold, grids, contours
and input digests. Method A is a fixed historical comparator. No training,
selection or revised prediction occurs here. The design includes all 20 primary
test sections across eight leave-one-donor-out folds. The reader loads only the
cell key and two coordinates from each cell table. Keys become local sequential
values. Only blood contours are retained. No phenotype, treatment or disease
effect is estimated.

The available support intersects provisional dermis, tissue, registration
validity and prediction coverage, excluding flagged forbidden and epithelial
regions. These masks lack independent verification of every appendage, injury
and boundary. They support this computation check only.

- For each section, use seed 321936 plus its sorted index. Draw up to 128 viable
  grid centers before geometric exclusions and up to 128 assigned cell centroids,
  without replacement. On assigned samples, independently project onto **every**
  candidate exterior segment in the same component by clamping each scalar
  projection to its two endpoints. Verify distance within $10^{-8}$ µm and
  membership of the selected profile in the set of minimizers within that
  tolerance. The check shares the supplied contours and component membership.
  Its tolerance concerns numerical agreement, with no implication for annotation
  or registration precision.
- Recompute all assignments with three deterministic geometric stresses on the
  same centroids and tissue. Offset the filled silhouettes inward or outward by
  1 µm using polygon buffers with eight segments per quadrant, or translate all
  contours by +2 µm in x. The translation is an illustrative displacement.
  It does not estimate registration uncertainty. A profile lost to erosion keeps
  its original geometry as a censored competitor. Recheck support and overlaps.
- `common_cells` is the intersection of assigned keys before and after a change.
  `lost_cells` and `added_cells` account for changes in eligibility separately.
  `changed_owner`, `changed_shell` and `changed_band` use the common cells.
  `near_either` is the subset within 40 µm in either allocation.
  `near_changed_owner` and `changed_band` can also be expressed relative to that
  subset. A reported change in primary-band status is the sum of entries and
  exits among common cells. Counts are pooled technical quantities with no
  donor-level biological interpretation.

[The illustration](allocation_tile.py) uses the first sorted section with a
suitable 192 × 192 µm crop. Candidate pairs are in the same component with
12–65 µm separation. The crop centers on the shortest segment midpoint. Require
at least 85% coverage by that component and two intact walls. Prefer fewer cut
walls, then a count closest to three complete walls, higher coverage, separation
closest to 36 µm and finally grid order. The choice uses geometry alone. The
field illustrates the calculation and is not a representative sample.

The crop stores assigned centroids with local x, y and the nearest wall point
wx, wy in µm. A target point can lie outside the window because the query uses
the entire section. Display numbers are local to the field. The three base64
arrays (`owner`, `shell`, `excluded`) decode to unsigned bytes in row-major
order. A zero owner is an exclusion. The accompanying names identify shell and
reason codes. An empty path indicates an off-screen wall.

[The area check](geometry_qc.py) reconstructs the same field, verifies its
digest and repeats the midpoint rule at pitches 0.5, 0.25 and 0.125 µm.
The original support and ownership rules stay fixed. `primary_delta_um2` is the
refined area minus the 1 µm estimate. `primary_disagreement_um2` counts the
symmetric difference, so opposite changes can cancel in the delta while both
remain visible here. `profile_primary_l1_um2` sums absolute changes in primary
area by owner. Compare owner changes only within the support assigned on both
grids. These refined values still approximate continuous area. The test is
local to this selected field.

## Reproduction on HPC3

From the repository root with access to the original frozen files, run the
following CPU jobs. The shared wrapper sets the account and software
environment. The array reads `SLURM_ARRAY_TASK_ID`. To repeat one task inside
an existing CPU allocation after `source scripts/env.sh`, run
`python -B -m biology.allocation --index 0`, choosing an index from 0 to 19.

```bash
sbatch --parsable --wait visual_review/review.sbatch -m pytest -p no:cacheprovider -q \
    biology/tests/test_geometry.py biology/tests/test_allocation.py \
    biology/tests/test_geometry_arcs.py biology/tests/test_geometry_qc.py
sbatch --parsable --wait --array=0-19%12 --mem=10G visual_review/review.sbatch -m biology.allocation
sbatch --parsable --wait --mem=10G visual_review/review.sbatch -m biology.allocation_tile
sbatch --parsable --wait --mem=10G visual_review/review.sbatch -m biology.geometry_qc
```

The tests use generated shapes, masks and cells. The array writes private,
sealed section receipts to `runs/cache/biology/allocation/`. Keep that directory
and source linkages restricted. Pooling rechecks digests and conservation before
writing [aggregate counts](../results/biology/technical/allocation.json) and
[the display field](../results/biology/technical/allocation_tile.json). The
last command writes [field quadrature checks](../results/biology/technical/geometry_qc.json).
The public files contain no donor, section, source cell or original profile IDs.
The technical check produces no qualified profile table or biological effect.
