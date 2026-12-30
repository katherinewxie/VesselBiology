# Vessel-focused reanalysis of the Steele Xenium atlas

Exploratory work on branch `claude`. Two parts: a review of geometry **Method A**, and a vessel-centred
biological screen. Nothing here authorizes a patient-level estimate, and no frozen Stage I or Stage II
decision file is modified. Read [PLAN.md](PLAN.md) before the biology results: it was written after the
screens and before the follow-up tests, and it states what would refute each claim.

## Running it

This host has no Slurm and no `module`, so the code uses an isolated environment instead of the
project `.venv` (which lacks `cv2`):

```bash
source scripts/vascular_env.sh        # sets $VPY, thread limits and PYTHONPATH
$VPY -B -m vascular.atlas             # atlas cache and results/vascular/samples.tsv
$VPY -B -m vascular.markers           # RNA-specific markers per cell type
$VPY -B -m vascular.evidence          # per-section molecule maps and polygons (23 sections, ~3 min)
$VPY -B -m vascular.method fit        # A2 on development donor BK22 only
$VPY -B -m vascular.method score      # one held-out pass over the other donors
$VPY -B -m vascular.vessels           # vessel units, depth and distances for every sample
$VPY -B -m vascular.screen            # depth-matched structural and neighbourhood screen
$VPY -B -m vascular.expression        # donor-paired pseudobulk contrasts
$VPY -B -m vascular.strata            # stratified count cache used by the claim tests
$VPY -B -m vascular.claims            # H1 and H3: exact sign-flip tests per cohort
$VPY -B -m vascular.claims_checks     # depth-matched and T-cell-spill versions of the same
$VPY -B -m vascular.cuffs             # H2: cuffed versus uncuffed venules within section
$VPY -B -m vascular.capillary_strict  # H4: donor-disjoint capillary identity score
$VPY -B -m vascular.ssc               # independent SSc cohort (GSE312932), within-section only
```

`VESSEL_GAP=2` or `8` reruns `vessels` and `cuffs` at another linking distance. Caches live under
`runs/cache/vascular/` (git-ignored, ~14 GB); tables are written to `results/vascular/`.

## What the method review found

Scored against the registered protein proxy on 8 held-out donors (`results/vascular/a2_summary.tsv`).
The proxy is not anatomical truth.

| Method | Boundary F1 at 5 µm | Instance F1 | Wall Dice |
|---|---|---|---|
| Polygon union | 0.717 | 0.167 | 0.530 |
| A (frozen, replayed at the locked 8 µm gap) | 0.715 | 0.169 | 0.532 |
| RNA-likelihood cell calls | **0.769** | 0.203 | 0.583 |
| A2 (molecule field with hysteresis) | 0.730 | 0.232 | 0.605 |
| C (`neon` U-Net) | 0.752 | **0.248** | **0.646** |

A's linking step is worth −0.001 boundary F1 against a plain union of the same polygons: the method is
limited by its hard marker call, not by how it joins cells. Replacing that call with a per-cell RNA
likelihood gains +0.053 boundary F1 in 8 of 8 donors and needs only the cell-by-gene matrix and the cell
outlines, so unlike A2 it can run on sections that have no transcript file. A2 raises instance F1 in 8 of 8
donors but does not beat the U-Net, and its hysteresis step contributes about +0.002.

The A2 model and thresholds were fitted on BK22 alone and then locked; `a2_lock.sha256` records the
hashes. The lock was re-recorded once, after a one-line change that skips the single section with no
protein reference (`CE3-SKI-28-FO-1-S25-E1`); the model file itself never changed.

## Caveats that apply to every biology table here

- The claims come from screens over the same donors, so the p-values are descriptive, not confirmatory.
- Psoriasis contributes 4 donors and methotrexate 1, so disease comparisons are weak.
- The replicate, validation and serial cohorts reuse the primary donors: they test reproducibility only.
- BK30's lesional and non-lesional labels contradict each other, and `3D_BK25_week12-D2` mixes two donors;
  both are excluded through `samples.tsv`. BK21, BK22 and BK25 are carried as recorded holds.
- Many expected vascular genes are missing from the panel (VWF, ACTA2, ACKR1, LYVE1, CCL21 and others),
  and hSkin_v1 sections lack PECAM1.
