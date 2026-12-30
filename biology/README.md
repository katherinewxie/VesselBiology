# Stage II · Blood vessel measurements

The [interactive report](../reports/index.html#stage2) separates cohort evidence, validation on real geometry and statistical checks on simulated data. This phase has started. Both patient questions remain **untested**. The [frozen measurement decision](../results/decision.json) requires independent readings. Changing a training target or improving its agreement with a stain does not supply those readings.

| Planned question | Evidence required | Available on donor-excluded maps |
| --- | --- | --- |
| Does the most heavily occupied fifth of eligible profiles contain an excess share of nearby T cells in baseline lesional AD? | Independently qualified blood profiles and radial bands, at least six donors and adequate spatial support | Five donors before quality checks. Three have no donor-level metadata hold. No predictor qualifies. [Decision](../results/biology/direction1/decision.json) |
| Does the density of nearby T cells per mm of exterior wall change from lesional baseline to week 12 of dupilumab? | The same measurements plus perimeter, comparable sampling and at least six verified pairs | BK23 has a dupilumab label. BK27 has a methotrexate label. Zero pairs have independently verified drug delivery, timing and matched biopsy site. [Decision](../results/biology/direction2/decision.json) |

The unit for both tests is the donor. Multiple sections from one biopsy cannot increase the sample size. The two tests share a Holm correction. With one slot unavailable, a two-sided exact sign test needs at least seven non-tied donors to have any chance of passing at 5% after correction. A missing result stays missing. The [profile schema](../results/biology/profile_schema.json) describes a private, empty Parquet file. Its zero rows record the absence of qualified measurements.

## Evidence and checks

1. [Plan](../configs/biology.yaml) and [lock](../runs/biology/plan.json) set the estimands, support and eligibility rules before the technical analyses. [The eligibility code](gate.py) checks the archived study, the queue of blinded packet returns and the [new target comparison](../renewal/README.md). A changed release, new independent reading or changed cohort requires fresh adjudication.
2. [Cohort review](COHORT.md) reconciles the publication, atlas, tissue, condition and evaluation ledgers. [Coverage extension](EXTENSION.md) and [spatial separation](SEPARATION.md) quantify what the cached Xenium-only regions could add. Even the optimistic scenario after metadata holds yields only five drug-labeled pairs. No new section has passed biological review.
3. [Geometry](GEOMETRY.md) describes exact exterior distances, unique nearest assignment, ties, tissue exclusions and sensitivity to registration and contour changes. It uses archived method A on 20 sections with cell coordinates only. Counts include all eligible centroids without immune labels. These are engineering checks.
4. [Statistical design](STATISTICS.md) covers conditional permutations, spatial and negative controls, H20, the stromal association, paired burden decomposition, zeros, multiplicity and null calibration. All hypothesis tests shown in this part of the report run on **synthetic cohorts**. Neither simulated rejection frequencies nor planted effects estimate patient effects or study power.
5. [Status](../runs/biology/status.md) and the [eligibility record](../runs/biology/admissibility.json) give the handoff, source fingerprints and blocked analyses. The [Stage I archive](../runs/status.md) is retained unchanged.

## Reproduction on HPC3

Use the authorized checkout with the locked environment, tissue masks, raw coordinates, archive, atlas and reader packets. The wrapper loads the cluster environment and requests standard CPU resources on `XHX_LAB`. From the repository root run the commands in order, stopping on a failed job. Use the existing lock for replay. Keep the original receipts intact when investigating a changed source.

```bash
set -e
sbatch --parsable --wait visual_review/review.sbatch -m biology.lock
sbatch --parsable --wait visual_review/review.sbatch -m biology.sim calibrate
sbatch --parsable --wait visual_review/review.sbatch -m biology.sim validate
sbatch --parsable --wait visual_review/review.sbatch -m biology.sim_checks
sbatch --parsable --wait --array=0-19%10 --mem=10G visual_review/review.sbatch -m biology.allocation
sbatch --parsable --wait --mem=10G visual_review/review.sbatch -m biology.allocation_tile
sbatch --parsable --wait --mem=10G visual_review/review.sbatch -m biology.geometry_qc
sbatch --parsable --wait visual_review/review.sbatch -m biology.cohort
sbatch --parsable --wait visual_review/review.sbatch -m biology.extension
sbatch --parsable --wait visual_review/review.sbatch -m biology.separation
sbatch --parsable --wait visual_review/review.sbatch -m biology.gate --preflight
sbatch --parsable --wait visual_review/review.sbatch -m pytest -p no:cacheprovider -q biology/tests renewal/tests
```

The final decision additionally requires the verified [target experiment](../renewal/README.md), including the disagreement and cell-band checks. The preflight does not write a decision. Once all its inputs are available run

```bash
sbatch --parsable --wait visual_review/review.sbatch -m biology.gate
sbatch --parsable --wait --mem=18G visual_review/review.sbatch reporting/build.py
python3 -B reporting/check_links.py
```

The [reporting guide](../reporting/README.md) explains inspection, provenance and remote viewing. Do not expose the unblinded report or investigator files to readers before independent review. Keep raw material, row-level linkage and the private schema file off the HTTP allowlist.
