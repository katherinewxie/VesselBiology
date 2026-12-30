# Current handoff · 20 December 2026

[Open the investigator report](../../reports/index.html#stage2) or read the [analysis guide](../../biology/README.md). The investigator authorized Stage II after a new [blood-wall comparison](../../renewal/README.md). The original [Stage I log](../status.md), measurement rules and decisions remain archived. Use the HTML report for the current review.

**Stage II has begun. Technical checks passed. Both patient questions remain untested.** The [joint decision](admissibility.json) was issued by Slurm job 60827143 after the new scoring audit. The flag `stage_ii_allowed=false` refers to biological use. No clinical outcome or immune-label estimate was generated. Blank effects and tests mean unavailable evidence. They must not be treated as zeros or negative findings.

| Step | Technical work | Outstanding evidence |
| --- | --- | --- |
| [08](../08.json) · [Immune concentration](../../results/biology/direction1/decision.json) | Tissue allocation, spatial nulls, calibration, simulations and inventory | Independent blood profiles and radial bands. Five baseline-lesion donors have evaluation maps, three clear of metadata holds. At least six are required before tissue and count screens. No matched baseline non-lesional maps are available. |
| [09](../09.json) · [Paired treatment](../../results/biology/direction2/decision.json) | Visit reconciliation, paired estimators, exact testing, decomposition, zeros and sensitivity simulations | Also requires qualified perimeter and comparable measurements between visits. The two donors with paired maps are BK23 and BK27. BK27 is recorded as methotrexate. No verified exposure, site and timing pair is available. At least six are required. |

## Completed checks

- [Eligibility](../../biology/gate.py) verified the [frozen plan](plan.json), prior decisions and all 222 blinded review packets. There are no verified reads, adjudicated fields or qualified donor-excluded predictor choices. Both predeclared primary slots are reserved in the Holm family. The private profile file has a verified [schema](../../results/biology/profile_schema.json) and zero rows.
- [Real geometry](../../results/biology/technical/allocation.json) covers 20 sections from eight donors, using only archived method A and unlabeled centroids. After exclusions, 4,755 of 7,243 profiles and 58.691 mm² of assigned tissue remained. A total of 127,178 of 344,696 centroids were assigned once. Of those, 70,878 fall within 40 µm. These counts cannot indicate T-cell concentration.
- [Synthetic checks](../../biology/STATISTICS.md) produced at least one adjusted rejection in 23 of 1,000 null cohorts. They exposed the effect of rounding and sparse geometry on H20 between grid points. The frozen count screens are insufficient on their own to establish reliable calibration in actual tissue. The paired sign test requires at least seven informative pairs for even its minimum adjusted p-value to fall below 0.05 when the other slot is unavailable.
- The [inventory](../../biology/EXTENSION.md) and [coordinate checks](../../biology/SEPARATION.md) assess 15 possible Xenium-only regions. Without resolving donor conflicts, a best case of six baseline donors and five drug-labeled pairs assumes successful tissue separation, transfer across assays and all quality checks. No donor was added to an estimate.
- Jobs 60826919 and 60827344 checked the biology and method modules and the integrated report inputs respectively. See [verification of the current edition](../illustrated/README.md) for the final combined suite and browser results. Reproduction commands are in [the analysis guide](../../biology/README.md). All jobs for this phase and its preceding method study are listed in the [Slurm ledger](../renewal/sacct_jobs.tsv).

## To resume patient analyses

1. Obtain independent blinded wall readings, signed negatives and adjudications. Assess visible arcs and proposed links separately. Verify reader agreement, reassess the original measurement and selection criteria under a new versioned decision and keep the held-out folds intact.
2. Reconcile specimen and treatment records using an authoritative ledger. Obtain sufficient eligible baseline donors and paired biopsies. Check identity, transferability, tissue support, cell labels and processing. Establish signed measurement bias by condition before any treatment comparison.
3. Only after each direction qualifies, create the corresponding measured tables and run the prespecified patient analyses. Use a new release for changed evidence. The current eligibility command intentionally halts if it finds new independent readings or a changed source.
