# Stage II review of vascular gene patterns

Open the [investigator report](../reports/index.html#vascular) locally. Read the [run record](../runs/stage2_review/v1/README.md) and [coded estimates](../results/stage2_review/checks.tsv). The [clinical analysis plan](../configs/biology.yaml), [decision](../results/decision.json) and [eligibility status](../runs/biology/status.md) remain in force. Neither clinical question is tested here.

## Scope and source

This study evaluates the biology in `origin/claude` at `47d6745c533a46b088179311b93ab056d06106d3` against `main` at `684b413ffeb34845cb5438697c70a984f99b202a`. The original hypotheses were formed after the screens. The [five checks](plan.json) were recorded after seeing the branch and before remeasuring the atlas. The [spatial follow-up](local_plan.json) and [transfer follow-up](transfer_plan.json) respond to the first results. The [marker check](marker_plan.json) tests the single outcome that met the five-test threshold in both studies. Read these as exploratory associations.

- Use the [Steele skin atlas](https://www.nature.com/articles/s41591-026-04738-3), native deposited [S-BIAD3788](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788) files and independent [GSE312932](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312932) biopsies from [Jarnagin and colleagues](https://content.jci.org/articles/view/198954). Respect data terms and local access restrictions.
- Keep the native data, keys, per-section files and logs on authorized storage. The standalone report embeds coded summaries and four cropped, translated tissue diagrams. The local links need the repository. Do not use the unblinded diagrams for blinded adjudication.
- Reproduce the branch from pinned Git objects. No foreign code or model is loaded. Archive the current results before a new study run and use a fresh checkout. The report build reads recorded inputs and needs neither the remote Git history nor any private atlas files.

## What is measured

The blood comparisons use the published five blood endothelial subtypes. Link outlines no more than 4 µm apart by connected components and assign each T cell to at most one nearest component by polygon distance. The T-cell count within 10 µm must equal or exceed group size for the rich arm or be zero for the free arm. Exclude groups smaller than two cells. Treat each component as a neighborhood. No trained wall, lumen or anatomical vessel assignment is involved.

The [panel check](../results/stage2_review/quality.json) uses 108 sample and acquisition pairs across 98 acquisitions. The original 60 primary pairs cover 19 donors. Excluding every held donor and each unresolved specimen-name conflict gives 47 pairs from 15 donors. Technical replicates, validation samples and serial levels reuse subjects and contribute only to verification. Condition labels enter checks of specific archived rows only. The five primary checks pool all visits and conditions.

1. For CCL26 and ADRA2B, exclude keratinocyte, adnexal and sweat annotations. For each sample multiply all measured copies of the gene by the fraction of total measured RNA in Pericyte1 and Pericyte2_VSMC combined. Sum observed and expected counts separately for each donor and compute log₂((observed + 0.5) / (expected + 0.5)). Report shares and subtype checks separately. The marker rule requires two different genes from the six-gene mural list.
2. For the spatial comparisons, select outcome cells at 0 < estimated distance from the keratinocyte sheet ≤400 µm. Use VE3_Ven and VE3_Ven_APLN+ for SELE and for the pooled score. Require cell centers more than 15 µm from all T-cell centers for that score. Use F1 superficial fibroblasts within 15 µm of the assigned component for LEPR. Group labels precede the per-cell exclusions. The source rounds the median of eligible-cell distance-bin codes (cuts 100 and 200 µm), then crosses this with group-size categories 2–3, 4–7 and ≥8. Keep shared strata and require five groups per arm. Use all 4,993 shared gene counts as exposure. [Estimator](groups.py) and [independent scalar verification](verify.py) both use floating point exposure products.
3. Average spatial log₂ rate ratios over samples within donor. Give donors equal weight for means and bootstrap percentile intervals (20,000 samples, seed 23917). Drop ties for two-sided exact signs. Reserve unsupported comparisons in the five-test Holm family. Donor codes exist only to check pairing across these tables. Coefficients on the log₂ scale convert to geometric ratios with 2 raised to the coefficient.
4. Check exposure, group size, gap distance, sample coverage, individual genes, nuclear overlap, contamination, donor and slide omissions. For local matching maximize pair count and minimize total distance within stratum. Show how the original comparison behaves on the same sections. Reclassify cells using the other eligible donors, masking outcome and control genes. These diagnostic checks have no separate discovery threshold.
5. Review GSE312932 separately. Verify the branch's all-endothelial size-matched results, then mask outcomes before label assignment. The primary transfer check uses 16 classes with 15 source donors and additional sensitivity checks use alternate labels or mural markers. A separate five-slot Holm adjustment applies to the five transferred comparisons. No event in either arm leaves the result unavailable. The study populations, tissue support and label definitions differ. The 16-class transfer masks the outcomes at classification and renormalizes the reference distributions. The 18-class sensitivity removes 36 genes before reference fitting and adds F2/3 and adnexal keratinocyte classes. Counts used to measure outcomes remain unchanged.
6. For the [additional ADRA2B check](markers.py), use all eligible cells without a classifier. This includes epithelial cells. Within each sample keep exact total RNA counts with cells that express at least two distinct mural markers and cells below that threshold. Match on the total number of molecules across the 4,993 genes. Conditional on that total, the RNA share of the marker-positive cells equals their cell share. Sum observed and expected counts within donor as in the first comparison. Repeat after omitting each marker separately. This diagnostic, chosen after the transfer study, has no separate significance test.

See the [five estimates](../results/stage2_review/checks.tsv), [donor table](../results/stage2_review/donors.tsv), [group counts](../results/stage2_review/evidence.json), [sensitivity table](../results/stage2_review/sensitivity.tsv), [local support](../results/stage2_review/local.json), [alternative assignment](../results/stage2_review/masked.json), [original external results](../results/stage2_review/external.json) and [cross-study results](../results/stage2_review/transfer.json). The [marker results](../results/stage2_review/markers.json) also show the number of cells and ADRA2B transcripts on shared support. These comparisons cannot support a causal claim, a time course, lineage conversion or proof of absence. The screen-wide adjustment uses the rounded source P values and is a sensitivity to test-family definition. The five-slot tests cannot remove selection bias from the earlier screen.

## Reproduce on HPC3

Use the [existing environment](../scripts/env.sh), the frozen catalog and manifests, and the [Stage I atlas download](../rna_review/README.md). Keep the working directory and source data under the authorized account. The original input fingerprints are in [the source record](../runs/stage2_review/v1/plan.json). The atlas and Xenium matrices can reuse verified local copies. The reconstruction jobs are CPU-only with account `XHX_LAB` from [review.sbatch](../visual_review/review.sbatch). No GPU is required. Each command below waits for the preceding dependency to finish. A restarted acquisition checks existing lengths, receipts and SHA-256 before reuse. Follow the individual exit codes and stop on a failed dependency.

```bash
set -e
git fetch --no-tags origin refs/heads/claude:refs/remotes/origin/claude
git cat-file -e '47d6745c533a46b088179311b93ab056d06106d3^{commit}'
mkdir -p runs/logs
review_step() {
    sbatch --parsable --wait --cpus-per-task=1 --mem=6G --time=02:30:00 visual_review/review.sbatch -m "stage2_review.$1" "${@:2}"
}
review_partitions() {
    sbatch --parsable --wait --cpus-per-task=1 --mem=6G --array="$1" visual_review/review.sbatch -m "stage2_review.$2" "${@:3}"
}
review_step lock
review_step sources regions
review_step sources external
review_step sources transcripts
sbatch --parsable --wait --cpus-per-task=1 --mem=28G visual_review/review.sbatch -m stage2_review.atlas
review_partitions 0-23%12 regions
review_step screen
review_partitions 0-11%8 replay
review_step replay --collect
review_partitions 0-11%8 measure
review_step summary --preview
review_partitions 0-9%8 bulk
review_partitions 0-9%6 external
review_step external --collect
review_partitions 0-52%8 nuclei
review_step nuclei --collect
review_partitions 0-11%8 measure --nuclear
review_step summary
review_partitions 0-7 local
review_step local --collect
review_partitions 0-9%7 relabel
review_step relabel --collect
review_partitions 0-9%8 pericyte
review_step pericyte --collect
review_partitions 0-7 audit_bulk
review_step audit_bulk --collect
review_partitions 0-9%6 transfer
review_step transfer --collect
review_partitions 0-9%6 quality
review_step quality --collect
review_step markers --lock
review_partitions 0-9%8 markers
review_step markers --collect
review_partitions 0-7 examples
review_step examples --collect
review_step examples --export
review_step verify
review_step verify --check
```

The initial run already recorded the post-screen plans. Keep [the spatial plan record](../runs/stage2_review/v1/local_plan.json), [transfer plan record](../runs/stage2_review/v1/transfer_plan.json) and [marker plan record](../runs/stage2_review/v1/marker_plan.json) when reproducing the study. The byte fingerprints of runtime receipts include timestamps and Slurm job identifiers. Reproducing the full study in a fresh checkout creates new receipts. Compare the numerical outputs and review any changes before updating the pinned audit in [the report reader](../reporting/tissue.py). To verify the existing run, use `review_step verify --check` alone. To regenerate the HTML from the supplied verified findings, follow [the reporting guide](../reporting/README.md).
