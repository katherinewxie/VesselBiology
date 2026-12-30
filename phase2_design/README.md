# ArborST Phase II discovery design

[Biology report](../reports/biology/index.html) · [Investigator report](../reports/index.html) · [Run record](../runs/phase2_design/v1/README.md)

This is a study design with technical feasibility checks. It retains the [frozen patient analyses](../configs/biology.yaml), [historical decision](../results/decision.json) and [current status](../runs/biology/status.md). Neither unqualified predictions nor technical counts are evidence for a patient effect. No new patient analysis, model fit, map selection or lymphatic reconstruction is implemented here.

The raw-data work uses restricted local materials. Use authorized storage. Never serve the raw directories, caches, individual identifiers, fragments, coordinates, credentials, or logs. The public archive terms continue to apply. Only aggregate audit outputs enter the stand-alone HTML. Keep the unblinded reports separate from independent reader work.

## What is reproducible

- [Evidence record](../runs/phase2_design/v1/evidence.json) binds the recorded aggregate sources and clinical decisions to the interpretation. [Initial design](plan.json) fixed the RNA sampling choices. Later sensitivity questions are labeled as follow-up work. These are exploratory calculations.
- [Papers and archives](literature.json) document a targeted, non-systematic review. The [link check](../runs/phase2_design/v1/references.json) records access status at review time. The evidence for any claim comes from the paper or the specified data check. A successful HTTP response is insufficient to establish data usability.
- The [RNA selection](../stage2_review/README.md) provides the raw checksums and private caches for 47 eligible sample and acquisition combinations. Anchors and assigned polygons do not identify anatomical vessels. No T-cell outcomes, clinical comparisons or per-donor effect sizes enter the new calculations. The control genes in the assay are retention comparators only.
- [Geometry A](../biology/README.md) provides the prior 20-section test of the dermal support and nearest exterior. [G and H](../renewal/README.md) are archived blood-only maps. At each common site, rank distance separately within section, then pool intersection counts. The audit is conditional on the masks. Its results cannot validate any model or be extrapolated to dermatomyositis.
- The [sign calculation](pairing.py) uses exact integer rejection boundaries and binomial probabilities under stated hypothetical direction rates. Informative pairs have no ties. The numbers confer no qualification.

## Rebuild reports from recorded inputs

Use the repository root on HPC3. Each Slurm command uses the existing standard CPU wrapper under XHX_LAB, which loads the cluster Miniconda module. Full rebuilds use the pinned offline evidence, Firefox and the existing scientific environment. No private atlas or network access is necessary for HTML generation.

```bash
set -e
mkdir -p runs/logs
sbatch --parsable --wait --cpus-per-task=4 --mem=10G visual_review/review.sbatch reporting/biology_plan.py
sbatch --parsable --wait --cpus-per-task=4 --mem=18G --time=01:30:00 visual_review/review.sbatch reporting/build.py
```

The biology generator's `--quick` flag previews only. Its `--check` flag compares the installed page byte-for-byte and repeats browser checks without changing release files. The investigator build requires the release and receipts for the biology page. See the [browser guide](../reporting/README.md) for the rest of the verification sequence and viewing instructions. Use new release directories if the evidence changes. The v1 evidence guard deliberately refuses silent changes.

## Replay with existing authorized caches

The [replay](replay.py) independently reads the saved public metadata and local inventory, regenerates the exact test grid, and reaggregates private worker outputs. It compares all 13 JSON summaries to the recorded versions. This step requires the private cache state at the time of the inventory. A later data acquisition should have its own snapshot.

```bash
set -e
sbatch --parsable --wait --array=0-12%10 --cpus-per-task=1 --mem=6G visual_review/review.sbatch -m phase2_design.replay
sbatch --parsable --wait --cpus-per-task=1 --mem=6G visual_review/review.sbatch -m phase2_design.replay --collect
```

## Recreate private records

Work in a separate controlled checkout with the same prior Stage I, Stage II and renewal results. Prepare the cached files from the [prior gene review](../stage2_review/README.md), including its atlas, regions, S-BIAD3788 native files and GSE312932 panels. The [earlier anatomy study](../discovery/README.md) supplies the area rosters. The functions below issue only CPU jobs and limit each array to twelve workers.

```bash
set -e
mkdir -p runs/logs
design_step() {
    sbatch --parsable --wait --cpus-per-task=1 --mem=6G visual_review/review.sbatch -m "phase2_design.$1" "${@:2}"
}
design_array() {
    sbatch --parsable --wait --cpus-per-task=1 --mem=6G --array="$1%12" visual_review/review.sbatch -m "phase2_design.$2"
    design_step "$2" --collect
}
design_step freeze
design_array 0-40 support
design_array 0-9 diagnostic
design_array 0-9 points
design_array 0-19 arcs
design_array 0-19 distance
design_array 0-19 alternatives
design_step pairing
```

For a missing public metadata cache, the following commands retrieve named public files only. They use HTTP ranges for selected ZIP records and H5AD metadata. Use the approved network environment. The three inventory scripts emit JSON on stdout. Preserve the release summaries and compare using the offline replay above. The local inventory replay reads the original region-specific receipts without acquiring new files. The optional public link audit refreshes a private cache and leaves the dated record intact.

```bash
source scripts/env.sh
python -B -m phase2_design.audit_injury --fetch
python -B -m phase2_design.il23_catalog --fetch
python -B -m phase2_design.steele_overlap --fetch
python -B -m phase2_design.catalogs normal --fetch
python -B -m phase2_design.catalogs melanoma --fetch
python -B -m phase2_design.references --check-public
```

The initial support snapshot predates formatting of the source. The current summarizer requires numerical identity with that snapshot after allowing only the recorded code hash to change. The later independent implementation verifies the main graph count and the dual-positive totals under all five masks. The initial record, the study archive, and new results remain separate.
