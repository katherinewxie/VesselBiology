#!/usr/bin/env bash
# Submit from the authorized checkout. Default mode includes all three HTML pages.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p runs/logs
if [[ "$#" -gt 1 ]]; then
    echo 'Expected at most one mode.' >&2
    exit 2
fi
submit_rna_stage() {
    sbatch --parsable --account=XHX_LAB --kill-on-invalid-dep=yes "$@"
}
if [[ "${1:-}" == "--cpu-check" ]]; then
    processors=()
    for machine in avx512 epyc; do
        node=$(submit_rna_stage --job-name="rna-$machine" --mem=19G --cpus-per-task=3 \
            --constraint="$machine" visual_review/review.sbatch -m gtpase_skin_tumor.portability "$machine")
        echo "Checking $machine $node"
        processors+=("$node")
    done
    submit_rna_stage --wait --job-name=rna-port --dependency=afterok:"${processors[0]}:${processors[1]}" \
        visual_review/review.sbatch -m gtpase_skin_tumor.portability compare
    exit
fi
if [[ "${1:-}" == "--replay-original" ]]; then
    # The recovered workflow writes into a fresh directory under the private cache.
    sbatch --parsable --wait --account=XHX_LAB --job-name=rna-archive --constraint=avx512 --mem=50G --cpus-per-task=7 \
        gtpase_skin_tumor/study.sbatch history
    exit
fi
if [[ "$#" -eq 1 && "$1" != "--analysis-only" ]]; then
    echo 'Usage: bash gtpase_skin_tumor/run.sh [--analysis-only|--replay-original|--cpu-check]' >&2
    exit 2
fi
if [[ ! -r results/yummer/gtpase/verify.json ]]; then
    echo 'Complete the YUMMER GTPase verification before comparing cell selections.' >&2
    exit 1
fi
job=gtpase_skin_tumor/study.sbatch
first=$(submit_rna_stage --job-name=rna-counts --mem=50G --cpus-per-task=7 "$job" extract typing_cells)
echo "Counting and typing $first"
screen=$(submit_rna_stage --job-name=rna-screen --array=0-3 --dependency=afterok:"$first" "$job" analysis)
echo "Sections, recount, states and modules $screen"
within=$(submit_rna_stage --job-name=rna-ratios --dependency=afterok:"${screen}_0" "$job" within)
echo "Cell-type ratios $within"
submit_rna_stage --job-name=rna-align --wait --dependency=afterok:"$screen:$within" "$job" reconcile
if [[ "${1:-}" != "--analysis-only" ]]; then
    submit_rna_stage --wait --job-name=rna-reports --mem=36G --cpus-per-task=9 --time=02:30:00 \
        --export=ALL,ARBOR_SCREEN_WORKERS=7 visual_review/review.sbatch reporting/build.py
    submit_rna_stage --wait --job-name=rna-pages --mem=12G visual_review/review.sbatch -m gtpase_skin_tumor.check_pages
fi
