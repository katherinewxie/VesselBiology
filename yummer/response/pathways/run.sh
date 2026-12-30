#!/bin/bash
# Run from the ArborST checkout after both parent cells and expression steps.
set -euo pipefail
umask 077
cache=runs/cache/yummer/response/pathways
mkdir -p "$cache"
for name in yummer_tumor yummer_resistance; do
    test -s "runs/cache/yummer/response/$name/cells.json"
    test -s "results/yummer/response/$name/genes.tsv"
done
submit_pathway_step() {
    local stage="$1"
    shift
    sbatch --parsable --wait --account=XHX_LAB --job-name="ym-ra-$stage" \
        --output="$cache/%x-%A_%a.log" "$@" yummer/run.sbatch "yummer.response.pathways.$stage"
}
if [[ "${1:-}" != "--reuse-public" ]]; then
    test -d "${YUMMER_ROOT:?Set YUMMER_ROOT to the authorized Xenium run directory}"
    export YUMMER_ROOT
    submit_pathway_step fetch
    submit_pathway_step references
else
    test -s "$cache/catalog.json"
    test -s "$cache/followup_sources.json"
fi
submit_pathway_step aggregate --array=0-1
submit_pathway_step screen --array=0-2
submit_pathway_step context --array=0-3
submit_pathway_step verify
sbatch --parsable --wait --account=XHX_LAB --job-name=ym-ra-tests \
    --output="$cache/%x-%A_%a.log" visual_review/review.sbatch -m pytest -q -p no:cacheprovider yummer/response/pathways/tests
