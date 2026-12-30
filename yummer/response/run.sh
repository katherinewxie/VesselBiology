#!/bin/bash
# Run from the repository root with a verified whole-section and tumor analysis.
set -euo pipefail
umask 077
test -d "${YUMMER_ROOT:?Set YUMMER_ROOT to the original Xenium run directory}"
test -s results/yummer/tumor/verification.json
test -s results/yummer/verification.json
export YUMMER_ROOT
output=results/yummer/response
cache=runs/cache/yummer/response
logs=runs/cache/yummer/logs
mkdir -p "$output" "$cache" "$logs"
mode="${1:---full}"
case "$mode" in
  --full|--reuse-audits) ;;
  *) printf 'Usage: bash yummer/response/run.sh [--full|--reuse-audits]\n' >&2; exit 2 ;;
esac
run_response_step() {
    local stage="$1"
    shift
    sbatch --parsable --wait --account=XHX_LAB --job-name="yr-${stage##*.}" \
        --output="$logs/%x-%A_%a.log" "$@" yummer/run.sbatch "yummer.response.$stage"
}
run_reference_work() {
    mkdir -p "$cache/refcheck" "$output/refcheck"
    run_response_step refcheck.sources --array=0-5%4
    run_response_step refcheck.fit
    run_response_step refcheck.transfer --array=0-1
    run_response_step refcheck.verify
    run_response_step refcheck.offmarkers --array=0-5%4
    run_response_step refcheck.myeloid
    run_response_step refcheck.audit
    run_response_step refcheck.lead_check
}
run_coordinate_work() {
    mkdir -p "$cache/coordinates/artifacts" "$output/coordinates/artifacts"
    run_response_step coordinates.extract --array=0-1 --mem=16G
    run_response_step coordinates.aggregate --array=0-1
    run_response_step coordinates.coverage --array=0-1
    run_response_step coordinates.spots --array=0-1
    run_response_step coordinates.verify
    run_response_step coordinates.artifacts.scan --array=0-1 --mem=16G
    run_response_step coordinates.artifacts.verify
}
if [[ "$mode" == --full ]]; then
    run_reference_work & reference=$!
    run_coordinate_work & coords=$!
else
    test -s "$output/refcheck/lead_check/verification.json"
    test -s "$output/refcheck/myeloid/audit_verification.json"
    test -s "$output/coordinates/artifacts/verification.json"
fi
run_response_step external & drug=$!
run_response_step cells --array=0-1
run_response_step expression --array=0-1
if [[ "$mode" == --full ]]; then
    bash yummer/response/pathways/run.sh & paths=$!
else
    bash yummer/response/pathways/run.sh --reuse-public & paths=$!
fi
run_response_step robust & blocks=$!
run_response_step atlas --array=0-1 & grids=$!
if [[ "$mode" == --full ]]; then wait "$reference"; fi
run_response_step stimulation & stim=$!
run_response_step leads & leads=$!
run_response_step location --array=0-1
run_response_step challenge & joint=$!
wait "$grids"
run_response_step replay --array=0-1 --mem=22G & replay=$!
wait "$leads"
wait "$stim"
run_response_step context
for job in "$blocks" "$drug" "$paths" "$joint" "$replay"; do wait "$job"; done
if [[ "$mode" == --full ]]; then wait "$coords"; fi
run_response_step verify
run_response_step interfaces --array=0-1 --mem=12G & adjacency=$!
run_response_step within --array=0-1
wait "$adjacency"
# The new blood-vessel stage consumes these results before the report can build.
if [[ "${YUMMER_ANALYSIS_ONLY:-0}" == 1 ]]; then
    printf 'Response analysis complete. Continue with bash yummer/perivascular/run.sh\n'
    exit 0
fi
sbatch --parsable --wait --account=XHX_LAB --job-name=yr-tests \
    --output="$logs/%x-%A_%a.log" visual_review/review.sbatch -m pytest -q -p no:cacheprovider yummer reporting
sbatch --parsable --wait --account=XHX_LAB --cpus-per-task=8 --mem=32G --time=01:30:00 \
    --export=ALL,ARBOR_SCREEN_WORKERS=7 --output="$logs/%x-%A_%a.log" visual_review/review.sbatch reporting/build.py
python3 -B reporting/check_links.py
