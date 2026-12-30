#!/bin/bash
# Run at the repository root after the YUMMER, tumor and response studies.
set -euo pipefail
umask 077
cache=runs/cache/yummer/perivascular/endothelium
out=results/yummer/perivascular/endothelium
mkdir -p "$cache" "$out"
test -s results/yummer/response/verification.json
case "${1:---full}" in
    --full)
        test -d "${YUMMER_ROOT:?Set YUMMER_ROOT to the authorized Xenium run directory}"
        export YUMMER_ROOT
        ;;
    --tests-only)
        test -s "$out/verification.json"
        ;;
    *)
        printf 'Run with --full or --tests-only.\n' >&2
        exit 2
        ;;
esac
ec_slurm=(--account=XHX_LAB --kill-on-invalid-dep=yes --output="$cache/%x-%A_%a.log")
submit_endothelial_stage() {
    local name="$1"
    shift
    local job
    job=$(sbatch --parsable "${ec_slurm[@]}" --job-name="ym-ec-$name" "$@" yummer/run.sbatch "yummer.perivascular.endothelium.$name") || return $?
    printf '%s job %s\n' "$name" "$job" >&2
    printf '%s\n' "${job%%;*}"
}
tests=()
if [[ "${1:---full}" == --full ]]; then
    # Use a dependency on each whole array. This prevents a fast final task
    # from letting the next step read another task's incomplete files.
    extract=$(submit_endothelial_stage extract --array=0-1)
    native=$(submit_endothelial_stage native --array=0-1 --mem=16G)
    reference=$(submit_endothelial_stage reference --array=0-2)
    tables=$(submit_endothelial_stage tables --dependency="afterok:$extract:$native")
    robust=$(submit_endothelial_stage robust --array=0-3 --dependency="afterok:$extract:$native")
    origin=$(submit_endothelial_stage origin --array=0-1 --mem=16G --dependency="afterok:$extract:$native")
    challenge=$(submit_endothelial_stage challenge --array=0-3 --dependency="afterok:$tables:$reference")
    rings=$(submit_endothelial_stage rings --array=0-3 --dependency="afterok:$challenge")
    verify=$(submit_endothelial_stage verify --dependency="afterok:$rings:$origin:$robust")
    tests+=(--dependency="afterok:$verify")
fi
sbatch --parsable --wait "${ec_slurm[@]}" "${tests[@]}" --job-name=ym-ec-tests \
    yummer/run.sbatch pytest -q -p no:cacheprovider yummer/perivascular/endothelium/tests
