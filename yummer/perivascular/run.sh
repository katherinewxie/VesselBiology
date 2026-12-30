#!/bin/bash
# Run from the repository root with YUMMER_ROOT set to the authorized run.
set -euo pipefail
umask 077
cache=runs/cache/yummer/perivascular
out=results/yummer/perivascular
test -s results/yummer/response/verification.json
test -d "${YUMMER_ROOT:?Set YUMMER_ROOT to the authorized run directory}"
export YUMMER_ROOT
mkdir -p "$cache" "$out" "$cache"/{mural/coexist,molecules,endothelium} "$out"/{mural/coexist,molecules,endothelium}
args=(--account=XHX_LAB --parsable --kill-on-invalid-dep=yes --output="$cache/%x-%A_%a.log")
# Never rely on sbatch --wait for the last index of an array.
submit_pv_stage() {
    local mod="$1" dependency="$2" array="$3" mem="$4"
    shift 4
    local opts=(--job-name="pv-${mod//./-}" --mem="$mem")
    if [[ -n "$array" ]]; then opts+=(--array="$array"); fi
    if [[ -n "$dependency" ]]; then opts+=(--dependency="afterok:$dependency"); fi
    local job
    job=$(sbatch "${args[@]}" "${opts[@]}" yummer/run.sbatch "yummer.perivascular.$mod" "$@") || return $?
    printf '%s job %s\n' "$mod" "$job" >&2
    printf '%s\n' "${job%%;*}"
}

run_pv_measurements() {
    local geometry initial stage
    geometry=$(submit_pv_stage geometry '' 0-1 10G)
    initial=$(submit_pv_stage measure "$geometry" 0-1 8G)
    contrast=$(submit_pv_stage contrast "$initial" '' 8G)
    local_match=$(submit_pv_stage local "$geometry" 0-1 8G)
    expr=$(submit_pv_stage expression "$geometry" 0-1 8G)
    panel=$(submit_pv_stage expression "$expr" '' 8G summarize)
    contacts=$(submit_pv_stage contacts "$geometry" 0-1 12G)
    interfaces=$(submit_pv_stage conditional "$contacts" 0-1 8G)
    markers=$(submit_pv_stage chemokine "$panel" 0-1 8G)

    metadata=$(submit_pv_stage public_fetch '' '' 5G)
    files=$(submit_pv_stage public_fetch "$metadata" '0-7%3' 5G)
    harmonized=$(submit_pv_stage public_panel "$files:$geometry" '0-9%5' 9G)
    size=$(submit_pv_stage size "$harmonized" '' 5G)

    # Keep input verification in order, preserve the original companion scripts.
    m=''
    for stage in measure profiles depth match public skin leads native territory robust verify coexist.run; do
        indices=0-1
        case "$stage" in
            match|robust|verify|coexist.run) indices='' ;;
            public) indices='0-5%4' ;;
        esac
        m=$(submit_pv_stage "mural.$stage" "$m" "$indices" 16G)
    done
    junction=$(submit_pv_stage junction "$m:$geometry" 0-1 10G)
    state=$(submit_pv_stage state "$junction" 0-1 8G)
    balance=$(submit_pv_stage balance "$state:$initial:$local_match" '' 8G)
    thin=$(submit_pv_stage thin "$junction" 0-1 8G)
    boundary=$(submit_pv_stage boundary "$junction" 0-1 8G)
    atlas=$(submit_pv_stage atlas "$junction:$initial" 0-1 10G)
    context=$(submit_pv_stage context "$panel:$state" 0-1 10G)
    ring=$(submit_pv_stage context "$context" '' 8G summarize)
    selection=$(submit_pv_stage selection "$ring" '' 8G)
    replay=$(submit_pv_stage replay "$atlas:$expr:$local_match:$contacts" 0-1 12G)

    raw=''
    for stage in extract measure shifts local screen followup audit spatial reference reference_pair verify; do
        indices=0-1
        case "$stage" in
            screen|spatial|reference_pair|verify) indices='' ;;
            reference) raw="$raw:$panel" ;;
        esac
        raw=$(submit_pv_stage "molecules.$stage" "$raw" "$indices" 18G)
    done
    bash yummer/perivascular/endothelium/run.sh
    deps="$contrast:$interfaces:$markers:$size:$balance:$thin:$boundary:$selection:$replay:$raw"
    sbatch "${args[@]}" --wait --dependency="afterok:$deps" --job-name=pv-seal --mem=9G yummer/run.sbatch yummer.perivascular.verify
}

run_pv_coincidence() {
    local raw joint pairs background sites replay
    test -s "$out/verification.json"
    raw=$(submit_pv_stage compartments '' 0-1 18G)
    joint=$(submit_pv_stage coupling "$raw" 0-1 8G)
    pairs=$(submit_pv_stage paired_profiles "$raw" 0-1 9G)
    background=$(submit_pv_stage background "$pairs" 0-1 8G)
    sites=$(submit_pv_stage endothelial_sites "$background" 0-1 10G)
    replay=$(submit_pv_stage overlap_check "$joint:$pairs" 0-1 12G)
    sbatch "${args[@]}" --wait --dependency="afterok:$replay:$sites" --job-name=pv-follow --mem=9G yummer/run.sbatch yummer.perivascular.coincidence_verify
}

run_pv_images() {
    local focus stains measured density
    test -s "$out/coincidence_verification.json"
    focus=$(submit_pv_stage focus '' '0-7%6' 10G)
    stains=$(submit_pv_stage stains "$focus" 0-1 13G)
    measured=$(submit_pv_stage optical "$stains" '' 9G)
    density=$(submit_pv_stage tissue "$stains" '' 9G)
    sbatch "${args[@]}" --wait --dependency="afterok:$measured:$density" --job-name=pv-imagecheck --mem=10G yummer/run.sbatch yummer.perivascular.stain_verify
}

case "${1:---full}" in
    --full) run_pv_measurements
            run_pv_coincidence
            run_pv_images ;;
    --coincidence) run_pv_coincidence
                   run_pv_images ;;
    --images) run_pv_images ;;
    --report-only) test -s "$out/stain_verification.json" ;;
    *) printf 'Use --full, --coincidence, --images or --report-only\n' >&2; exit 2 ;;
esac
# Match the response workflow when rebuilding the downstream RNA study.
if [[ "${YUMMER_ANALYSIS_ONLY:-0}" == 1 ]]; then
    exit 0
fi
sbatch "${args[@]}" --wait --mem=16G --job-name=pv-tests yummer/run.sbatch pytest -q -p no:cacheprovider yummer/perivascular reporting/test_perivascular.py
sbatch "${args[@]}" --wait --cpus-per-task=8 --mem=32G --time=01:30:00 --export=ALL,ARBOR_SCREEN_WORKERS=7 --job-name=pv-report visual_review/review.sbatch reporting/build.py
first=$(sbatch "${args[@]}" --array=0-1 --mem=12G --job-name=pv-earlier yummer/run.sbatch yummer.response.check_page)
sbatch "${args[@]}" --wait --dependency="afterok:${first%%;*}" --mem=8G --job-name=pv-readback yummer/run.sbatch yummer.perivascular.check_page
python3 -B reporting/check_links.py
