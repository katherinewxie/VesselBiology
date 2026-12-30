#!/bin/bash
# Submit only from the repository root. Analysis and pages stay in the private checkout.
set -euo pipefail
umask 077
test -s "${SKIN_H5AD:?Set SKIN_H5AD to the supplied mouse skin atlas}"
test -d "${YUMMER_ROOT:?Set YUMMER_ROOT to the Xenium run directory}"
export SKIN_H5AD YUMMER_ROOT
test -s results/yummer/perivascular/verification.json
test -s results/yummer/response/verification.json
mode="${1:---full}"
case "$mode" in
    --core|--full|--finish) ;;
    *) printf 'Usage: bash yummer/gtpase/run.sh [--core|--finish|--full]\n' >&2; exit 2 ;;
esac
mkdir -p runs/cache/yummer/{gtpase,logs} results/yummer/gtpase
submit_mouse_step() {
    local step="$1" mem="$2" predecessors="$3"
    shift 3
    local options=()
    if [[ "$predecessors" != - ]]; then
        options+=(--dependency="afterok:$predecessors" --kill-on-invalid-dep=yes)
    fi
    local job
    job=$(sbatch --parsable --account=XHX_LAB --job-name="gt-$step" --mem="$mem" --time=01:40:00 \
             "${options[@]}" "$@" yummer/run.sbatch yummer.gtpase.launch "$step") || return 1
    [[ "${job%%;*}" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$job" "$step" >&2
    # A cancelled dependency can return zero from sbatch --wait without ever running.
    if [[ "$step" == check || "$step" == verify ]]; then
        local ok="runs/cache/yummer/gtpase/.$step-${job%%;*}.ok"
        if [[ ! -s "$ok" || "$(<"$ok")" != "$step ${job%%;*}" ]]; then
            printf 'Missing completion record for %s job %s. Inspect the Slurm dependencies and logs.\n' "$step" "$job" >&2
            return 1
        fi
    fi
    printf '%s' "${job%%;*}"
}
if [[ "$mode" != --finish ]]; then
    if [[ "${GTPASE_FETCH:-0}" == 1 ]]; then
        sbatch --parsable --wait --array=0-19%3 --job-name=gt-wound-source --account=XHX_LAB \
            yummer/run.sbatch yummer.gtpase.wound_source fetch
    fi
    skin=$(submit_mouse_step intake 30G -)
    public=$(submit_mouse_step provenance 24G -)
    wound=$(submit_mouse_step wound_source 18G -)
    native=$(submit_mouse_step native 34G - --array=0-1)
    refs=$(submit_mouse_step references 8G "$skin")
    ko=$(submit_mouse_step knockout 14G -)
    clones=$(submit_mouse_step clones 12G -)
    diss=$(submit_mouse_step melanoma 18G - --array=0-5%3)
    bulk=$(submit_mouse_step skin 12G "$skin")
    mat=$(submit_mouse_step common_matrix 20G "$skin")
    papilla=$(submit_mouse_step papilla 14G "$public:$bulk:$mat:$refs")
    labels=$(submit_mouse_step atlas_model 14G "$papilla")
    hold=$(submit_mouse_step heldout 14G "$wound:$labels" --array=0-19%5)
    rep=$(submit_mouse_step replicate 8G "$hold")
    ctx=$(submit_mouse_step context_cells 14G "$hold" --array=0-20%6)
    context=$(submit_mouse_step context 12G "$ctx")
    spatial=$(submit_mouse_step spatial 12G "$native")
    distance=$(submit_mouse_step nearness 10G "$spatial")
    association=$(submit_mouse_step association 10G "$distance")
    map=$(submit_mouse_step panel_map 14G "$distance" --array=0-1)
    ranks=$(submit_mouse_step panel_map 6G "$map")
    compare=$(submit_mouse_step comparators 12G "$ko:$clones:$spatial:$refs")
    culture=$(submit_mouse_step culture_test 8G "$compare")
    program=$(submit_mouse_step repair 8G "$labels:$spatial")
    test_score=$(submit_mouse_step external_repair 8G "$program:$rep")
    submit_mouse_step check 8G "$test_score:$culture:$association:$ranks:$diss:$context" --wait
    printf '\n'
fi
if [[ "$mode" == --core ]]; then exit 0; fi
if [[ "$mode" == --finish ]]; then submit_mouse_step check 8G - --wait; fi
profile=$(submit_mouse_step profiles 12G -)
regional=$(submit_mouse_step regional 10G -)
roles=$(submit_mouse_step roles 12G -)
probe=$(submit_mouse_step probe_skin 14G -)
micro=$(submit_mouse_step micro 16G -)
markers=$(submit_mouse_step marker_check 12G -)
balance=$(submit_mouse_step balance 12G -)
fib=$(submit_mouse_step fibroblast 14G "$balance")
sorted=$(submit_mouse_step sorted_test 8G -)
paired_source=$(submit_mouse_step paired_source 30G -)
paired=$(submit_mouse_step paired_test 10G "$paired_source:$sorted")
synthesis=$(submit_mouse_step synthesis 10G "$balance:$paired")
response_source=$(submit_mouse_step response_source 16G -)
transfer=$(submit_mouse_step transfer_test 10G "$response_source")
projection=$(submit_mouse_step projection 14G "$transfer")
serial_source=$(submit_mouse_step serial_source 10G -)
serial=$(submit_mouse_step serial_test 10G "$serial_source")
geo=$(submit_mouse_step geography 6G -)
multi=$(submit_mouse_step multiplex 10G -)
myeloid=$(submit_mouse_step myeloid_context 18G "$multi:$micro:$roles")
mix=$(submit_mouse_step myeloid_mix 14G "$myeloid")
d4cells=$(sbatch --parsable --account=XHX_LAB --job-name=gt-d4cells --mem=6G --array=0-15%4 \
                yummer/run.sbatch yummer.gtpase.notch_cells)
d4nuc=$(sbatch --parsable --account=XHX_LAB --job-name=gt-d4nuc --mem=15G --array=0-1 \
              yummer/run.sbatch yummer.gtpase.notch_nuclei)
notch=$(submit_mouse_step notch 15G "${d4cells%%;*}:${d4nuc%%;*}")
matrix_cells=$(sbatch --parsable --account=XHX_LAB --job-name=gt-matrix --mem=17G --array=0-5%3 \
                     yummer/run.sbatch yummer.gtpase.stroma_cells)
matrix_rna=$(sbatch --parsable --account=XHX_LAB --job-name=gt-stroma-rna --mem=32G --array=0-1 \
                   yummer/run.sbatch yummer.gtpase.stroma_native)
stroma=$(submit_mouse_step stroma 16G "$markers:$roles:${matrix_cells%%;*}:${matrix_rna%%;*}")
metabolic=$(submit_mouse_step metabolic 18G "$roles")
rates=$(submit_mouse_step synthesis_rates 14G "$metabolic")
cycle_cells=$(sbatch --parsable --account=XHX_LAB --job-name=gt-synthesis-cells --mem=17G --array=0-9%5 \
                    --dependency="afterok:$metabolic" --kill-on-invalid-dep=yes \
                    yummer/run.sbatch yummer.gtpase.cycle_cells)
cycle=$(submit_mouse_step cycle 12G "${cycle_cells%%;*}:$metabolic")
submit_mouse_step verify 16G "$profile:$roles:$probe:$micro:$markers:$fib:$synthesis:$projection:$serial:$regional:$geo:$mix:$notch:$stroma:$cycle:$rates" --wait
printf '\n'
if [[ "${YUMMER_ANALYSIS_ONLY:-0}" == 1 ]]; then exit 0; fi
sbatch --parsable --wait --job-name=gt-report --time=01:30:00 --mem=20G --cpus-per-task=6 \
     --export=ALL,ARBOR_SCREEN_WORKERS=4 visual_review/review.sbatch reporting/build.py
sbatch --parsable --wait --job-name=gt-readback --mem=16G visual_review/review.sbatch -m yummer.gtpase.check_page

