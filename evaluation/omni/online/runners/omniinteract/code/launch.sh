#!/usr/bin/env bash
set -eo pipefail
OI_FRONTEND=native_whisper_merged
B=__VENUS_BENCHMARK_ROOT__
F="$(cd "$(dirname "$0")" && pwd)"
D="$(dirname "$F")/$OI_FRONTEND"
X=__VENUS_WORK_PATH_013__
export OI_CHECKPOINT="__VENUS_MODEL__"
export OMNIINTERACT_REPO="$B/codes/OmniInteract"
export OMNIINTERACT_SCRATCH="$X"
export OMNIINTERACT_DATA_ROOT="${OMNIINTERACT_DATA_ROOT:-$B/sources/OmniInteract/data}"
if [[ ! -d "$OMNIINTERACT_DATA_ROOT" && -d "$OMNIINTERACT_REPO/data" ]]; then
    export OMNIINTERACT_DATA_ROOT="$OMNIINTERACT_REPO/data"
fi
mkdir -p "$X"
export PYTHONPATH="$F${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$X/hf" XDG_CACHE_HOME="$X/cache" NUMBA_CACHE_DIR="$X/numba"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export USE_TF=0 USE_FLAX=0 USE_TORCH=1 DISABLE_ADDMM_CUDA_LT=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
mkdir -p "$D/logs"
exec 9>"$X/$OI_FRONTEND.lock"; flock -n 9
run_inference() {
    export CUDA_VISIBLE_DEVICES="$1" HF_MODULES_CACHE="$X/hf/modules/$1"
    shift
    __VENUS_PYTHON__ -Bu "$F/evaluate.py" infer \
        --checkpoint "$OI_CHECKPOINT" --checkpoint-id realtime_venus_omni_1_5 \
        --scratch "$X" --data-root "$OMNIINTERACT_DATA_ROOT" "$@"
}
selection="${OMNIINTERACT_DEVICES:-${CUDA_VISIBLE_DEVICES-}}"
if [[ "${1:-}" = --smoke && -n "${OMNIINTERACT_SMOKE_DEVICES:-}" ]]; then
    selection="$OMNIINTERACT_SMOKE_DEVICES"
fi
if [[ -z "$selection" && -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    listing="$("${VENUS_DEVICE_SMI:-nvidia-smi}" --query-gpu=index,memory.used --format=csv,noheader,nounits)"
    selection="$(awk -F, '$2 < 512 && count++ < 8 {print $1}' <<< "$listing" | paste -sd, -)"
fi
IFS=, read -r -a cards <<< "$selection"
if (( ${#cards[@]} == 0 )); then
    echo 'Select available devices with OMNIINTERACT_DEVICES or CUDA_VISIBLE_DEVICES.' >&2
    exit 1
fi
sample=1q1a/videos__0064
if [[ "${1:-}" = --smoke || ! -s "$D/pilot/inference/$sample/.done" ]]; then
    run_inference "${OMNIINTERACT_SMOKE_DEVICES:-${cards[0]}}" --run-dir "$D/pilot" --sample "$sample"
fi
test -s "$D/pilot/inference/$sample/.done"
echo SMOKE_PASSED "$OI_FRONTEND"
if [[ "${1:-}" = --smoke ]]; then exit 0; fi
rm -f "$D/infer.done"
date -Is > "$D/infer.started"
pids=()
for i in "${!cards[@]}"; do
    (
        for attempt in 1 2 3; do
            if run_inference "${cards[i]}" --run-dir "$D/full" --shard-count "${#cards[@]}" --shard-index "$i"; then
                date -Is > "$D/lane.$i.done"
                exit 0
            fi
            sleep 10
        done
        exit 1
    ) > "$D/logs/infer.$i.log" 2>&1 &
    pids+=("$!")
    sleep 0.7
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
date -Is > "$D/infer.done"
