#!/usr/bin/env bash
set -eo pipefail
arm=native_whisper_merged
export B=__VENUS_BENCHMARK_ROOT__
export C="$B/codes/OmniInteract"
export F="$(cd "$(dirname "$0")" && pwd)"
export D="$(dirname "$F")/$arm"
case "$*" in
    "") ;;
    --smoke) D="$D/pilot" ;;
    *) echo "Usage: score.sh [--smoke]" >&2; exit 2 ;;
esac
export L="$D"
export P=__VENUS_WORK_PATH_015__ X="__VENUS_WORK_PATH_016__$arm"
export W="$P" Z="$L"
export OMNIINTERACT_REPO="$C" OMNIINTERACT_SCRATCH="$X"
export HF_HOME="$X/hf" XDG_CACHE_HOME="$X/cache" NUMBA_CACHE_DIR="$X/numba"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export USE_TF=0 USE_FLAX=0 USE_TORCH=1 DISABLE_ADDMM_CUDA_LT=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
mkdir -p "$P" "$X" "$D/logs"
exec 9>"$X/scoring.lock"; flock -n 9
rm -f "$D/scoring.done" "$D/judge.done"
if [[ "${1:-}" = --smoke ]]; then
    if [[ ! -s "$D/inference/1q1a/videos__0064/.done" ]]; then
        echo "Missing OmniInteract pilot. Run smoke inference first." >&2
        exit 1
    fi
elif [[ ! -s "$D/infer.done" ]]; then
    echo "Missing complete OmniInteract inference. Run inference first." >&2
    exit 1
fi
models=__VENUS_PATH_013__
aligner="$models/Qwen3-ForcedAligner-0.6B"
if [[ ! -d "$aligner" ]]; then
    echo "Missing local forced aligner: $aligner" >&2
    exit 1
fi
ln -sfn "$aligner" "$P/align"
align_python=__VENUS_PYTHON__
if [[ -n "${VENUS_ASR_PYTHON:-}" ]]; then align_python="$VENUS_ASR_PYTHON"; fi
scorer="$F/../dependencies/native_audio_v2"
export PYTHONPATH="$scorer:$scorer/evaluator:$F${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
if ! "$align_python" -Bu "$F/observe.py" aligned 0 1 > "$D/logs/observe.aligned.0.log" 2>&1; then
    echo "OmniInteract alignment failed. See $D/logs/observe.aligned.0.log." >&2
    exit 1
fi
__VENUS_PYTHON__ -Bu "$F/judge.py" --online-this-run > "$D/logs/judge.log" 2>&1
test -s "$L/judge.done"
__VENUS_PYTHON__ -Bu "$F/../dependencies/native_audio_v2/run_eval.py" --manifest "$D/aligned_manifest.json" \
    --input-mode aligned --timing-dir "$D/bounded/aligned" --out-dir "$D/scores/aligned" \
    --seed-cache "$D/judge_receipts"
date -Is > "$D/scoring.done"
