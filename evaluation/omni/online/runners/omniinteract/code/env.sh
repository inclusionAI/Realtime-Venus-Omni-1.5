#!/usr/bin/env bash
case "${1:-}" in
    realtime_venus_v15|venus) ;;
    *) printf '%s\n' 'Usage: source env.sh realtime_venus_v15' >&2
       return 2 ;;
esac

omni_eval_code="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
omni_eval_repo="${OMNIINTERACT_REPO:-$(dirname "$omni_eval_code")}"
export OMNIINTERACT_SCRATCH="${OMNIINTERACT_SCRATCH:-__VENUS_WORK_PATH_012__}"
export OMNIINTERACT_REPO="$omni_eval_repo"
export HF_HOME="$OMNIINTERACT_SCRATCH/hf/${CUDA_VISIBLE_DEVICES:-default}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$OMNIINTERACT_SCRATCH/cache" NUMBA_CACHE_DIR="$OMNIINTERACT_SCRATCH/numba"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 USE_TF=0 USE_FLAX=0 USE_TORCH=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false DISABLE_ADDMM_CUDA_LT=1
export PYTHONPATH="$omni_eval_code${PYTHONPATH:+:$PYTHONPATH}"
unset omni_eval_code omni_eval_repo
