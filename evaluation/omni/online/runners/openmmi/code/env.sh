set -eo pipefail
umask 077
export B=__VENUS_BENCHMARK_ROOT__
export TAG=__VENUS_RUN_NAME_033__
export CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN="${VENUS_EVAL_RESULTS:-$B/results/omnimmi/${TAG#omnimmi_}}" LOG="__VENUS_WORK_PATH_005__$TAG"
export WT="__VENUS_MODEL__"
export OMNIMMI_BIN="${OMNIMMI_BIN:-$(dirname "$(command -v ffmpeg)")}"
export PY=__VENUS_PYTHON__ INTERACTION_FPS=2 HF_HOME="$LOG/hf"
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="$LOG/numba" XDG_CACHE_HOME="$LOG/xdg"
export PYTHONPATH="$CODE/../dependencies/omnimmi_duplex${PYTHONPATH:+:$PYTHONPATH}"
cd "$CODE"
