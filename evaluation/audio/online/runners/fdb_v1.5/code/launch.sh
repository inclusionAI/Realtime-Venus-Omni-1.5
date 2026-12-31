#!/usr/bin/env bash
set -euo pipefail
umask 077
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
mode=""
if [[ "${WORLD_SIZE:-1}" != 1 || "${LOCAL_WORLD_SIZE:-1}" != 1 ]]; then
    echo "Run one process directly with bash code/launch.sh" >&2
    exit 2
fi
case "${1:-}" in
  --with-server|--server-only) mode="$1"; shift ;;
  -h|--help)
    echo "launch.sh [--with-server] MERGED_MODEL_DIR --task TASK --data_root DIR [inference options]"
    echo "launch.sh --server-only MERGED_MODEL_DIR"
    echo "launch.sh --task TASK --data_root DIR [--server_url URL] [inference options]  (existing server)"
    echo "Settings: GPU_ID MODEL_PATH BASE_PORT LOG_DIR READY_TIMEOUT PYTHON_BIN"
    ;;
esac
if [[ -n "${1:-}" && "$1" != -* ]]; then
    export MODEL_PATH="$1"
    shift
    mode="${mode:---with-server}"
fi
if [[ -n "$mode" ]]; then
    : "${MODEL_PATH:?Provide the merged model directory}"
    visible="${CUDA_VISIBLE_DEVICES:-0}"
    export GPU_ID="${GPU_ID:-${visible%%,*}}"
    if [[ ! "$GPU_ID" =~ ^[0-9]+$ ]]; then
        echo "GPU_ID must be one numeric device index" >&2
        exit 2
    fi
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    export BASE_PORT="${BASE_PORT:-22500}" READY_TIMEOUT="${READY_TIMEOUT:-500}"
    exec "${PYTHON_BIN:-python3}" -Bu "$script_dir/manage_servers.py" "$mode" "$@"
fi
export CUDA_VISIBLE_DEVICES=""
exec "${PYTHON_BIN:-python3}" -Bu "$script_dir/evaluate_fdb_v1_5.py" "$@"
