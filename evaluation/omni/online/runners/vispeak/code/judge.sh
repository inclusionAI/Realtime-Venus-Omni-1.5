#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
exec "$PY" -Bu "$A/judge.py" "$@"
