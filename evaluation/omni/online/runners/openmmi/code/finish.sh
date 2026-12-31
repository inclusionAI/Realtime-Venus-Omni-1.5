#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
B=__VENUS_BENCHMARK_ROOT__
TAG=__VENUS_RUN_NAME_033__
exec __VENUS_PYTHON__ "$script_dir/audit.py" \
    --run-dir "${VENUS_EVAL_RESULTS:-$B/results/omnimmi/${TAG#omnimmi_}}" \
    --labels "$B/sources/omnimmi/proactive_alerting.json" \
    --model "__VENUS_MODEL__" "$@"
