#!/usr/bin/env bash
set -Eeuo pipefail
# Relative user paths are resolved from the caller's directory.
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN:-python3}" -P -m demos "$@"
