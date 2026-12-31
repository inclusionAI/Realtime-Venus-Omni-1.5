#!/usr/bin/env bash
set -Eeuo pipefail
# Keep PYTHON_BIN relative to the caller, even when launched outside the repo.
demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
py="${PYTHON_BIN:-python3}"
mode="${1:-all}"
usage() { echo 'Usage: bash demos/install.sh [model|web|all]'; }
if (( $# > 1 )); then usage >&2; exit 2; fi
case "$mode" in
  model|web|all) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
"$py" -B -c 'import sys
if sys.version_info < (3, 11):
    sys.exit("Realtime-Venus-Omni-1.5 demos require Python 3.11 or newer. Set PYTHON_BIN to a Python 3.11 or 3.12 interpreter.")'
requirements=()
if [[ "$mode" != web ]]; then
  requirements+=(-r "$demo_dir/requirements/model.txt")
fi
if [[ "$mode" != model ]]; then
  harness="$(dirname -- "$demo_dir")/harness"
  if [[ ! -f "$harness/pyproject.toml" ]]; then
    echo "The web host requires harness/ next to demos/." >&2
    exit 2
  fi
  requirements+=(-r "$demo_dir/requirements/web.txt" "$harness")
fi
exec "$py" -m pip install "${requirements[@]}"
