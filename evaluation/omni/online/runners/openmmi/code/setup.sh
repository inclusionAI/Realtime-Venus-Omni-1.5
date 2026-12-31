#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$script_dir/launch" "$@"
