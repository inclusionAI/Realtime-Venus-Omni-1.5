#!/bin/bash
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
source "$script_dir/env.sh"
exec 8>inference.lock
flock -n 8
export INTERACTION_NATIVE_FRAME_CACHE="$T/cache/interaction_frames"
if [ ! -s "$T/CHECKPOINT_VERIFIED.json" ]; then
    "$PY" -Bu "$A/stage.py"
fi
cmp "$T/CHECKPOINT_VERIFIED.json" "$Z/CHECKPOINT_VERIFIED.json"
"$PY" -Bu "$A/infer.py" "$@"
if [[ "${1:-}" != --smoke ]]; then
    bash "$A/offline.sh" timing
fi
