#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
exec 9>finalize.lock
flock -n 9
until test -s "$V/JUDGE_ROUTES.json"; do sleep 10; done
test -s "$Z/timing.verified"
"$PY" -Bu "$A/check_judge.py" final
bash "$A/offline.sh" final
date -Is > "$Z/full.verified"
