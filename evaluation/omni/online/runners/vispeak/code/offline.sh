#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
case "$1" in
   timing) until test -s "$V/INFERENCE_COMPLETE.json";do sleep 5;done;;
   final) test -s "$V/INFERENCE_COMPLETE.json"; test -s "$V/JUDGE_ROUTES.json";;
   *) exit 2;;
esac
"$PY" -Bu "$A/audit.py" "$1"
date -Is > "$Z/$1.verified"
