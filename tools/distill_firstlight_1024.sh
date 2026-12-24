#!/usr/bin/env bash
# 离线混合蒸馏，教师和产物均留在独立蒸馏目录。
set -euo pipefail
cd "$(dirname "$0")/.."
export HOG_REPO="$PWD"
root="${HOG_DISTILL_ROOT:-$HOME/Documents/Codex/Hog26-offline/蒸馏}"
here="$root/throughput-1024-20261218/quality"
export PYTHONPATH="$PWD" FL_TRAINING_SERIAL="${FL_TRAINING_SERIAL:-192.168.240.112:5555}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
exec 9>>"$root/continued/run.lock"
flock -n 9 || { echo "训练设备正在使用" >&2; exit 1; }
exec .venv/bin/python "$here/launch.py" "$@"
