#!/usr/bin/env bash
# 单卡全量速猪训练，独立输出目录，保持验证和测试划分。
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(realpath artifacts/hog26-20261212)
usage() {
    echo "用法：$0 [输出目录 [--resume] [--stop-after-groups N]]" >&2
    exit 2
}
[[ ${1:-} != -* ]] || usage
out="${1:-$d/fast-$(date +%Y%m%d-%H%M%S)}"
if (( $# )); then
    shift
fi
control=()
while (( $# )); do
    case "$1" in
        --resume) control+=("$1"); shift ;;
        --stop-after-groups)
            control+=("$1" "${2:?请指定暂停前完成的分片组数}")
            shift 2 ;;
        *) usage ;;
    esac
done
mkdir -p "$d/tmp"
export TMPDIR="$d/tmp" OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "训练输出目录 $out"
exec .venv/bin/python -u -m tools.train_hog26 \
  --cache "$d/cache0" --cache "$d/cache1" --cache "$d/cache2" --cache "$d/cache3" \
  --holdout "$d/holdout" --out "$out" \
  --exclude artifacts/K-rebuilt-pilot/cache/validation_tags.txt \
  --exclude artifacts/K-rebuilt-pilot/cache/test_tags.txt \
  --exclude artifacts/K-gate-calibration/cache/validation_tags.txt \
  --exclude artifacts/K-gate-calibration/cache/test_tags.txt \
  --epochs 5 --learning-rate 0.00038 --warmup-steps 160 --cosine-min-lr 0.00002 \
  --location-head-stable --fast-il --lane-encoder --time-steps 48 --max-time-steps 360 \
  --balance-chunks --delay-neighbor-weight 0.02 --anticipation-weight 0.45 --validation-lanes 40 \
  --stage-shard --resident-gib "${HOG26_RESIDENT_GIB:-10}" --prefetch-depth 2 \
  --keep-best-only "${control[@]}"
