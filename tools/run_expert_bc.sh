#!/usr/bin/env bash
# Jasonmoonw/daybreak 同款 expert-BC 专精流程（本机单 AVD 引擎版）。
# 前置：emulator-5554 引擎已起（forward tcp:28000 -> 26789）。
# 用法：./tools/run_expert_bc.sh [updates]   默认 4 update
set -euo pipefail
cd "$(dirname "$0")/.."
UPDATES="${1:-4}"
HOG_DECK=e35f814fda17e26b35baa0923dfe2600da97aa38bcebef4aae62fabb673dda48

# 1) worker server（fork engine worker 继承当时代码——v4 改过必须重启）
if ! pgrep -f "remote_ppo_worker_server" >/dev/null; then
  env CUDA_VISIBLE_DEVICES="" nohup ./.venv/bin/python -u -X utf8 \
    -m native_runner.training.v4.remote_ppo_worker_server \
    --bind-host 0.0.0.0 --port 29900 --global-start 0 \
    --engine-count 1 --engine-base-port 28000 \
    --allow-worker-cpu-sharing \
    > /tmp/ppo_worker.log 2>&1 &
  echo "worker pid=$!"
  sleep 6
fi

# 2) trainer（SLURM_JOB_ID 只做字符串一致校验——与 topology 一致即可）
exec env SLURM_JOB_ID=local-1 ./.venv/bin/torchrun --standalone \
  --nproc-per-node=1 \
  -m native_runner.training.v4.train_ppo_self_play_cluster \
  --deck-pool artifacts/ppo/deck_pool.json \
  --checkpoint checkpoints/2_6hog_expert/hog26-specialist1.pt \
  --learner-deck-id "$HOG_DECK" \
  --fixed-learner-opponent-mix \
  --learner-opponent-focus-percent 40 \
  --learner-opponent-weighted-percent 40 \
  --learner-opponent-hard-percent 20 \
  --expert-bc-manifest artifacts/expert-bc-dataset/hog-expert-manifest.json \
  --expert-bc-coefficient 0.2 \
  --learner-action-temperature 0.1 \
  --learner-mix 0.1 \
  --frozen-action-temperature 0.1 \
  --upgo 0 \
  --critic-only-updates 10 \
  --critic-privileged \
  --kl-reference-coefficient 0.02 \
  --hold-slack-ticks 22 \
  --shaping-beta 0.1 \
  --margin 0.2 \
  --enemy-present-overflow-penalty 0.002 \
  --output-dir artifacts/ppo/expert-bc-run \
  --engine-ready artifacts/ppo/topology.json \
  --updates "$UPDATES" \
  --seed 1
