# 16.635.1 离线 PPO 重复训练

在仓库根目录运行下列命令。首次使用本仓模型目录中校验过的 V4 权重，之后每次在同一目录追加一轮。

```bash
./.venv/bin/python -m tools.train_ppo_fl16 --out artifacts/ppo/my-run --rounds 1
```

连接一台已授权的 ADB 设备。多设备时加 `--serial`。首次需要安装时加 `--install`，
需要从本地资源重新构建并安装时加 `--build`。训练使用独立包 `com.firstlight.ppo`，
由脚本管理本次 ADB 转发。每个训练会话只使用一个离线环境，双方均由策略控制。

- 默认每次增加 4 轮，每轮采集 4 局速猪镜像，每批优化 2 次，CPU 采集、CUDA 更新。
  新任务可用 `--matches-per-update 1` 减到每轮一局，或用 `--device cpu` 在 CPU 更新。
- `--rounds N` 每次追加 N 轮。`--updates N` 指定累计目标，须大于已完成轮数。两者互斥。
- `--resume` 要求目录已有断点。省略时自动识别。续训恢复权重、优化器和随机状态，
  按累计轮号生成新对局。更换配方、初始权重或环境时使用新目录。
- 每次续训前与训练结束后核查断点链、双侧决策、原生终局、奖励和优化步数。
  目录只有日志却没有断点时停止，保留现场。请保留初始权重、所有
  `ppo-step-*.pt`、`ppo_metrics.jsonl` 和 `traces/`，它们共同构成审计证据。

单独复核可执行 `./.venv/bin/python -m tools.verify_ppo_fl16 --out artifacts/ppo/my-run`。
结果写入 `ppo_audit.json`。此报告只验证离线训练，不代表实战回放逐拍一致。

底层 `ppo_selfplay` 仍显式使用 `--resume`。本地工厂接口见
[离线后端契约](../native_runner/training/v4/offline_backend.py)和
[16.635.1 实现](../native_runner/training/v4/offline_backend_fl16.py)。
