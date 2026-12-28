# 16.635.1 PPO 归档复核

下面的命令读取已归档的检查点和原始内存轨迹，并将复核结果写入 `ppo_audit.json`。

```bash
./.venv/bin/python -m tools.verify_ppo_fl16 --out artifacts/ppo/my-run
```

结果用于归档复核。不用于推断真人对战表现。
