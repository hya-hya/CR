# 16.635.1 PPO 归档复核

下面的命令读取已归档的检查点和原始内存轨迹，并将复核结果写入 `ppo_audit.json`。

```bash
./.venv/bin/python -m tools.verify_ppo_fl16 --out artifacts/ppo/my-run
```

结果用于归档复核。国际服实战逐拍一致性使用 [实战存档逐拍验收](../README.md#实战存档逐拍验收)。
