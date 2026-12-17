# FL Royale 离线对战

默认对手是 **速猪 2.6 · 纯神经网络**。主包使用 16.635.1 原版引擎和本仓自训模型，无需登录或联网。ARM64 真机只需安装主包，启用 ARM64 转译的 x86_64 Waydroid 还需配套推理服务。

## 游戏内使用流程

1. 启动 **FL Royale**，等待内置资源校验完成并进入离线大厅。
2. 在 **收藏 → 卡组** 编辑自己的八张牌、形态和塔楼部队。
3. 点击大厅 **对战**，选择 **速猪 2.6 · 纯神经网络**。对手固定使用普通形态的野猪骑士、戈仑冰人、冰雪精灵、骷髅兵、火枪手、加农炮、火球和滚木，搭配公主塔。旧版保存的 AI 卡组不会覆盖这套配置。

## 快速构建与启动

在 `fl_royale/build.local.json` 中将 `base_apk` 指向已核验的 16.635.1 ARM64 底包，资源从包内读取。详见[构建指南](docs/build.zh-CN.md)。在仓库根目录执行以下命令。

```bash
./run_fl_royale.sh check
./run_fl_royale.sh run --rebuild --offline
```

更新模型后请用 `--rebuild` 重新生成安装包。直接运行 `./run_fl_royale.sh` 会复用已有的安装包。单独指定 `CKPT` 或 `--checkpoint` 会改用单个 V4 模型，绕过默认速猪清单。

## 代码目录

| 目录 | 内容 |
| --- | --- |
| `baseline/native_runner/probe` | 原版引擎对战桥、原生离线大厅、卡组存储、收藏解锁与真人触控时序 (`libcrprobe.so`) |
| `on_device` | 端上 Java 对战会话、模型选择界面与 Python FAIR 观测/动作适配 (`mobile_fair.py`) |
| `android_runtime_smoke/localapp` | 编译端上 Chaquopy Python 3.12 + ONNX Runtime 1.30.0 运行时载体的 Gradle 工程 |
| `resource_bootstrap` | 首次启动时校验并安装内置游戏热更资源的启动门Activity |
| `research/mobile_inference` | 本仓自训 V4 模型 ONNX 导出、布尔算子改写与 Torch/ORT 逐帧对齐校验 |
| `research/snapshot_bootstrap_review` | 原版引擎本地状态快照与场景启动代码 |
| `tools` | 环境核查、原始底包离线引导补丁、设备素材拉取、热更打包与 APK 合成签名工具 |

## 速猪模型与复核

[模型清单](config/ai_catalog.json)只列出 `hog26_tactics`。其 `replay_checkpoint` 指向仓库内的 `artifacts/replay252k/hog26-neural-20261217/best.pt`。该模型根据原生内存中的手牌、圣水、塔血、兵力和出牌历史决定等待、选卡和落点。端上沿用 V4 观测、合法动作掩码和动作解码，速猪决策由 `Hog26Policy` 执行。

2026 年 12 月 17 日的纯神经模型对冻结的上一版最强速猪进行 250 组同种子换边，446 胜、32 平、22 负，胜率 89.2%。另测 32 套留出卡组，对冻结全卡组模型取得 416/500 胜，上一版在相同排程取得 415/500 胜。这些成绩仅适用于本地 FL16 离线训练场。详见[测试与限制](../artifacts/replay252k/hog26-neural-20261217/报告.md)。

局势网络使用对手已经打出的牌和时间、双方可见兵力与塔血、己方手牌和圣水。出牌门、牌种和落点都由网络打分。运行时没有手写蓄水阈值、指定进攻路线或强制法术收尾。模型仍明显偏向单路进攻，有时会在其他单位也能击毁塔时放火球。

构建时校验两份训练权重的 SHA-256。可在 `dist/fl-royale.build.json` 中核对 `replay_checkpoint_sha256` 和导出文件 `replay.npz` 的摘要。启动时检查 `FirstlightLocal` 的速猪加载记录。对战中的 `Hog26` 日志记录决策次数，命令是否执行需另查原生回执和内存状态。

构建后可在仓库根目录运行 `fl_royale/.venv/bin/python -m unittest fl_royale.tools.test_replay_policy`，检查固定卡组、移动端打分和动作解码。
