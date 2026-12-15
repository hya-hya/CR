# FL Royale（原版皇室战争离线对战 · 本仓自训 V4 模型）

**在 Android 真机或本机 Waydroid 上，使用 100% 皇室战争原版界面与原版 `libg.so` 引擎，完全离线挑战本仓自有数据训练的 V4 AI 模型。**

- **原版界面与原版引擎。** 完整运行皇室战争原生离线大厅、原版卡组编辑（含 `USE FOR AI` 对手配卡按钮）、对手模型选择弹窗、原版战场渲染及手牌触控下牌；物理、寻路、碰撞、出牌延迟与圣水结算全部由原版 `libg.so` 引擎执行。
- **完全离线、独立包名。** 引擎、热更资源、Python FAIR 观测与动作解码栈、ONNX Runtime Android 及本仓自训 V4 模型全部内置于独立 APK（`com.firstlight.offline`），移除 `INTERNET` 权限，无需联网、登录或后台电脑。
- **仅使用本仓自训模型。** 模型清单位于 `config/ai_catalog.json`（也可通过 `CKPT=<权重.pt>` 覆盖），严格绑定本仓自有管线产出的 V4 `.pt` 权重并校验 SHA-256，导出时逐帧核对 PyTorch 与 ONNX Runtime 的动作及循环隐藏状态一致性。
- **兼容 ARM64 真机与 x86_64 Waydroid。** APK 仅打包 `arm64-v8a` 原生库，既可安装在 Android 7+ ARM64 手机/平板上运行，也可在本机开启 ARM64 转译（`libndk_translation`）的 Waydroid 中直接安装游玩。

## 游戏内使用流程

1. 启动 **FL Royale**，首次运行由 `ResourceBootstrapActivity` 自动解压校验内置 `15.535.86` 资源后进入原版离线大厅。
2. 在 **收藏（Collection）→ 卡组（Decks）** 使用原版界面自由编辑 8 卡卡组（含 122 张支持卡牌、42 种觉醒、24 种英雄形态及 4 种塔楼部队，统一 11 级锦标赛标准）。
3. 点击卡组页的 **USE FOR AI** 可将当前卡组保存给 AI 对手，随后可独立更换玩家自己的卡组。
4. 点击大厅原版 **对战（Battle）** 按钮，在弹出的模型列表中选择要挑战的本仓自训 V4 模型。
5. 使用原版手牌和战场触控下牌对战，结算后返回原版大厅；卡组、昵称与外观在设备本地自动持久化。

## 快速构建与启动

完整构建说明见 [构建指南](docs/build.zh-CN.md)。在仓库根目录即可使用 `./run_fl_royale.sh`：

```bash
# 1. 核查工具链、本仓自训权重及底包输入状态
./run_fl_royale.sh check

# 2. 预编译本仓自训 V4 模型 ONNX、NDK 原版 C++ 桥接库与端上 Android 运行时（无需底包即可执行）
./run_fl_royale.sh prepare --offline

# 3. 准备 15.535.13 ARM64 底包与 15.535.86 热更资源（二选一）：
#    方式 A：将原始 nulls-royale.apk（或 cr-ai-offline-cache.apk）放入 fl_royale/user-provided/nulls-royale.apk，
#            将 15.535.86 update 目录放入 fl_royale/user-provided/runtime-update/
#    方式 B：连接已安装 15.535.13 并更新至 15.535.86 的设备/模拟器，一键拉取并校验：
./run_fl_royale.sh pull --serial <设备地址>

# 4. 一键打包签名原版离线 APK (fl_royale/dist/fl-royale.apk)，并安装启动至本机 Waydroid（或指定设备）
./run_fl_royale.sh
```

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
