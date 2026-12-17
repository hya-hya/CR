# FL Royale 16.635.1 离线对战适配与验收记录

## 总体状态：已完成并实机全链路验收通过

已基于本机已核验的 `16.635.1` ARM64 底包（`lib/arm64-v8a/libg.so` SHA-256 `0b580222e5a3502cf153bb5e6297ec32d2b154b605b777c74873dd75722e4eaa`，Build ID `179ac4bd38c205bc5041d372a79f1c2f929b1c30`）与本仓自训 V4 模型 `hog26_lane4`（`checkpoint-step-00009265.pt`）完成独立离线客户端 `com.firstlight.offline` 适配，并同步提供 Waydroid x86_64 转译环境伴生推理服务 `com.firstlight.ortservice`（真机 ARM64 自动走进程内 ORT，零额外依赖）。

## 核心适配清单

1. **16.635.1 原生对战桥（`baseline/native_runner/probe/cr_probe_v16.cpp`）**
   - 严格校验 `libg.so` Build ID；在 `libndk_translation.so` 转译环境下自动 NOP 掉 `libg+0x00da35b0`（`0x97e90b53 -> 0xd503201f`）以绕过 ARMv8 SHA256 指令异常。
   - 安装 10 条逐字节校验 16 字节入口指纹的 inline hooks：
     - `GameMode::update` (`+0x00da1a80`)：冷启离线大厅、卡组同步、开战建局、返回大厅、对战背压保真；
     - `HomeMode::update` (`+0x00cbaef8`)：跳过服务条款弹窗（`scene+0x4d2`）、塔兵等级规范化与本地卡组定时持久化；
     - `MainBattlePage::buttonClicked` (`+0x00cd5ed4`)：校验 `page+0x148 -> +0x28` 拦截原版 Battle 按钮并拉起本仓模型选择框；
     - `GameApp::setPendingEvent` (`+0x007c79d8`) & `BadConnection::show` (`+0x008e5b28`) & `GameApp::reload` (`+0x007c74b0`)：抑制离线断网弹窗/图标与切后台重载；
     - `GameStateManager::isLocalAuthority` (`+0x011d403c`) & `GameStateManager::step` (`+0x011d3174`)：本地对局权威判定、每 5 拍采集完整 `ordinary` 观测（含 `dataGlobalId`/`shield`/`maxShield`）、消费 AI `ct=153` 出牌与 `ct=189` 技能命令、终局弹出结算；
     - `ct=153` (`+0x00e55efc`) & `ct=189` (`+0x00e57df4`) 执行钩子：核销人类玩家（owner=0）在 `player+0x248` 中的圣水预扣，防止双扣卡手。
   - 离线大厅使用 123 张满级卡牌、4 种满级塔楼部队和 7 条中性规则，双方默认 16 级，支持本地卡组二进制编解码持久化。
2. **端上观测与推理链路**
   - `on_device/python/mobile_fair.py` 接入 `native_runner.rich_synth.synth_rich_snapshot`，与本仓自训 V4 模型保持 100% 观测同口径。
   - `on_device/java/com/firstlight/offline/WaydroidPolicy.java` 与 `GameOrtBootstrap.java` 自动识别 `x86_64` 转译宿主走同签名 `com.firstlight.ortservice` Binder 推理，实体 ARM64 真机走进程内 `libonnxruntime.so`。
   - `LocalBattleRuntime.java` 与 `GameOrtBootstrap.java` 将 Chaquopy Python 与推理服务初始化推迟至主线程 Looper 空闲后执行，避免与 `createGameMain` 在转译层发生 `vfork` 死锁，并设置 `OPENBLAS_NUM_THREADS=1`。
3. **构建与安装管线**
   - `tools/engine_profiles.py`、`tools/build.py`、`tools/patch_ort_worker.py`、`tools/patch_local_runtime.py`、`fl_royale/__main__.py` 全面支持 16.635.1 离线打包、同签名生成 `dist/fl-ort-x86_64.apk` 及一键安装启动（`./run_fl_royale.sh run --offline`）。
   - 保持 `com.firstlight.offline` 独立包名并移除 `INTERNET` 权限，不干扰设备原装客户端。

## Waydroid 实机全链路游玩验收结果（2026-12-15）

- **环境**：Waydroid Android 13（`x86_64` + `libndk_translation`），分辨率 `1080x1920`，ADB `192.168.240.112:5555`。
- **资源与冷启**：18,151 项 16.635.1 资源包自动校验安装/复用（复用耗时 ~0.5s），10/10 原生 Hook 安装成功，零死锁、零 ANR、零 `Connection error` 弹窗。
- **推理服务**：同签名 `com.firstlight.ortservice` 加载本仓自训 `hog26_lane4` ONNX 耗时 ~450ms，局内单步推理耗时 **5.0~11.4 ms**。
- **原版大厅与卡组**：成功冷启 `mode=3` 原版离线大厅（122 张卡 + 4 种塔楼部队），本地卡组写入与重启恢复验证通过（`bytes=1026 consumed=1026`）。
- **完整人机对战（第 1 局）**：点击原版 Battle 按钮弹出「选择对战 AI」→ 选定「2.6 速猪」→ 进入原版战场（`mode=4 subtype=1`）→ 20.0 TPS 满速推进 1889 拍（94.3 秒、360 步 V4 决策），AI 连续注入骷髅兵、戈仑冰人、寒冰精灵、火枪手、野猪骑士、滚木等 `ct=153` 命令并完整物化推塔；人类玩家触控选牌下兵并精确核销圣水预扣（`tick=785`, `tick=822`）；最终 0-3 自然终局并弹出结算对话框。
- **多局循环与中途退出（第 2 局）**：点击结算弹窗「返回大厅」干净重建离线大厅（`result=1`）→ 再次点击 Battle 无缝开启第 2 局（`generation=2`）→ 对局中途按 Android Back 键弹出「退出本局？」并干净返回大厅（`Battle left generation=2`, `返回离线大厅 result=1`）。

## 本地双边 PPO 训练后端（`native_runner.training.v4.offline_backend_fl16`）

`fl16_backend()` 是 `--offline-backend 模块:工厂` 契约的真实 16.635.1 实现，返回 `cr-offline-ppo-v1` 身份：`engine_version=16.635.1`、`abi=arm64-v8a`、`engine_sha256=V16.libg_sha256`、`content_sha256=V16.scdb_sha256`、`offline_only=true`、`synchronous_steps=true`、`owners=[0,1]`。它不使用截图/OCR/帧缓冲；普通观测与 rich 快照都由 `ordinary` 内存帧合成。

独立训练包 `com.firstlight.ppo` 通过 ADB 转发到设备本地套接字
`localabstract:firstlight.ppo.v16`。启动、重复训练和审计见
[离线 PPO 操作说明](../../docs/ppo-offline-166351.md)。
