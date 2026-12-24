# 构建 FL Royale 原版离线 APK

[返回概览](../README.zh-CN.md)

构建环境：Linux（或 Windows / macOS）、Python 3.12、JDK 17，以及 Android SDK `platforms/android-34`、`build-tools/36.1.0`、`ndk/27.3.13750724`。App 内置 ONNX Runtime Android 1.30.0、Chaquopy Python 3.12 与 NumPy 1.26.2（`arm64-v8a`）。

## 1. 准备底包

默认速猪专精需要 **16.635.1 ARM64** 底包。在 `fl_royale/build.local.json` 中将 `base_apk` 指向本地 APK。构建工具默认从该包读取配套资源，详见 [16.635.1 适配记录](compat-16.635.1.md)。

### 旧版 V4 配置使用的 15.535.13 底包与 15.535.86 热更资源

原版 C++ 桥接层（`baseline/native_runner/probe`）绑定已核验的 **15.535.13 ARM64** 引擎与 **15.535.86** 热更数据。本构建链已内置原包离线引导补丁（`tools/patch_base_bootstrap.py`），**无需依赖外部 `FirstLight_CR` 仓库或 Windows PowerShell 脚本**，直接支持以下任一底包输入：

- **原始未修改的 15.535.13 ARM64 APK**（`lib/arm64-v8a/libg.so` SHA-256 为 `110aa2b5cac391c498645e072b0d88729428c2c2845e7e2737ca8ee979059783`）
- 或已打过初始离线引导的 `cr-ai-offline-cache.apk`

同时准备完成 `15.535.86` 更新后的 `update` 目录（含 `fingerprint.json`，SHA-256 为 `e0cb2fb9eb2fdd0df1afcb00df3e3ba61cf25aa8b24e39c17cc391d952a4e339`）：

- **直接放置文件**：
  - 底包：`fl_royale/user-provided/nulls-royale.apk`（或 `cr-ai-offline-cache.apk`，也可在 `build.local.json` 的 `base_apk` 指定路径）
  - 热更目录：`fl_royale/user-provided/runtime-update/`（目录内直接包含 `fingerprint.json` 与下载资源）
- **或从已连接的设备/模拟器一键拉取并自动校验指纹**：

```bash
./run_fl_royale.sh pull --serial 127.0.0.1:16384
```

## 2. 核对离线模型

默认构建使用[模型清单](../config/ai_catalog.json)中的两款对手。权重路径相对清单所在目录解析，构建前会核验各自的 SHA-256。

- FL Royale 师生训练第 7 轮（`hog26_tactics`）使用 `replay_checkpoint` 导出 `replay.npz`，是默认对手。手机和模拟器共用随 APK 打包的规则账本。
- FirstLight 专精 2（`firstlight_hog26_legacy`）使用 `checkpoint` 导出 `policy.onnx`。在 x86_64 Waydroid 上运行此模型时，请使用与主包同次构建、同签名的 `fl-ort-x86_64.apk`。

## 3. 核查环境与预编译端上组件

即使在尚未放入游戏底包前，也可独立验证工具链并预编译FirstLight ONNX、原版 C++/ARM64 探针 `libcrprobe-local-app.so` 与端上 Android 运行时：

```bash
# 核查工具链、模型与输入文件状态
./run_fl_royale.sh check

# 预编译FirstLight ONNX + NDK C++ 探针 + Gradle 端上运行时（支持 --offline 纯本地缓存构建）
./run_fl_royale.sh prepare --offline
```

## 4. 构建签名 APK 并安装至 Waydroid 或真机

底包与热更就位后：

```bash
# 仅构建并签名 fl_royale/dist/fl-royale.apk（附带 fl-royale.build.json 摘要回执）
./run_fl_royale.sh build --offline

# 安装已构建的主包与配套服务并启动。若只更新了权重或清单，请用 ./run_fl_royale.sh run --rebuild --offline
./run_fl_royale.sh

# 安装至指定 Android 手机或模拟器
./run_fl_royale.sh run --adb ~/Android/Sdk/platform-tools/adb --serial <设备序列号>
```

构建完成后 `inspect_apk` 会自动核验包名（`com.firstlight.offline`）、离线无网络权限、纯 `arm64-v8a` 原生库集合、`libg.so`/`libcrprobe.so` 摘要、热更资源包摘要及全部内置模型摘要。

离线对战通过应用进程内的 JNI 交换观测和动作。Waydroid 的独立推理服务通过 Android Binder 通信。APK 检查同时拒绝旧的 TCP 对战客户端类。
