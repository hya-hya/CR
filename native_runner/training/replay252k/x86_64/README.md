# 本机 x86_64 满批技能博弈

本页用于独立的 16.635.1 技能预训练基准。每阶段同时建立 1,024 个原生世界，保留对局计划、双方动作、技能回执、更新与轨迹。交叉博弈阶段包含 512 组换边。基准从技能预训练的阶段权重读取，结果写入独立目录。全卡组和速猪的回放预训练见[预训练说明](../README.md)。

## 使用

在仓库根目录运行。环境需要本机 Waydroid、已登记的国际服运行指纹、ADB、JDK、Android SDK 34、构建工具 36.1.0、NDK 27.3.13750724 和原训练使用的 CUDA 环境。可以用 `ANDROID_SDK_ROOT` 和 `ANDROID_NDK_HOME` 指定安装目录。以 `FL_TRAINING_SERIAL` 指定已连接的本机设备。输出路径必须是新的独立目录。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
source_run=/data/FL-skills-20261218
baseline=/data/FL-bench-5s/base
out=/data/FL-bench-x86/run-$(date +%s)
.venv/bin/python -m tools.benchmark_fl_skills "$source_run" "$out" --stages 13 14
.venv/bin/python -m tools.audit_fl_skills_benchmark "$source_run" "$baseline" "$out" --compare-abi --stages 13 14
```

选定的两个阶段从各自的正式父权重独立载入，第二阶段不读取第一阶段的实验权重。两边依次使用相同的阶段号做对照。审计时校验两套 ABI 的引擎和资源身份、建局配置、终局摘要、压缩与解压后的摘要，以及去除独立会话头后的全部轨迹正文。另报权重和优化器的最大绝对差。跨 ABI 的离线对照不能作为实战逐拍验收。

## 运行边界

- 启动前核验本机客户端、资源分包、热更清单和 Android 运行组件。只在本次独立临时目录构建和展开依赖。无界面进程只读加载已核验的 x86_64 引擎库，初始化原生资源类型和数据库后再建局。缺少规则数据或地图时拒绝启动。
- 只接受宿主用户的一条本地连接。训练命令和数据走 Unix 套接字，每次收到完整批次后按区间并行解包。首批按顺序绑定代号，后续按局隔离输入、差分帧、塔血和历史。宿主对任一段的长度、回执、帧或终局复读校验失败时拒绝更新。
- 历史编码只重算有新增事件或输入长度变化的视角，并按需填充到 128、256、512 或全部视角。每拍的合法动作、局势、价值、动作和落点采样仍执行全宽计算。
- 每批结束后复核运行文件和参考环境。权重、运行记录和计时写到输出目录，轨迹位于同级的 `<输出名>.arena/traces`。退出后释放独立进程和设备临时目录。未改动正式 APK 和原训练断点。

## 计时

`timing-013.json` 和 `timing-014.json` 中的 `stage_seconds` 包含排程、建图、采集、学习、归档回读、环境复核和实验权重写入，不含首次构建、进程启动和起始权重载入。每项用它单独判断是否小于 5 秒。`timing.collection` 包含建局、原生推进、通信、宿主核验和策略推理。`timing.engine` 仅为执行槽推进、读帧、编码及同步。三者不能相加。

在启动基准前设置 `FL_BATCH_PROFILE=1` 可另测并发工作量。`profile.advance_cpu_ns` 是各工作线程在原生推进和逐拍连续性检查中的累计 CPU 时间，`profile.cpu_ns` 含其他槽内工作。两者与经过时间不同，剖析本身也有开销。
