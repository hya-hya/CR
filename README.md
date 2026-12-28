# CR：皇室战争 AI 训练

用回放模仿学习和离线对局强化学习，训练会打 2.6 速猪的皇室战争模型。对局全部在本机离线引擎中进行，观测来自引擎的结构化状态，不使用截图或图像识别。

![FL Royale](docs/assets/firstlight-cr.png)

## 训练结果

统计截至 2026-12-24。

- 回放预训练使用约 25 万场对局，按整局划分训练、验证和测试。
- 奖励训练完成 351 轮，共 359,424 场离线终局，每轮 1,024 场并发。
- 最近一轮（第 351 轮）对五套卡组的混合胜率为 39.36%（403/1,024）。
- 这是训练内成绩，对手是固定权重的 FirstLight 专精 2，不代表对真人的胜率。

逐轮数据和配方差异见 [训练报告](docs/training-results.md) 与 [全部轮次 CSV](docs/training-rounds.csv)。

## 训练流程

1. **回放预训练**：从历史对局学习何时出牌、选牌和落点，同时预测对手圣水、牌序和下一次出牌。
2. **奖励训练**：每轮在本机离线引擎里打 1,024 场，用胜负和塔血变化更新策略。
3. **端上对战**：导出模型，在 Android 离线应用中与 AI 对战，无需登录或联网。

## 目录

| 路径 | 内容 |
| --- | --- |
| [fl_royale/](fl_royale/README.zh-CN.md) | 离线对战应用、每轮 1,024 场的奖励训练和独立评估 |
| [native_runner/training/replay252k/](native_runner/training/replay252k/README.md) | 25 万场回放预训练、训练场和技能训练 |
| `native_runner/training/v4/` | V4 模型、模仿学习、PPO 和离线评估 |
| `native_runner/battle_env.py`、`contracts.py` | 观测、动作和奖励契约 |
| `native_runner/resource_compiler/` | 从自备资源编译卡牌与机制表 |
| `memreader/` | 对局记录的帧归一化和运行环境指纹 |
| `tools/` | 训练、评估、测速和数据整理脚本 |
| `docs/` | 训练报告与逐轮统计 |

## 安装

需要 Python 3.12。训练需要支持 BF16 的 CUDA 显卡和 C++17 编译器。

```bash
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt pytest
./.venv/bin/python tools/check_install.py
./.venv/bin/python -m pytest -q
```

仓库不含游戏安装包、模型权重、回放数据和国际服卡表。需要卡表的功能，请先用自备安装包按 [卡表说明](native_runner/data/competitive_intl/README.md) 生成。没有 CUDA 版 PyTorch 时，相关测试会自动跳过。

## 使用

### 奖励训练

```bash
python -m fl_royale.train_rewards <已有师生训练目录> --check
python -m fl_royale.train_rewards <已有师生训练目录>
```

配方、断点和评估方法见 [FL Royale 正规训练](fl_royale/README.zh-CN.md#正规训练)。

### 模型预训练

- [全卡组事件模型和速猪 2.6 回放专精](native_runner/training/replay252k/README.md)使用固定的 25 万场事件缓存。从随机权重开始时执行一轮，保存回放断点。
- V4 策略使用 `native_runner.training.v4.train_imitation_cache` 学习缓存中的专家动作。C++ 核心计算带掩码的模仿损失，WAIT 行只计算出牌门。首次运行需要 C++17 编译器，可用 `CXX` 和 `TORCH_EXTENSIONS_DIR` 指定编译器和扩展缓存。
- V4 价值头预训练使用 `native_runner.training.v4.critic_offline`，输入为已有 V4 权重和专家对局清单，使用对局结果监督价值头。

### 速猪专家标签重建和独立评估

重建工具把本地原始回放动作对齐到命令下发拍，并用缓存中的合法候选和五拍内圣水扣款筛选标签。
无法核验的专家窗退出动作损失，价值目标继续使用自己的掩码。训练和验证按完整回放划分。
按整局准备训练、验证和测试清单，并指定新的输出目录。

```bash
./.venv/bin/python -m tools.rebuild_hog_training_cache \
  --index artifacts/K/cache/index.json --out artifacts/K-rebuilt-cache \
  --shards 0 23 56 112 --validation-shards 56 --test-shards 112

./.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=1 --module \
  native_runner.training.v4.train_imitation_cache \
  --index artifacts/K-rebuilt-cache/index.json --train-tags artifacts/K-rebuilt-cache/train_tags.txt \
  --validation-tags artifacts/K-rebuilt-cache/validation_tags.txt --output-dir artifacts/K-rebuilt-trial \
  --expected-world-size 1 --shards-per-rank 1 --torch-threads 4 --seed 71 \
  --gate-act-weight 8 --gate-prior-correction --learning-rate 3e-5
```

将验证标签换成 `test_tags.txt`，加 `--evaluate-checkpoint` 及对应权重路径，即可评估留出的测试局。
`--gate-prior-correction` 仅在损失内补偿 ACT 加权带来的先验偏移，验证报告使用原始模型概率。
`decision_nll` 衡量专家整步动作的似然，`act_decision_nll` 单独衡量真实出牌帧。
### 单卡全量速猪快速预训练

在仓库根目录运行下方脚本即可从随机初始化开始训练。它读取 `artifacts/hog26-20261212/`
下的 `cache0` 至 `cache3` 和 `holdout`，并排除下文列出的历史留出对局。所有观测均来自本仓
内存记录和原生引擎重建的结构化缓存。建议在输出盘预留至少 2 GiB。

```bash
./tools/train_hog26_fast.sh
```

默认跑 5 轮。脚本新建带时间戳的目录，也可以传入尚不存在的目录。
每轮用相同的整局验证集选优，先比较出手时机损失 `timing_nll`，再比较整步决策损失和出牌帧损失。
选定权重后只跑一次独立测试。
`best.pt` 指向选中权重，`selection.json` 记录选择依据，测试结果在 `test/train-metrics.jsonl`。
脚本启用 `--keep-best-only`，测试成功且所有检查点与日志核对一致后，仅清理本次运行产生的其他权重。
`timing.jsonl` 每次调用追加一行，记录训练与验证、独立测试和从参数检查到清理结束的耗时。
`resume` 和 `completed` 区分续训、暂停和完成。要计入解释器和模块启动，用 `time ./tools/train_hog26_fast.sh`。
暂停后用相同参数从完整检查点恢复。用旧版快速脚本创建的五轮目录会沿用原计算路径。

```bash
./tools/train_hog26_fast.sh artifacts/hog26-20261212/fast-new --stop-after-groups 48
./tools/train_hog26_fast.sh artifacts/hog26-20261212/fast-new --resume
```

在 2026-12-12 这批缓存上，训练集有 4,498 局，验证集 160 局，测试集 159 局。
训练每轮 3,149,777 帧，分 114 组，五轮共 15,748,885 帧、9,265 次参数更新。
时间窗从 48 步按剩余轨迹数调整，最长 360 步。随机种子为 71。

快速版的 `--lane-encoder` 按双方和左右路汇总塔与单位，使用稀疏关系、过河距离、
单位年龄和圣水阈值。循环网络每个决策步都更新，训练时仅在需要解码动作时计算落点。
选卡时，每个候选分别查询场面。计算落点时，把塔和单位的内存坐标按格心距离分配给相邻格。
`--balance-chunks` 在不增加更新次数的前提下调整时间窗，尽量增加最小批次中的有效帧数。
所有轨迹按原时间顺序递推，完整保留等待帧、出牌帧和原监督掩码。

快速脚本用 `--anticipation-weight 0.45` 训练我方后续出牌预测，用 `--opponent-weight 0.3`
训练对手预测。后者要求 `--lane-encoder --fast-il`，支持普通批次和 CUDA 图。直接调用
`tools.train_hog26` 时省略对手权重或设为零即可关闭。续训沿用原配置，旧权重仍可加载。
峰值学习率 0.00038，预热 160 步，余弦衰减至 0.00002。脚本将出牌门和延迟的损失乘以 1.5，并按验证集的
`timing_nll` 选优。该指标将等待或出牌的负对数似然与实际出牌帧的延迟档负对数似然相加，按可信决策帧数归一化。

#### 对手圣水、牌序与出牌预判

四项损失等权取平均后乘以对手权重，梯度回传到策略共用的编码器和循环网络。
对手预测头只在模仿训练和评估时计算。在线推理仍使用当前及历史观测。

| 任务 | 监督内容 | 验证指标 |
|---|---|---|
| 圣水 | 当前余额，旧缓存使用公开跟踪器给出的上界 | `elixir_mae`，单位为圣水 |
| 牌序 | 每张牌在手记为 0，距回手还需轮转 1 至 4 张按队列位置标注 | `cycle_accuracy` |
| 出牌时机 | 未来 4、12、24 个决策步（1、3、6 秒）内是否出牌 | `play_timing_accuracy`，实际出牌窗口另计 `play_recall` |
| 出牌身份 | 在确有出牌的窗口内预测第一张牌 | `play_card_accuracy`，时机和牌名同时命中记入 `play_joint_recall` |

新生成的速猪分片用 `opponent_labels=memory-v1` 标记。生产器在稳定的决策拍单独保存
对手圣水、四张手牌及四张循环牌，只作为训练标签。旧分片使用公开圣水上界和已亮牌的轮转估计，
无法还原真实余额或未亮牌。验证日志分别使用 `opponent_memory_` 和 `opponent_public_` 前缀，
分母见相应的 `_count`。出牌指标合并三个窗口统计，同一决策步可贡献多个窗口。

判断出牌时，按卡牌身份核对轮转、入队和费用变化。完整观察到窗口内没有出牌才标为等待。
遇到换局、无效帧、轮转与扣费冲突或时间块结束就停止查找。公开跟踪器若同时标出超过四张
在手牌或同一队列位置出现多张牌，整帧退出对手监督。公开估计的命中率仅表示与跟踪记录的一致性。
对手预测指标单独记录，不参与选轮。

`--lane-graph` 先核验原始观测、动作 UID、合法性与监督掩码，再按原时间窗紧凑存储有效实体、
子体、关系和事件，保留组号与引用。编码和动作解码使用 CUDA 图，LSTM 按实际时间和批量用
FP32 融合递推。超出预设容量的时间块按真实大小执行，不截断。此路径限定单卡 BF16、固定形状的
速猪缓存、每帧至多一次出牌，且无动态效果、候选实体来源或局中重置。其他数据用通用训练器。
验证、测试和推理共用普通模型路径。浮点归约顺序可产生小幅差异。

`--delay-phase` 仅从当前剩余时间推算决策窗的奇偶，分别学习 5 档出牌延迟偏置，
共增加 10 个零初始化参数。旧权重保持原结构。`--average-last-epoch` 在末轮每组结束后记录一次
参数的等权平均，只在末轮训练结束后用于验证和保存。中途检查点同时保留训练参数、优化器、
平均权重和进度，暂停次数不影响平均的采样位置。

`--stage-shard` 将原始分片送入显存后按时间取批。四路预读保持训练顺序。训练批次只在本进程
跨轮复用，复用前核对原分片元数据与压缩文件 SHA-256。默认缓存上限为 10 GiB 显存和启动时
可用显存的一半中的较小值，其中至多 512 MiB 用于验证。其余训练批次可用主机内存，最多
24 GiB，且不超过启动时可用内存扣除 16 GiB 后的一半。两边都放不下的分片每轮重新读取。
模型、激活、临时分片和预读缓冲另占空间。设置 `HOG26_RESIDENT_GIB=0` 关闭跨轮缓存，
续训须保持相同设置。硬件、缓存和其他进程的占用会影响耗时。

要保留原模型结构和更新计划，可在下文原版命令上仅加 `--fast-il --prefetch-chunks --validation-lanes 40`。
`--fast-il` 在检查原始输入后裁掉整批未使用的尾列，保留稀疏索引和引用。
无中途重置的时间块使用融合 LSTM，其余块逐拍重置。此选项还会预读下一个验证分片。
分片较大时，Linux 加载器通过匿名内存文件映射张量，保留压缩与解压后的双重摘要校验。
使用 `tools.benchmark_v4_training il-full` 追加 `--fast-il` 可在同一结构、同一检查点上对照计算速度。

### 扩大速猪训练集与选取权重

`tools.train_hog26` 从随机初始化开始单卡训练。输入为本仓原生引擎生成、经
`tools.rebuild_hog_training_cache` 重建的速猪缓存。每个训练目录提供
`train_tags.txt`，留出目录提供 `validation_tags.txt` 和 `test_tags.txt`。
数据来源契约不同、对局跨集合重复或命中历史排除名单都会中止启动。

```bash
d=artifacts/hog26-20261212
./.venv/bin/python -m tools.train_hog26 \
  --cache "$d/cache0" --cache "$d/cache1" --cache "$d/cache2" --cache "$d/cache3" \
  --holdout "$d/holdout" --out "$d/new-run" \
  --exclude artifacts/K-rebuilt-pilot/cache/validation_tags.txt \
  --exclude artifacts/K-rebuilt-pilot/cache/test_tags.txt \
  --exclude artifacts/K-gate-calibration/cache/validation_tags.txt \
  --exclude artifacts/K-gate-calibration/cache/test_tags.txt \
  --epochs 3 --learning-rate 6e-5 --warmup-steps 300 --cosine-min-lr 6e-6
```

训练使用 ACT 权重 8 和先验校正。学习率先线性预热，再按实际分组的更新总数余弦衰减。
原训练器省略 `--cosine-min-lr` 和 `--warmup-steps` 时仍可使用恒定学习率。
单卡单分片的 C++ 预编码训练默认直接使用按时间排列的缓存张量，每个时间块开始时
同步移除已结束的轨迹及其循环状态。每次更新仍使用原来的有效帧和监督掩码。
日志中 `owner_frames` 为实际轨迹帧数，`computed_frames` 包含填充，`padding_frames` 为两者之差。
直接运行训练器可传 `--no-compact-batches` 做对照。批量变化可能引起混合精度舍入差异。

在仓库根目录运行 `python3 -m tools.gpu_training` 可同时查看 GPU、训练进程、有效帧吞吐、
进度、日志更新时间和磁盘余量。持续刷新用 `watch -n 3 python3 -m tools.gpu_training`。
命令从 NVIDIA 驱动查询计算进程，按训练进程的输出目录读取指标，不加载模型。
同一输出目录只允许一个训练任务写入。

新训练可追加 `--time-steps 40 --max-time-steps 80`。
单卡紧凑批次下，当部分轨迹结束时，时间窗按剩余轨迹数从 40 步逐渐增加到最多 80 步。
40 条轨迹的起始预算由原来的 960 帧提高到 1,600 帧，显存还受实体数量等因素影响。
自适应时间窗会改变截断反传长度和更新次数，余弦调度按新计划计算。用独立输出目录训练，
按验证集评估效果。可单独加 `--prefetch-chunks` 让 CPU 后台预组装下一时间块，保持原更新边界。

`--validation-lanes 40` 将验证和测试批次上限设为 40 条轨迹，双侧轨迹保持同批。
省略时沿用每批八局。训练时间窗改变后必须启动独立训练，不能沿用旧余弦调度。

已停止的任务若日志末行是完整检查点，可在原 `tools.train_hog26` 命令后加 `--resume`，
沿用输出目录、训练划分和总轮数。续训恢复优化器、学习率进度和单卡随机状态，并继续选优和留出测试。
单卡训练和验证直接在本机运行，无需初始化 NCCL。多卡仍使用 torchrun。
可加 `--stop-after-groups 1` 让本次任务完成一组就保存并暂停。该选项只限定本次运行，
不改变总轮数和学习率计划，暂停期间不执行最终选优或留出测试。

若任务在两次保存之间中断，先从原目录复制最后一个完整检查点及之前的训练记录到新目录。

```bash
d=artifacts/hog26-20261212
./.venv/bin/python -m tools.recover_hog26 --from-run "$d/train" --out "$d/recovered"
```

恢复工具核对检查点编号、训练进度、缓存索引和训练及验证标签摘要，并校验复制前后的文件内容。
原目录保留未保存的日志，恢复后从检查点重新计算这部分训练。复用原 `tools.train_hog26` 命令，
把 `--out` 改到新目录并追加 `--resume`。已进入最终选优或测试的任务不能通过此工具重开。

使用本仓检查点和一个含 40 条训练轨迹的分片做完整批次测速。建议独占显卡运行。
基准在内存中恢复相同模型和优化器，固定检查点学习率，交错测量两种路径各两次，
逐次核对各损失项样本数。计时包含取帧、前向、反向、裁剪和更新，不含解压和预热。

```bash
./.venv/bin/python -m tools.benchmark_v4_training il-full --batch 40 --steps 24 \
  --shard "$d/cache0/hog-shard-000004.cril.json" --checkpoint "$d/train/checkpoint-step-00002318.pt"
```

对照紧凑批次的两种时间窗时，使用以下命令。更新边界变化后，基准按完整轨迹核对
各损失项样本总数。先用小批量验证，独占显卡时再按实际训练批量测峰值和吞吐。

```bash
./.venv/bin/python -m tools.benchmark_v4_training il-full --batch 8 --steps 24 \
  --compare-steps 40 --max-time-steps 80 \
  --shard "$d/cache0/hog-shard-000000.cril.json" --checkpoint "$d/train/checkpoint-step-00002318.pt"
```

直接调用 `tools.train_hog26` 且不传 `--timing-weight` 时，仍根据验证集 `decision_nll` 最小值选择检查点，平分时优先
`act_decision_nll` 较低的轮次。选型记录见 `selection.json`，权重链接为 `best.pt`，
留出集结果见 `test/train-metrics.jsonl`。这些指标只衡量离线模仿表现，不能证明
对战胜率。
