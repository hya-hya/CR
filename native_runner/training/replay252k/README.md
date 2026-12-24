# 25 万场回放预训练

全卡组事件模型使用本地 `IL_Replay` 的对局和动作表学习出牌。首轮可从随机权重开始，续训从已测试的本仓父模型开始，速猪 2.6 可单独复用其已核验的胜局。每次执行一个回放轮次，使用新输出目录。

本页流程、回放断点和验证指标均按预训练记录。正规训练轮次由 [FL Royale 的 1,024 场师生奖励训练](../../../fl_royale/README.zh-CN.md#正规训练)独立登记。

## 数据准备

`prepare` 按对局编号拼接事件，保留阵营、牌种、落点和原生拍号，校验对局编号、事件数、落点范围与缓存摘要。固定的 252,238 局分为 242,197 局训练、5,000 局验证、5,000 局测试，排除 41 局空记录。训练器按整局划分，并检查跨分区的重复可见历史。

在仓库根目录运行以下命令。已有同一份 `data.npz` 时可直接复用。训练使用支持 BF16 的 CUDA 环境，首次运行需要 C++17 编译器。

原始回放的胜负表默认位于 `/data/IL_Replay/replays`，可用 `--rl-replays` 指定。全卡组预训练包含训练分区内的速猪胜局专精。缺少 `artifacts/K/scan/part-*.jsonl` 时先执行扫描命令，目录已齐备时直接从缓存准备开始。

```bash
python=.venv/bin/python
data=artifacts/replay252k/data.npz
run=artifacts/replay252k/pretrain-new

"$python" tools/scan_hog_sides.py --root /data/IL_Replay --out artifacts/K/scan
"$python" -m native_runner.training.replay252k.prepare /data/IL_Replay "$data"
"$python" -m native_runner.training.replay252k.train \
  --data "$data" --out "$run" --pause-before-arena
```

## 训练内容

- **出牌模仿**学习行动方、卡牌、出牌间隔和条件落点，权重分别为 0.5、1、0.25、1。首次打出一张普通牌时，另在未亮牌中监督选牌。己方法术还监督是否使用法术、同类选牌、精确格和相邻格。
- **对手圣水、记牌、预判**一同更新共享因果编码器。圣水标签是根据公开事件、费用和回水规则估计的上界，记牌标签是最近四次对手普通出牌，预判标签是未来 1、3、6 秒内对手首次普通出牌或等待。权重依次为 0.04、0.04、0.08。有效监督按任务单独计数，缺少证据的标签跳过。未来事件仅用于计算损失。
- **移动端历史遮蔽**沿用默认 60% 的移动端批次比例。该批次隐藏对手坐标，随机遮蔽部分己方历史坐标。原始标签、轮转及计时照常参与训练。只统计会影响后续己方普通出牌的遮蔽。
- **价值与优势加权**按回放编号校验终局，胜、平、负分别为 1、0、−1。价值损失和优势加权回归参与训练，终局仅作训练目标。

程序核对全卡组、速猪专精及各辅助任务的实际参与局次。有缺口时补入具备对应标签的移动端样本，补充局次单独统计。

## 从已有权重继续

在同一份缓存和划分上使用 `--refine-from <已测试的自训目录>`，并指定新输出目录。训练器核验权重和数据摘要、词表以及各分区清单。

速猪 2.6 单独预训练同时指定 `--hog26-only` 和 `--frozen-hog <已核验的冻结对照目录>`。只从训练分区的精确速猪胜局采样，验证使用原版精确卡组。可用 `--hog26-variants <清单>` 扩充训练分区中使用相同八张基础牌的胜局。

```bash
parent=artifacts/replay252k/validated-parent
frozen=artifacts/replay252k/validated-opponent
.venv/bin/python -m native_runner.training.replay252k.train \
  --data artifacts/replay252k/data.npz --out artifacts/replay252k/hog26-pretrain-new \
  --refine-from "$parent" --hog26-only --frozen-hog "$frozen" --pause-before-arena
```

## 验证与产物

验证集覆盖己方历史坐标缺失 **0%、25%、50%、100%** 四种移动端场景。每种场景分别统计选牌、给定真实牌时的精确落点、牌与格联合命中，并记录对手任务与法术指标。回放指标衡量单步模仿质量。

`pending-dev.json` 保存四种验证场景、分任务有效训练局数与遮蔽统计。`pending-arena.pt` 保存回放权重及训练状态，`pending-arena.json` 绑定配方、分区和权重摘要。回放断点标记为 `complete=false`。
