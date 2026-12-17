# 国际服 16.x 顶尖天梯数据核查

在仓库根目录运行，依赖 Python 3.11 以上、requests 和 pyarrow。安装 orjson 可加速读取。输出默认保存在 artifacts/ladder16，可用 --out 改目录。

```bash
.venv/bin/python tools/kaggle_ladder.py kaggle
.venv/bin/python tools/kaggle_ladder.py november
.venv/bin/python tools/kaggle_ladder.py analyze --minimum 500
```

- `kaggle` 通过公开 API 分页读取 [Kaggle 对局集](https://www.kaggle.com/datasets/jackmangione/clash-royale-matchups-june2026) 第 6 版清单，下载卡牌映射和 6 月 23 日分片，记录时间、字段、行数和本地摘要。该集没有排名和客户端版本，专用卡号与官方编号不同，禁止商业化。若另需全部 6 月分片，可使用 `kaggle-full --out 目录`，约需 6.4 GB。此数据不参与 11 月统计。
- `november` 下载独立的 [IL_Replay_1115](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115) 全部 32 个对局分片，按固定提交的 LFS SHA-256 核验，再生成候选榜。事件已包含在回放中。发布者说明采集期为 2026 年 11 月 4 日至 15 日，抽样检查过 16.635.7 兼容性。没有逐局客户端版本，也没有全球排名，不能认定为已验证的 16.x 全球前 N 名样本。
- `analyze` 使用本地分片重算。只统计 Ranked、pathOfLegend、Ultimate Champion 的交集。按八张牌的形态和塔兵种分组，忽略顺序和等级。每局双方各计一次，胜率为胜场除以全部出场，含平局。默认最低 100 次出场，按未舍入的胜率保留所有并列第一。匿名数据无法消除同一玩家反复出场造成的偏差。

结果在 il1115/candidate-100 下。decks.csv 包含全部卡组，eligible 表示达到阈值。summary.json 列出并列第一的卡组及统计。matches.jsonl 每局一行，保留原始双方、胜负、回放标识和事件，按 replay_tag 去重，胜负以 team 为视角。仅用于离线统计，未纳入训练，也没有经过逐拍实战验收。
