# 国际服卡表

本目录只提交两张标识对照表，其余卡表由你用自备的 16.635 安装包在本地生成，不提交到仓库。

| 文件 | 内容 | 来源 |
| --- | --- | --- |
| `char_table_live.json` | 单位名称与全局标识 | 随库提供 |
| `proj_table_live.json` | 弹道名称与全局标识 | 随库提供 |
| `card_costs.json` | 卡牌编号与圣水费用 | 本地生成 |
| `cards_global_intl.json` | 卡牌编号、名称、费用和类型 | 本地生成 |
| `card_specs.json`、`card_logic.json`、`effects.json`、`projectiles.json` 等 | 完整规格与机制 | 本地生成 |

## 生成

在仓库根目录执行，二选一提供输入：

```bash
.venv/bin/python native_runner/crx_engine/build_intl_cards.py --asset-pack /path/to/asset_pack.apk
.venv/bin/python native_runner/crx_engine/build_intl_cards.py --csv-logic /path/to/csv_logic
```
