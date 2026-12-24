"""从已提交的阶段记录生成本地技能训练进度表。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


NAMES = {
    26000000: "骑士", 26000001: "弓箭手", 26000004: "皮卡超人", 26000007: "女巫",
    26000008: "野蛮人", 26000010: "骷髅兵", 26000011: "女武神", 26000012: "骷髅军团",
    26000013: "炸弹兵", 26000014: "火枪手", 26000015: "飞龙宝宝", 26000017: "法师",
    26000022: "亡灵大军", 26000024: "皇家巨人", 26000026: "公主", 26000030: "冰雪精灵",
    26000035: "狂暴樵夫", 26000036: "野蛮人攻城槌", 26000037: "地狱飞龙", 26000040: "吹箭哥布林",
    26000043: "野蛮人精锐", 26000044: "猎人", 26000045: "飞斧屠夫", 26000047: "皇家卫队",
    26000049: "蝙蝠", 26000050: "皇家幽灵", 26000055: "超级骑士", 26000056: "骷髅气球",
    26000058: "攻城炸弹人", 26000059: "皇家野猪", 26000060: "哥布林巨人", 26000063: "雷电飞龙",
    26000064: "烟花炮手", 26000085: "雷电巨人", 27000000: "加农炮", 27000002: "迫击炮",
    27000006: "特斯拉电磁塔", 27000010: "烈焰熔炉", 27000012: "哥布林牢笼", 27000013: "哥布林钻机",
    28000004: "哥布林飞桶", 28000008: "电击法术", 28000017: "巨大雪球",
}


def report(root):
    progress = root/"progress.json"
    r = json.loads(progress.read_bytes())
    t = datetime.fromtimestamp(progress.stat().st_mtime, ZoneInfo("Asia/Shanghai"))
    counts = {int(k): v for k, v in r["evolved"].items()}
    if not counts.keys() <= NAMES.keys() or len(counts) != r["coverage"]:
        raise ValueError("进度和卡表不一致")
    lines = [
        "# FL Royale 技能训练", "",
        f'最近一次保存于 {t:%Y-%m-%d %H:%M:%S}（北京时间）。仅统计已完成更新的对局。', "",
        f'**{r["completed"]:,} / {r["target"]:,} 场**（{r["completed"]/r["target"]:.1%}）'
        f'，已完成 {r["stages"]//2} / {r["rounds"]} 轮，累计 {r["stages"]} 次参数更新。', "",
        f'英雄火枪手已确认施法 **{r["casts"]:,} 次**。学习方实际打出过 **{len(counts)} / {len(NAMES)}** 种觉醒牌。', "",
        "自博弈计入双方，换边对局只计学习方。施法需同一英雄的次数耗尽和圣水扣减两项证据。"
        "觉醒按形态和手牌轮转计数。出牌次数反映训练经历，不能证明模型已掌握战术。", "",
    ]
    evaluation = root/"evaluation.json"
    if evaluation.exists():
        results = json.loads(evaluation.read_bytes())
        if results["sha256"] != r["sha256"]:
            raise ValueError("评估与断点不匹配")
        lines += ["## 独立换边评估", "", "对手为" + results["baseline"] + "。两组各 512 对同种子镜像。", "",
                  "| 对局 | 胜 | 平 | 负 | 胜率 |", "| --- | ---: | ---: | ---: | ---: |"]
        for key, label in (("hog", "速猪"), ("evolution", "多卡组")):
            row = results["results"][key]
            lines.append(f'| {label} | {row["wins"]} | {row["draws"]} | {row["losses"]} | {row["win_rate"]:.2%} |')
        lines += ["", "评估只适用于本地 FL16 离线引擎。", "", "### 速猪镜像中的选择", "",
                  "| 模型 | 有效施法 | 施法等待中位数 | 施法者所在格数 | 觉醒加农炮落点格数 | 觉醒骷髅兵落点格数 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for key, label in (("trained", "训练后"), ("baseline", "起点")):
            group = results["results"]["hog"]["actions"][key]
            skill = group.get("skill", {})
            wait = f'{skill["after_first_seen_seconds"][1]:.2f} 秒' if skill else "无记录"
            cells = [group.get(i, {}).get("cells", 0) for i in ("skill", "27000000", "26000010")]
            lines.append(f'| {label} | {skill.get("count", 0):,} | {wait} | {cells[0]} | {cells[1]} | {cells[2]} |')
        lines += ["", "等待从首次观测到技能控制器绑定该英雄开始计算，格数为归一化后的不同格子数。"
                  "这些统计用于比较行为，不表示施法越快或分布越广越好。", ""]
    lines += ["## 觉醒出牌次数", "", "| 卡牌 | 累计次数 |", "| --- | ---: |"]
    for key in sorted(NAMES, key=lambda k: (counts.get(k, 0), k)):
        lines.append(f"| {NAMES[key]} | {counts.get(key, 0):,} |")
    lines += ["", "## 最近一次断点", "", f'文件为 `{r["checkpoint"]}`，SHA-256 为 `{r["sha256"]}`。', ""]
    tmp = root/"进度.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(root/"进度.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
