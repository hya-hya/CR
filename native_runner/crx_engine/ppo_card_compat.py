"""独立核对国际服资源与速猪 PPO 断点。模型检查不向训练写入对局。"""
from itertools import combinations
import json
from pathlib import Path

import torch

from native_runner.royaleapi_replay import resolve_native_card
from native_runner.training.replay252k import boundary, hog26, reinforcement as rl


def card_mapping(cards, catalog: Path, reference: Path):
    """按断点顺序保留词表编号，禁止用资源文件行号或新增牌替代。"""
    def read(root, name):
        return json.loads((root / name).read_bytes())

    manifest = read(catalog, "manifest.json")
    for name in ("intl_cards", "model_catalogs", "card_costs"):
        if boundary.fingerprint(catalog / f"{name}.json") != manifest["files"][name]["sha256"]:
            raise ValueError(f"编译产物摘要异常：{name}")
    scope = set(read(catalog, "model_catalogs.json")["card_spec_hashes"])
    current = read(catalog, "intl_cards.json")
    costs = read(catalog, "card_costs.json")
    original = read(reference, "intl_cards.json")
    if len(cards) != 123 or cards[0] != "<技能>" or not set(hog26.DECK).issubset(cards):
        raise ValueError("速猪断点词表异常")
    vocab = {}
    for index, name in enumerate(cards[1:], 2):
        cid = resolve_native_card(name).card_id
        key = str(cid)
        if cid in vocab or key not in scope or key not in current or key not in original:
            raise ValueError(f"卡牌缺失或编号重复：{name}")
        for field in ("name", "kind", "cost"):
            if current[key][field] != original[key][field]:
                raise ValueError(f"卡牌语义变更：{name} {field}")
        if costs.get(key) != current[key]["cost"]:
            raise ValueError(f"卡牌费用与编译产物不一致：{name}")
        vocab[cid] = index
    return vocab


@torch.no_grad()
def check_policy(policy, heads, vocab):
    """遍历八选四的策略输入，核对等待、出牌及条件落点的概率。仅做张量单测。"""
    device = next(policy.parameters()).device
    deck = [vocab[resolve_native_card(key).card_id] for key in hog26.DECK]
    hands = list(combinations(deck, 4))
    rows = [rl.Decision(((0,) * 7,), hand, 10.) for hand in hands]
    dist, value, context, previous = rl.features(policy, heads, rows)
    probs = dist.probs
    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask[:, 0] = True
    hand_ids = torch.tensor(hands, device=device)
    mask.scatter_(1, hand_ids, True)
    if not torch.isfinite(value).all() or not torch.equal(probs > 0, mask):
        raise ValueError("等待、可选牌或价值输出无效")
    # 全格掩码只检查输出维度和条件概率，不代表引擎给出的合法位置。
    allow = torch.ones((len(rows), 576), dtype=torch.bool, device=device)
    total = probs[:, 0].clone()
    for ids in hand_ids.T:
        grid = rl.placement(policy, context, previous, ids, allow)
        total += probs.gather(1, ids[:, None]).flatten() * grid.probs.sum(-1)
    torch.testing.assert_close(total, torch.ones_like(total), atol=1e-6, rtol=0)
    return dict(hands=len(hands), conditional_grids=hand_ids.numel(),
                max_probability_error=(total - 1).abs().max().item())
