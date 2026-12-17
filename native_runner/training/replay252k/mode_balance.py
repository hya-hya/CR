"""Offline replay metadata alignment and paired mode-level metrics."""

import numpy as np


def load_modes(path, tags):
    import pyarrow.dataset as ds
    meta = ds.dataset(path, format="parquet").to_table(columns=["replay_tag", "game_mode"])
    raw_tags = meta["replay_tag"].to_pylist()
    values = meta["game_mode"].to_pylist()
    if len(set(raw_tags)) != len(raw_tags) or len(raw_tags) != len(tags) or set(raw_tags) != set(tags):
        raise ValueError("玩法元数据与回放缓存编号不一致")
    if not all(values):
        raise ValueError("玩法元数据缺失")
    mapping = dict(zip(raw_tags, values, strict=True))
    return np.asarray([mapping[tag] for tag in tags])


def summarize_modes(modes, reference, candidate, interval):
    if len(modes) != len(reference) or reference.shape != candidate.shape:
        raise ValueError("逐局统计与玩法不对齐")
    if not np.array_equal(reference[:, 0], candidate[:, 0]):
        raise ValueError("逐局计分动作不一致")
    out = {}
    for name, mask in [("non_ranked_combined", modes != "Ranked"),
                       *((name, modes == name) for name in np.unique(modes))]:
        a, b = reference[mask], candidate[mask]
        plays = a[:, 0].sum()
        if not plays:
            continue
        # Zero-target games add no information and can create zero bootstrap denominators.
        has_plays = a[:, 0] > 0
        def rates(rows):
            return dict(zip(("card", "cell", "joint"), (rows[:, 1:].sum(0) / plays).tolist()))
        out[name] = dict(games=len(a), plays=int(plays), reference=rates(a), candidate=rates(b),
                         delta_ci95=interval(b[has_plays], a[has_plays]) if has_plays.sum() >= 30 else None)
    return out
