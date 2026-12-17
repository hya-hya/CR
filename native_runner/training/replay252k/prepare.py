"""从本地 IL_Replay 两张表重建固定的 25 万场缓存。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from .train import DATA_SHA, digest


def prepare(root, output):
    def read(name, columns):
        return ds.dataset(root / name, format="parquet").to_table(columns=columns.split())

    games = read("replays", "replay_tag event_count")
    events = read("actions", "replay_tag event_index kind side card_key grid_x grid_y replay_tick_20hz")
    n = games["event_count"].to_numpy().astype(int)
    if len(n) != 252238 or len(games["replay_tag"].unique()) != len(n) or n.sum() != len(events):
        raise ValueError("对局编号或事件数不完整")
    match = pc.index_in(events["replay_tag"], value_set=games["replay_tag"]).to_numpy()
    index = events["event_index"].to_numpy()
    if not np.isfinite(match).all() or not ((index >= 0) & (index < n[match])).all():
        raise ValueError("存在未知对局或越界事件")
    start = n.cumsum() - n
    pos = start[match] + index
    if not np.all(np.bincount(pos) == 1):
        raise ValueError("对局内事件编号重复")
    cards = ["<技能>"] + sorted(events["card_key"].drop_null().unique().to_pylist())
    z = np.empty((len(events), 4), dtype=np.int16)
    z[pos, 0] = pc.index_in(pc.fill_null(events["card_key"], "<技能>"), value_set=pa.array(cards)).to_numpy() + 1
    z[pos, 1] = pc.equal(events["side"], "opponent").to_numpy() + 1
    x = pc.fill_null(events["grid_x"], -1).to_numpy()
    y = pc.fill_null(events["grid_y"], -1).to_numpy()
    play = pc.equal(events["kind"], "play_card").to_numpy()
    if not ((x[play] >= 0) & (x[play] < 18) & (y[play] >= 0) & (y[play] < 32)).all():
        raise ValueError("出牌落点越界")
    z[pos, 2] = np.where(play, y * 18 + x + 1, 0)
    z[pos, 3] = events["replay_tick_20hz"].to_numpy()
    # 同拍按原事件顺序处理，禁止跨局重排。
    bad = np.setdiff1d(np.flatnonzero(np.diff(z[:, 3]) < 0) + 1, start)
    for i in np.unique(np.searchsorted(start, bad, side="right") - 1):
        rows = z[start[i] : start[i] + n[i]]
        rows[:] = rows[rows[:, 3].argsort(kind="stable")]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "data.npz"
        np.savez(path, z=z, n=n, cards=cards, tags=games["replay_tag"].to_numpy().astype("U32"))
        if digest(path) != DATA_SHA:
            raise ValueError("缓存与原始训练集摘要不匹配")
        output.hardlink_to(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.output)
