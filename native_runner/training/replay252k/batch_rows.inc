// 学习端按整条因果链编码，等待行只保存当时的前缀下标。轮转和落点记忆逐前缀重建。
py::tuple Batch::arrays(bool plays_only) const {
  require(complete_ && !expect_reply_, "尚未完成全部原生对局");
  int width = 1, count = 0, lanes = int(games_.size()) * 2;
  for (const auto &g : games_) {
    for (const auto &side : g.sides) {
      width = std::max(width, int(side.history.size()));
      count += plays_only ? side.plays : int(side.rows.size());
    }
  }
  Array<int> histories({lanes, width, 6}), info({count, 9 + 82}), memory({count, 2 * kCards});
  Array<double> stats({count, 5});
  Array<std::uint8_t> legal({count, kCells});
  std::memset(histories.mutable_data(), 0, histories.nbytes());
  int lane = 0, index = 0;
  for (const auto &g : games_) {
    for (const auto &side : g.sides) {
      std::memcpy(histories.mutable_data(lane), side.history.data(), side.history.size() * sizeof(Token));
      Memory prior;
      int length = 1;
      for (const auto &row : side.rows) {
        if (plays_only && !row.card) continue;
        require(index < count && row.duration > 0 && row.length >= length &&
                row.length <= int(side.history.size()), "决策行数、前缀长度或持续拍数无效");
        while (length < row.length) {
          const auto &event = side.history[length++];
          if (event[1] == 2) prior.play(event[0], event[2] - 1);
        }
        auto *item = info.mutable_data(index);
        item[0] = lane;
        item[1] = row.length - 1;
        item[2] = row.elixir;
        std::copy_n(row.slots, 4, item + 3);
        item[7] = row.card;
        item[8] = row.cell;
        std::memcpy(item + 9, &row.board, sizeof(Board));
        auto *values = stats.mutable_data(index);
        values[0] = row.value;
        values[1] = row.logp;
        values[2] = row.reward;
        values[3] = row.duration;
        values[4] = (lane % 2 ? -1 : 1) * g.outcome();
        std::memcpy(memory.mutable_data(index), &prior, sizeof(prior));
        std::memcpy(legal.mutable_data(index), row.legal.data(), kCells);
        ++index;
      }
      ++lane;
    }
  }
  require(index == count, "实际出牌与监督行数不一致");
  return py::make_tuple(histories, info, memory, stats, legal);
}
