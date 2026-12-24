// 学习端按整条因果链编码，等待行只保存当时的前缀下标。轮转和落点记忆由设备端逐前缀重建。
py::tuple Batch::rows(Rows mode) const {
  require(complete_ && !expect_reply_, "尚未完成全部原生对局");
  const bool paired = mode == Rows::Learner;
  require(!paired || paired_, "单侧学习需要换边对战");
  // 只在双模型 PPO 排除冻结方。独立评估记录双方。
  int width = 1, count = 0, lanes = 0, placements = 0;
  for (const auto &g : games_) {
    for (const auto &side : g.sides) {
      if (paired && side.lane < width_) continue;
      ++lanes;
      for (const auto &row : side.rows) placements += row.card >= 2;
      width = std::max(width, int(side.history.size()));
      count += int(side.rows.size());
    }
  }
  if (paired) {
    require(lanes == width_, "交叉学习方数量错误");
    for (int i = 0; i < width_; ++i)
      require(games_[i].sides[i % 2].lane == width_ + i, "交叉学习方未按换边顺序排列");
  }
  Array<int> histories({lanes, width, 6}), info({count, 9 + 82 + (skills_ ? 112 : 0)});
  Array<int> offsets({lanes + 1});
  Array<double> stats({count, 5});
  Array<std::uint8_t> legal({placements, kCells});
  std::memset(histories.mutable_data(), 0, histories.nbytes());
  int lane = 0, index = 0, placement = 0;
  for (const auto &g : games_) {
    for (const auto &side : g.sides) {
      if (paired && side.lane < width_) continue;
      std::memcpy(histories.mutable_data(lane), side.history.data(), side.history.size() * sizeof(Token));
      *offsets.mutable_data(lane) = index;
      int length = 1;
      for (const auto &row : side.rows) {
        require(index < count && row.duration > 0 && row.length >= length &&
                row.length <= int(side.history.size()), "决策行数、前缀长度或持续拍数无效");
        length = row.length;
        auto *item = info.mutable_data(index);
        item[0] = lane;
        item[1] = row.length - 1;
        item[2] = row.elixir;
        std::copy_n(row.slots, 4, item + 3);
        item[7] = row.card;
        item[8] = row.cell;
        std::memcpy(item + 9, &row.board, sizeof(Board));
        if (skills_) std::memcpy(item + 91, row.extra.data(), sizeof(Special));
        auto *values = stats.mutable_data(index);
        values[0] = row.value;
        values[1] = row.logp;
        values[2] = row.terminal_delay;
        values[3] = row.duration;
        values[4] = (&side == &g.sides[1] ? -1 : 1) * g.outcome();
        if (row.card >= 2) std::memcpy(legal.mutable_data(placement++), row.legal.data(), kCells);
        ++index;
      }
      ++lane;
    }
  }
  require(index == count, "实际出牌与监督行数不一致");
  require(placement == placements && lane == lanes, "学习表数量错误");
  *offsets.mutable_data(lane) = index;
  return py::make_tuple(histories, info, offsets, stats, legal);
}
