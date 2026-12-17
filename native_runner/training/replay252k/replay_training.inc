// 回放策略只读取历史前缀。标签、监督任务的抽样和真实终局不进入编码器。
using Pair = std::tuple<Tensor, Tensor>;
using Triple = std::tuple<Tensor, Tensor, Tensor>;

Tensor rotate_batch(const Tensor& batch, const Tensor& swap) {
  auto out = batch.clone();
  auto owner = batch.select(-1, 1), cell = batch.select(-1, 2);
  out.select(-1, 1).copy_(at::where(swap.unsqueeze(1) & (owner > 0), 3 - owner, owner));
  out.select(-1, 2).copy_(at::where(swap.unsqueeze(1) & (cell > 0), 577 - cell, cell));
  return out;
}

Tensor history_input(const Tensor& batch, bool mobile) {
  auto x = batch.slice(1, 0, -1).slice(2, 0, 6).clone();
  if (mobile) x.select(2, 2).masked_fill_(x.select(2, 1) == 1, 0);
  return x;
}

Tensor replay_maskable(const Tensor& history, const Tensor& target) {
  auto own = (target.select(-1, 1) == 2) & (target.select(-1, 2) > 0);
  auto later = std::get<0>(own.flip({1}).to(at::kInt).cummax(1)).flip({1}).to(at::kBool);
  return later & (history.select(-1, 1) == 2) & (history.select(-1, 0) >= 2) & (history.select(-1, 2) > 0);
}

Tensor apply_mask(const Tensor& history, const Tensor& missing) {
  auto out = history.clone();
  auto own = (history.select(-1, 1) == 2) & (history.select(-1, 0) >= 2);
  out.select(-1, 2).masked_fill_(own & missing, 0);
  return out;
}

Tensor enforce_mask(const Tensor& history, const Tensor& masked, const Tensor& target, const Tensor& selected,
                    const Tensor& draws) {
  auto eligible = replay_maskable(history, target);
  auto missed = selected & ~(eligible & (masked.select(-1, 2) == 0)).any(1);
  auto pick = draws.masked_fill(~eligible, -1.).argmax(1, true);
  auto force = at::zeros_like(eligible).scatter_(1, pick, missed.unsqueeze(1));
  auto result = at::where(selected.view({-1, 1, 1}), masked, history);
  result.select(-1, 2).masked_fill_(force & eligible, 0);
  return result;
}

std::tuple<Tensor, std::vector<Tensor>, Tensor, Tensor> replay_forward(
    const Tensor& history, const Tensor& side, const Tensor& card, const Weights& w, bool bf16) {
  auto h = encode(history, w, bf16);
  auto ids = history.select(-1, 0).to(at::kLong), owner = history.select(-1, 1);
  bool memory = w.contains("placement.cell.weight");
  std::vector<Tensor> ages, cells;
  for (int player : {1, 2}) {
    auto valid = (ids >= 2) & (owner == player);
    auto count = valid.cumsum(1, at::kInt).unsqueeze(-1);
    auto stamps = at::zeros({ids.size(0), ids.size(1), 124}, count.options());
    auto stamp = memory ? count * 577 + history.slice(-1, 2, 3).to(at::kInt) : count;
    stamps.scatter_(2, ids.unsqueeze(-1), stamp * valid.unsqueeze(-1));
    auto last = std::get<0>(stamps.cummax(1));
    if (memory) {
      cells.push_back(last.remainder(577));
      last = at::floor_divide(last, 577);
    }
    ages.push_back(at::where(last > 0, (count - last + 1).clamp_max(16), 0));
  }
  auto second = (side == 2).unsqueeze(-1);
  auto age = at::where(second, ages[1], ages[0]).to(at::kLong);
  auto u = h + at::embedding(w.at("s.weight"), side);
  auto scores = card_scores(u, age, w);
  if (w.contains("confidence.0.weight")) {
    auto adj = mlp(u, w, "confidence").clamp(-.5, .25);
    scores = scores + adj * (second & (at::arange(124, age.options()) >= 2));
  }
  auto context = u + at::embedding(w.at("c.weight"), card);
  auto parts = mlp(context, w, "other").split_with_sizes({32, 576}, -1);
  auto grid = parts[1];
  if (memory) {
    auto last = at::where(second, cells[1], cells[0]).gather(-1, card.unsqueeze(-1)).squeeze(-1);
    grid = grid + placement_memory(context, last, w);
  }
  return {h, {linear(h, w, "side"), scores, parts[0], grid}, age, ages[0].to(at::kLong)};
}

Tensor ce(const Tensor& logits, const Tensor& labels, int64_t reduction, int64_t ignore = -100) {
  return at::cross_entropy_loss(logits.flatten(0, 1), labels.flatten(), std::nullopt, reduction, ignore);
}

Tensor replay_loss(const std::vector<Tensor>& pred, const Tensor& target, const OptionalTensor& game, double actor) {
  TORCH_CHECK(pred.size() == 4, "需要行动方、牌、间隔和落点四个预测头");
  auto card = target.select(-1, 0), side = target.select(-1, 1), cell = target.select(-1, 2);
  auto active = card > 0;
  auto valid = at::constant_pad_nd(active.slice(1, 0, -1), {1, 0}, 1);
  std::vector<Tensor> labels{side, card, target.select(-1, 4), cell - 1}, masks{valid, active, active, cell > 0};
  Tensor weight;
  if (game) weight = game->unsqueeze(1);
  if (actor != 1.) {
    auto adjust = at::where((side == 2) & (cell > 0), actor, 1.);
    weight = game ? weight * adjust : adjust;
  }
  std::vector<Tensor> losses;
  for (int i = 0; i < 4; ++i) {
    auto x = ce(pred[i], labels[i].masked_fill(~masks[i], -100),
                weight.defined() ? at::Reduction::None : at::Reduction::Sum);
    losses.push_back(weight.defined() ? (x.reshape_as(card) * weight).sum() : x);
  }
  auto denom = weight.defined() ? (valid * weight).sum() : valid.sum();
  return (0.5 * losses[0] + losses[1] + 0.25 * losses[2] + losses[3]) / denom;
}

Tensor spatial_loss(const Tensor& logits, const Tensor& cell) {
  auto grid = logits.to(at::kFloat).unflatten(-1, {32, 18});
  auto valid = cell > 0, index = (cell - 1).clamp_min(0);
  auto row = ce(grid.logsumexp(-1), at::floor_divide(index, 18).masked_fill(~valid, -100), at::Reduction::Sum);
  auto col = ce(grid.logsumexp(-2), index.remainder(18).masked_fill(~valid, -100), at::Reduction::Sum);
  return 0.5 * (row + col) / valid.sum().clamp_min(1);
}

Tensor discovery_loss(const Tensor& logits, const Tensor& target, const Tensor& ages, const OptionalTensor& rarity) {
  auto card = target.select(-1, 0), unseen = ages == 0;
  auto first = (card >= 2) & unseen.gather(-1, card.unsqueeze(-1)).squeeze(-1);
  auto ranking = logits.slice(-1, 2).masked_fill(~unseen.slice(-1, 2), -1e4);
  auto loss = ce(ranking, (card - 2).masked_fill(~first, -100), rarity ? at::Reduction::None : at::Reduction::Sum);
  if (rarity) loss = (loss * rarity->index({card.flatten()})).sum();
  return loss / (card > 0).sum().clamp_min(1);
}

Pair spell_loss(const Tensor& raw, const Tensor& grid, const Tensor& target, const Tensor& spells,
                const Tensor& offsets, const std::vector<double>& weights) {
  TORCH_CHECK(weights.size() == 5, "法术权重数不符");
  auto card = target.select(-1, 0), cell = target.select(-1, 2);
  auto active = (target.select(-1, 1) == 2) & (cell > 0) & (card > 1);
  auto positive = active & spells.index({card});
  auto scores = raw.to(at::kFloat);
  auto yes = scores.masked_fill(~spells, kBlocked).logsumexp(-1);
  auto no = scores.slice(-1, 2).masked_fill(spells.slice(0, 2), kBlocked).logsumexp(-1);
  auto binary = at::binary_cross_entropy_with_logits(yes - no, positive.to(at::kFloat), std::nullopt,
                                                     std::nullopt, at::Reduction::None);
  binary = binary * at::where(positive, 1., weights[0]);
  auto kind = yes - scores.gather(-1, card.unsqueeze(-1)).squeeze(-1);
  auto index = (cell - 1).clamp_min(0).unsqueeze(-1);
  auto nbr = index + offsets;
  auto valid = (nbr >= 0) & (nbr < 576) & ((nbr.remainder(18) - index.remainder(18)).abs() <= 1);
  auto local = grid.gather(-1, nbr.clamp(0, 575)).to(at::kFloat).masked_fill(~valid, kBlocked);
  auto total = grid.to(at::kFloat).logsumexp(-1);
  auto exact = total - local.select(-1, 0), near = total - local.logsumexp(-1);
  auto counts = at::stack({active.sum(), positive.sum()});
  auto sums = at::stack({(binary * active).sum(), (kind * positive).sum(), (exact * positive).sum(),
                         (near * positive).sum()});
  auto loss = weights[1] * sums[0] / counts[0].clamp_min(1);
  for (int i = 1; i < 4; ++i) loss = loss + weights[i + 1] * sums[i] / counts[1].clamp_min(1);
  return {loss, at::cat({counts.to(at::kDouble), sums.detach().to(at::kDouble)})};
}

Pair offline_loss(const Weights& heads, const Tensor& hidden, const Tensor& scores, const Tensor& grid,
                  const Tensor& target, const Tensor& result, const OptionalTensor& selected, double awr, double critic) {
  auto card = target.select(-1, 0), side = target.select(-1, 1), cell = target.select(-1, 2);
  auto valid = (card >= 2) & (cell > 0);
  if (selected) valid = valid & selected->unsqueeze(1);
  auto raw_value = linear(hidden, heads, "value");
  // 旧算子的单线性头仍用于历史数值复核。新回放价值期望有界，不覆盖 PPO 价值头。
  auto value = heads.contains("residual.0.weight")
      ? (raw_value + mlp(hidden, heads, "residual")).to(at::kFloat).tanh()
      : raw_value.to(at::kFloat);
  value = value.squeeze(-1);
  auto error = -result.unsqueeze(1) - value;
  auto advantage = at::where(side == 2, error, -error).detach();
  auto weights = advantage.clamp(-2, 2).exp() * valid;
  auto nll = at::cross_entropy_loss(scores.transpose(1, 2), card.masked_fill(~valid, -100), std::nullopt, at::Reduction::None);
  nll = nll + at::cross_entropy_loss(grid.transpose(1, 2), (cell - 1).masked_fill(~valid, -100), std::nullopt, at::Reduction::None);
  auto count = valid.sum();
  auto actor = (weights * nll).sum() / weights.sum().clamp_min(1e-6);
  auto mse = (error.square() * valid).sum() / count.clamp_min(1);
  return {awr * actor + critic * mse, at::stack({count, actor.detach() * count, mse.detach() * count})};
}

// 只用公开支出和回水推算上界。费用不确定、同拍歧义或观察窗不足的标签保留为未知。
Triple opponent_targets(const Tensor& batch, const Tensor& costs, const Tensor& windows,
                        const std::vector<int64_t>& special, const std::vector<int64_t>& intervals,
                        const std::vector<double>& rates) {
  TORCH_CHECK(special.size() == 4 && intervals.size() == 2 * rates.size(), "对手监督配方错误");
  auto card = batch.select(-1, 0).to(at::kLong), owner = batch.select(-1, 1).to(at::kLong);
  auto tick = batch.select(-1, 6).to(at::kLong);
  auto enemy = (owner == 1) & (card >= 2), valid = card > 0;
  auto generated = at::zeros_like(tick, at::kFloat);
  for (size_t i = 0; i < rates.size(); ++i) {
    auto start = intervals[2 * i], end = intervals[2 * i + 1];
    auto span = (tick - start).clamp_min(0);
    if (end >= 0) span = span.clamp_max(end - start);
    generated += span * rates[i];
  }
  auto paid = costs.index({card}) * enemy;
  auto net = generated - paid.cumsum(1);
  auto upper = 10 + net - std::get<0>((net + paid).cummax(1));
  auto uncertain = (enemy & ((card == special[0]) | (card == special[2]) | (card == special[3]))) |
                   ((owner == 2) & (card == special[1]));
  auto broken = std::get<0>((uncertain | (upper < -1e-4)).to(at::kInt).cummax(1)).to(at::kBool);
  auto count = enemy.to(at::kLong).cumsum(1);
  auto mana = upper.clamp(0, 10).masked_fill(~valid | broken | (count == 0), -1);
  auto pos = at::arange(card.size(1), card.options()).expand_as(card);
  auto order = at::zeros_like(card).scatter_reduce_(1, count * enemy, pos * enemy, "amax");
  std::vector<Tensor> recent;
  for (int offset = 0; offset < 4; ++offset) {
    auto idx = order.gather(1, (count - offset).clamp_min(0));
    recent.push_back(card.gather(1, idx).masked_fill(~valid | (idx == 0), -1));
  }
  auto next = order.gather(1, (count + 1).clamp_max(card.size(1) - 1));
  auto delay = tick.gather(1, next) - tick;
  auto remaining = (tick.amax(1, true) - tick).unsqueeze(-1);
  auto future = at::where((next > 0).unsqueeze(-1) & (delay.unsqueeze(-1) <= windows),
                          card.gather(1, next).unsqueeze(-1), at::where(remaining >= windows, 0, -1));
  future.masked_fill_((~valid | ((next > 0) & (delay <= 0))).unsqueeze(-1), -1);
  return {mana.slice(1, 0, -1), at::stack(recent, -1).slice(1, 0, -1), future.slice(1, 0, -1)};
}

Pair opponent_loss(const Tensor& h, const Tensor& side, const Tensor& ages, const Tensor& mana, const Tensor& recent,
                   const Tensor& future, const Weights& w, const Weights& aux, const std::vector<double>& weights,
                   double scale) {
  TORCH_CHECK(weights.size() == 3, "对手损失权重数不符");
  auto out = linear(h, aux, "readout").split_with_sizes({497, 372}, -1);
  auto residual = mlp(h, aux, "refinement");
  if (aux.contains("temporal.input.weight")) {
    auto x = at::silu(linear(h, aux, "temporal.input")).transpose(1, 2);
    auto weight = aux.at("temporal.history.weight");
    // 只向过去补零，位置 i 的损失不得借用 i+1 之后的编码。
    auto window = at::constant_pad_nd(x, {weight.size(2) - 1, 0});
    auto features = at::conv1d(window, weight, aux.at("temporal.history.bias"));
    residual = residual + linear(at::silu(features.transpose(1, 2)), aux, "temporal.output");
  }
  auto delta = residual.split_with_sizes({497, 4}, -1);
  auto state = out[0] + delta[0];
  auto estimate = 10 * state.select(-1, 0).to(at::kFloat).sigmoid();
  auto memory = state.slice(-1, 1).reshape({-1, 124});
  auto corrections = out[1].reshape({h.size(0), h.size(1), 3, 124}).slice(-1, 2);
  // 固定查询第一方，下一次事件的阵营和牌种不作为策略输入。
  auto u = h + at::embedding(w.at("s.weight"), at::ones_like(side));
  auto prior = card_scores(u, ages, w).slice(-1, 2).unsqueeze(-2);
  auto mass = delta[1].to(at::kFloat).softmax(-1);
  auto by_card = (prior + scale * corrections).to(at::kFloat).softmax(-1) * mass.slice(-1, 0, 3).unsqueeze(-1);
  auto play = by_card.cumsum(-2);
  auto wait = mass.slice(-1, 1).flip({-1}).cumsum(-1).flip({-1}).unsqueeze(-1);
  auto joint = at::cat({wait, at::zeros_like(wait), play}, -1).clamp_min(1e-30).log();
  auto recall = at::cross_entropy_loss(memory, recent.flatten(), std::nullopt, at::Reduction::None, -1);
  auto nll = at::nll_loss(joint.reshape({-1, 124}), future.flatten(), std::nullopt, at::Reduction::None, -1);
  auto terms = at::cat({recall.view_as(recent), nll.view_as(future)}, -1);
  auto valid = mana >= 0;
  auto errors = at::smooth_l1_loss(estimate, mana, at::Reduction::None) * valid;
  auto sums = at::stack({errors.sum(), terms.slice(-1, 0, 4).sum(), terms.slice(-1, 4).sum()});
  auto counts = at::stack({valid.sum(), (recent >= 0).sum(), (future >= 0).sum()});
  auto losses = (sums / counts.clamp_min(1)).unbind(0);
  auto loss = weights[0] * losses[0] + weights[1] * losses[1] + weights[2] * losses[2];
  return {loss, at::stack({sums.detach(), counts})};
}

// 主视角在前，额外的移动端视角在后。两者共用一次前向和各任务的有效标签分母。
std::vector<Tensor> replay_objective(
    const Tensor& history, const Tensor& target, const Tensor& selected, const Tensor& result,
    const OptionalTensor& game, const OptionalTensor& rarity, const std::vector<Tensor>& labels,
    const Weights& policy, const Weights& aux, const Weights& heads, const Tensor& spells, const Tensor& offsets,
    const std::vector<double>& spell_weights, const std::vector<double>& opponent_weights,
    double scale, double awr, double critic, double actor, double spatial, double discovery, bool bf16,
    bool auxiliary, int64_t primary_rows, double confidence_scale,
    const std::optional<Weights>& parent, double anchor_weight) {
  TORCH_CHECK(selected.dim() == 2 && selected.size(1) == 9 && labels.size() == 3, "多任务选择或对手标签不完整");
  const auto size = history.size(0);
  const auto main = primary_rows == -1 ? (auxiliary ? 0 : size) : primary_rows;
  TORCH_CHECK(main >= 0 && main <= size && auxiliary == (main == 0) && size == selected.size(0) &&
              size == target.size(0), "主批次与补充视角的边界错误");
  auto [hidden, pred, ages, enemy] = replay_forward(history, target.select(-1, 1), target.select(-1, 0), policy, bf16);
  auto mana = labels[0].masked_fill(~selected.slice(1, 0, 1), -1);
  auto recent = labels[1].masked_fill(~selected.slice(1, 1, 2).unsqueeze(1), -1);
  auto future = labels[2].masked_fill(~selected.slice(1, 2, 5).unsqueeze(1), -1);
  auto [opponent, stats] = opponent_loss(hidden, history.select(-1, 0), enemy, mana, recent, future,
                                         policy, aux, opponent_weights, scale);
  auto [offline, rl_stats] = offline_loss(heads, hidden, pred[1], pred[3], target, result,
                                         selected.select(1, 7), awr, critic);
  Tensor loss;
  if (main) {
    std::vector<Tensor> primary;
    for (auto& scores : pred) primary.push_back(scores.slice(0, 0, main));
    OptionalTensor weight = game ? OptionalTensor{game->slice(0, 0, main)} : std::nullopt;
    loss = replay_loss(primary, target.slice(0, 0, main), weight, actor) + opponent + offline;
  } else {
    loss = opponent + offline;
  }
  if (confidence_scale > 0.) {
    // 用真实出牌的条件落点分布作教师，预测头仅凭历史为所有候选牌同时打分。
    // 教师和共享编码器在此项损失中停止梯度，选牌损失仍训练整个策略。
    const auto rows = main ? main : size;
    auto side = target.slice(0, 0, rows).select(-1, 1);
    auto card = target.slice(0, 0, rows).select(-1, 0);
    auto own = (side == 2) & (card >= 2) & (target.slice(0, 0, rows).select(-1, 2) > 0);
    auto grid = pred[3].slice(0, 0, rows).detach().to(at::kFloat);
    auto teacher = grid.amax(-1) - grid.logsumexp(-1) + 2.;
    auto u = hidden.slice(0, 0, rows).detach() + at::embedding(policy.at("s.weight").detach(), side);
    auto score = mlp(u, policy, "confidence").gather(-1, card.unsqueeze(-1)).squeeze(-1);
    auto err = score.to(at::kFloat) / confidence_scale - teacher;
    loss = loss + .1 * (err.square() * own).sum() / own.sum().clamp_min(1);
  }
  if (main < size) {
    // 补充遮蔽只监督历史坐标缺失后的己方落点，不重复整局模仿损失。
    auto view = history.slice(0, main), extra = target.slice(0, main);
    auto missing = (view.select(-1, 1) == 2) & (view.select(-1, 0) >= 2) & (view.select(-1, 2) == 0);
    auto cell = extra.select(-1, 2);
    auto affected = selected.slice(0, main).slice(1, 8, 9) & (missing.to(at::kInt).cumsum(1) > 0)
                    & (extra.select(-1, 1) == 2) & (cell > 0);
    auto own = (target.slice(0, 0, main).select(-1, 1) == 2) & (target.slice(0, 0, main).select(-1, 2) > 0);
    // 极少量补充标签不能独占一次落点更新。按主批己方出牌数设分母下限。
    auto denom = at::maximum(own.sum(), affected.sum()).clamp_min(1);
    loss = loss + ce(pred[3].slice(0, main), (cell - 1).masked_fill(~affected, -100), at::Reduction::Sum) / denom;
  }
  auto filtered = [&](int column) {
    return target.masked_fill(~selected.select(1, column).view({-1, 1, 1}), 0);
  };
  auto [spell, spell_stats] = spell_loss(pred[1], pred[3], filtered(5), spells, offsets, spell_weights);
  loss = loss + spell;
  if (main && spatial != 0) {
    loss = loss + spatial * spatial_loss(pred[3].slice(0, 0, main), target.slice(0, 0, main).select(-1, 2));
  }
  loss = loss + discovery * discovery_loss(pred[1], filtered(6), ages, rarity);
  TORCH_CHECK(parent.has_value() == (anchor_weight > 0.) && std::isfinite(anchor_weight) && anchor_weight >= 0.,
              "后训练父策略与约束权重不匹配");
  if (!parent) return {loss, stats, rl_stats, spell_stats};
  TORCH_CHECK(main > 0, "后训练需要主批次");
  // 父策略与学生使用相同可见前缀。只约束主批己方普通出牌，补充视角不重复计数。
  auto labels_main = target.slice(0, 0, main);
  auto side = labels_main.select(-1, 1), card = labels_main.select(-1, 0);
  auto own = (side == 2) & (card >= 2) & (labels_main.select(-1, 2) > 0);
  std::vector<Tensor> teacher;
  {
    at::NoGradGuard guard;
    teacher = std::get<1>(replay_forward(history.slice(0, 0, main), side, card, *parent, bf16));
  }
  auto divergence = [&](int i) {
    auto ref = teacher[i].to(at::kFloat).log_softmax(-1);
    auto student = pred[i].slice(0, 0, main).to(at::kFloat).log_softmax(-1);
    return ((ref.exp() * (ref - student)).sum(-1) * own).sum();
  };
  auto cards = divergence(1), cells = divergence(3), count = own.sum();
  auto penalty = (cards + cells) / count.clamp_min(1);
  return {loss + anchor_weight * penalty, stats, rl_stats, spell_stats,
          at::stack({count.to(at::kDouble), cards.detach(), cells.detach()})};
}
