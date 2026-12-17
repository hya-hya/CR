// 辅助监督、校准和实战离线学习。所有统计保留在输入设备上，便于 CUDA 图捕获。
Tensor calibration_loss(Tensor x, Tensor label, Tensor params, bool affine) {
    auto logits = affine ? x * params[1].exp() + params[0] : x + params[0];
    return at::binary_cross_entropy_with_logits(logits, label);
}

Tensor anticipation_loss(Tensor logits, Tensor labels) {
    auto y = labels.flatten();
    auto loss = at::cross_entropy_loss(logits.reshape({y.numel(), -1}).to(at::kFloat), y,
                                       std::nullopt, at::Reduction::None, -1);
    auto weight = at::where(y == 0, 0.25, 1.) * (y != -1);
    return (weight * loss).sum() / weight.sum().clamp_min(1.);
}

Tensor opponent_losses(Tensor mana, Tensor cycle, Tensor timing, Tensor play,
                       Tensor elixir, Tensor distance, Tensor future, int64_t first) {
    auto valid = elixir >= 0;
    auto error = at::smooth_l1_loss(mana, elixir, at::Reduction::None);
    auto ce_mean = [](Tensor x, Tensor y) {
        auto sum = at::cross_entropy_loss(x.flatten(0, 1), y, std::nullopt, at::Reduction::Sum, -1);
        return sum / (y >= 0).sum().clamp_min(1);
    };
    auto y = future.flatten();
    return at::stack({error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1),
                      ce_mean(cycle, distance.flatten()), ce_mean(timing, y.clamp_max(1)),
                      ce_mean(play, (y - first).clamp_min(-1))});
}

Tensor lane_stats(Tensor lp, Tensor candidate, Tensor location, Tensor delay_lp, Tensor stop,
                  Tensor value, Tensor returns, Tensor value_mask, Tensor valid, Tensor act,
                  Tensor act_mask, Tensor cell, Tensor delay, Tensor gate, double w, double act_weight) {
    auto plays = valid.index_select(0, act) & act_mask;
    auto delta = (at::arange(delay_lp.size(1), delay.options().dtype(at::kLong)) - delay.unsqueeze(1)).abs();
    auto coeff = (delta == 0) * (1 - 2 * w) + (delta == 1) * w;
    coeff = coeff / coeff.sum(1, true);
    std::vector<Tensor> means, counts;
    auto add = [&](Tensor x, Tensor mask) {
        auto count = mask.to(at::kFloat).sum();
        means.push_back(x.to(at::kFloat).masked_fill(~mask, 0).sum() / count.clamp_min(1));
        counts.push_back(count);
    };
    add(-lp * at::where(gate.to(at::kBool), act_weight, 1.), valid);
    add(-candidate, plays);
    add(-location, plays & (cell >= 0));
    add(-(coeff * delay_lp).sum(1), plays);
    add(-stop, plays);
    add(at::smooth_l1_loss(value.to(at::kFloat), returns.to(at::kFloat), at::Reduction::None), value_mask);
    return at::stack({at::stack(means), at::stack(counts)});
}

Tensor weighted_mean(Tensor x, Tensor weights) {
    return (x * weights).sum() / weights.sum().clamp_min(1e-9);
}

Tensor live_critic(Tensor estimate, Tensor returns, Tensor weights, optional<Tensor> expert,
                   optional<Tensor> labels) {
    auto loss = weighted_mean(at::smooth_l1_loss(estimate, returns, at::Reduction::None), weights);
    TORCH_CHECK(expert.has_value() == labels.has_value(), "复习预测和标签必须配对");
    return expert ? loss + at::smooth_l1_loss(*expert, *labels) : loss;
}

Tensor live_weights(Tensor returns, Tensor estimates, double temperature, optional<double> penalty) {
    Tensor residual;
    if (penalty) {
        residual = returns - estimates.mean(0);
        auto uncertainty = estimates.std(at::IntArrayRef{0}, false);
        residual = residual.sign() * (residual.abs() - *penalty * uncertainty).clamp_min(0);
    } else {
        residual = returns - estimates;
    }
    return (residual.detach() / temperature).clamp(-1.386294361, 1.098612289).exp();
}

std::tuple<Tensor, Tensor> project_gate(Tensor act, Tensor wait) {
    auto conflict = act.matmul(wait).clamp_max(0.);
    return {act - conflict / wait.square().sum().clamp_min(1e-12) * wait,
            wait - conflict / act.square().sum().clamp_min(1e-12) * act};
}

Tensor interval_nll(Tensor logp, Tensor ids, Tensor steps, int64_t count) {
    auto sum = logp.new_zeros({count}).scatter_add(0, ids, logp * steps);
    return -(-sum.expm1()).clamp_min(1e-12).log();
}

std::vector<Tensor> gate_losses(Tensor logp, const c10::Dict<std::string, Tensor>& data,
                                Tensor anchor, Tensor advantage, double interval_weight) {
    auto truth = data.at("gates").clamp_min(0);
    auto weights = data.at("gate_weight"), act = data.at("act_weight"), wait = data.at("wait_weight");
    auto nll = -logp.gather(1, truth.unsqueeze(1)).squeeze(1);
    auto kl = (anchor.exp() * (anchor - logp)).sum(-1);
    auto a = weighted_mean(nll, act * advantage), b = weighted_mean(nll, wait * advantage);
    auto iw = data.at("interval_weight");
    auto count = iw.numel();
    auto interval = iw;
    if (count) {
        auto ids = data.at("interval_ids"), steps = data.at("interval_steps"), rows = data.at("interval_rows");
        auto total = steps.new_zeros({count}).scatter_add(0, ids, steps);
        auto adv = steps.new_zeros({count}).scatter_add(0, ids, advantage.index_select(0, rows) * steps)
                   / total.clamp_min(1e-9);
        auto loss = interval_nll(logp.select(1, 0).index_select(0, rows), ids, steps, count);
        interval = weighted_mean(loss, iw);
        a = (a + interval_weight * weighted_mean(loss, iw * adv)) / (1 + interval_weight);
    }
    return {weighted_mean(nll, weights), weighted_mean(nll, weights * advantage),
            weighted_mean(kl, data.at("kl_weight")), weighted_mean(logp.select(1, 1).exp(), weights),
            weighted_mean(truth.to(at::kFloat), weights), weighted_mean(nll, act), weighted_mean(nll, wait),
            interval, a, b, (a + b) / 2};
}

Tensor expert_objective(Tensor means, Tensor counts, Tensor totals, double scale) {
    return (means * counts / totals.clamp_min(1).to(at::kFloat)).sum() * scale;
}

std::tuple<Tensor, Tensor> distributed_loss(Tensor total, std::vector<Tensor> losses,
        std::vector<double> weights, Tensor local, Tensor global, int64_t world) {
    auto counts = global.chunk(2);
    auto denom = counts[0].clamp_min(1.);
    auto scales = local * static_cast<double>(world) / denom;
    TORCH_CHECK(losses.size() == weights.size(), "损失和权重数量不符");
    for (size_t i = 0; i < losses.size(); ++i)
        total = total + weights[i] * losses[i] * scales[i];
    return {total, at::stack({counts[1] / denom, counts[0]})};
}

// 未来只作监督。断档、局界和不唯一的候选不能被当成等待或真实牌。
Tensor future_labels(Tensor trusted, Tensor start, Tensor gate, Tensor selected, Tensor uid,
                     Tensor mask, Tensor vocab, Tensor horizons, int64_t act) {
    auto t = trusted.size(0), n = trusted.size(1);
    auto played = (gate == act).view({t, n});
    auto matches = (uid == selected.slice(1, 0, 1)) & mask;
    auto chosen = (vocab * matches).sum(1).view({t, n});
    chosen = chosen.masked_fill(matches.sum(1).view({t, n}) != 1, -1);
    auto now = at::arange(t, trusted.options().dtype(at::kLong)).unsqueeze(1);
    auto stop = at::where(played | ~trusted | start, now, t);
    auto nearest = std::get<0>(stop.flip({0}).cummin(0)).flip({0});
    auto after = at::cat({nearest.slice(0, 1), nearest.new_full({1, n}, t)});
    auto card = at::where(played & trusted & ~start & (chosen > 0), chosen, -1);
    auto following = at::cat({card, card.new_full({1, n}, -1)}).gather(0, after);
    auto labels = at::where((after - now).unsqueeze(-1) > horizons, 0, following.unsqueeze(-1));
    return labels.masked_fill(~trusted.unsqueeze(-1), -1);
}

Tensor gate_objective(Tensor act, Tensor wait, Tensor penalty, double share, double kl) {
    return share * act + (1 - share) * wait + kl * penalty;
}

Tensor projected_update(Tensor act, Tensor wait, Tensor penalty, double share, double kl, double lr) {
    auto [a, b] = project_gate(act, wait);
    auto direction = gate_objective(a, b, penalty, share, kl);
    return direction * (lr / direction.norm().clamp_min(1.));
}

std::tuple<Tensor, Tensor> hog_nll(Tensor nll, Tensor mask) {
    return {at::where(mask, nll, at::zeros_like(nll)).sum(), mask.sum()};
}

// 按牌的词表身份核验轮转和圣水变化，原有牌重排时仍能逐张对齐。
Tensor opponent_events(Tensor mana, Tensor ids, Tensor distance, Tensor costs, int64_t first) {
    auto prev = ids.slice(0, 0, -1), curr = ids.slice(0, 1);
    auto before = distance.slice(0, 0, -1), after = distance.slice(0, 1);
    auto match = (prev.unsqueeze(-1) == curr.unsqueeze(-2)) & (prev.unsqueeze(-1) >= first);
    auto kept = (match.sum(-1) == (prev >= 0).to(at::kLong)).all(-1);
    auto old = ((before + 1).unsqueeze(-1) * match).sum(-2) - 1;
    auto active = curr >= 0;
    auto moved = active & (after == 4) & (old <= 0);
    auto expected = at::where(moved, 4, (old - 1).clamp_min(0));
    auto rotation = (~active | (((old >= 0) | moved) & (after == expected))).all(-1);
    auto played = (curr * moved).sum(-1);
    auto price = costs.index({played.clamp(0, costs.size(0) - 1)});
    auto left = mana.slice(0, 0, -1), right = mana.slice(0, 1);
    auto drop = left - right;
    auto paid = (price > 0) & (drop >= price - 0.40) & (drop <= price + 0.06);
    auto play = (moved.sum(-1) == 1) & rotation & paid;
    auto same = (~active | ((old >= 0) & (after == old))).all(-1);
    auto wait = same & (drop <= 0) & (drop >= -0.30);
    auto valid = kept & (left >= 0) & (right >= 0);
    return at::where(valid & play, played, at::where(valid & wait, 0, -1));
}

std::vector<Tensor> opponent_targets(Tensor mana, Tensor ids, Tensor distance, Tensor valid, Tensor start,
                                     Tensor costs, Tensor horizons, int64_t first, bool memory) {
    auto t = valid.size(0), n = valid.size(1);
    auto real = (ids >= first) & (ids < costs.size(0));
    auto same = ids.unsqueeze(-1) == ids.unsqueeze(-2);
    auto unique = ((same.sum(-1) == 1) | ~real).all(-1);
    auto sound = unique & ((ids == -1) | (real & (distance >= 0))).all(-1);
    if (memory) {
        sound = sound & real.all(-1);
    } else {
        // 公开跟踪中同一位置不能出现两张牌，手牌不能超过四张。
        auto slots = at::arange(1, 5, ids.options().dtype(at::kLong));
        sound = sound & ((distance == 0).sum(-1) <= 4) & ((distance.unsqueeze(-1) == slots).sum(1) <= 1).all(-1);
        mana = mana.masked_fill(~sound, -1);
    }
    auto trusted = valid & sound.view({t, n});
    distance = distance.masked_fill(~(trusted.reshape({-1, 1}) & real), -1);
    mana = mana.masked_fill(~valid.flatten(), -1);
    auto events = opponent_events(mana.view({t, n}), ids.view({t, n, 8}), distance.view({t, n, 8}), costs, first);
    auto edges = trusted.slice(0, 1) & trusted.slice(0, 0, -1) & ~start.slice(0, 1);
    events = at::cat({events.masked_fill(~edges, -1), ids.new_full({1, n}, -1)});
    auto now = at::arange(t, ids.options().dtype(at::kLong)).unsqueeze(1);
    auto stop = at::where(events != 0, now, t);
    auto next = std::get<0>(stop.flip({0}).cummin(0)).flip({0});
    auto future = at::where((next - now).unsqueeze(-1) >= horizons, 0, events.gather(0, next).unsqueeze(-1));
    return {mana, ids.clamp(0, costs.size(0) - 1), distance, future.flatten(0, 1)};
}
