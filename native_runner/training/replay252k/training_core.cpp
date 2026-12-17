#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <torch/library.h>

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

using at::Tensor;
using Weights = c10::Dict<std::string, Tensor>;
using OptionalTensor = std::optional<Tensor>;
constexpr double kBlocked = -std::numeric_limits<double>::infinity();

Tensor linear(const Tensor& x, const Weights& w, const std::string& prefix) {
  return at::linear(x, w.at(prefix + ".weight"), w.at(prefix + ".bias"));
}

Tensor norm(const Tensor& x, const Weights& w, const std::string& prefix) {
  return at::layer_norm(x, {192}, w.at(prefix + ".weight"), w.at(prefix + ".bias"), 1e-5);
}

Tensor mlp(const Tensor& x, const Weights& w, const std::string& prefix) {
  return linear(at::silu(linear(x, w, prefix + ".0")), w, prefix + ".2");
}

// 与回放训练共用同一组参数，保持每层的归一化、残差和因果注意力顺序。
Tensor encode(const Tensor& history, const Weights& w, bool bf16 = false) {
  const auto batch = history.size(0), length = history.size(1);
  auto x = at::embedding(w.at("emb.0.weight"), history.select(2, 0));
  for (int i = 1; i < 6; ++i) {
    x = x + at::embedding(w.at("emb." + std::to_string(i) + ".weight"), history.select(2, i));
  }
  if (bf16) x = x.to(at::kBFloat16);
  for (int i = 0; i < 5; ++i) {
    const auto p = "net." + std::to_string(i);
    auto qkv = linear(norm(x, w, p + ".q.0"), w, p + ".q.1")
                   .view({batch, length, 3, 3, 64}).permute({2, 0, 3, 1, 4}).unbind(0);
    auto attention = at::scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], std::nullopt, 0., true);
    x = x + linear(attention.transpose(1, 2).reshape({batch, length, 192}), w, p + ".o");
    auto hidden = linear(norm(x, w, p + ".ff.0"), w, p + ".ff.1");
    x = x + linear(at::gelu(hidden, "tanh"), w, p + ".ff.3");
  }
  return norm(x, w, "net.5");
}

std::tuple<Tensor, OptionalTensor> last_rotation(const Tensor& history, bool with_cells) {
  TORCH_CHECK(history.dim() == 3 && history.size(1) > 0 && history.size(2) >= 3, "历史维度错误");
  auto cards = history.select(2, 0);
  auto own = (cards >= 2) & (history.select(2, 1) == 2);
  auto count = own.cumsum(1, at::kInt);
  // 高位为己方出牌序号，低位保留最近一次落点（含缺失值零）。
  auto stamps = with_cells ? count * 577 + history.select(2, 2).to(at::kInt) : count;
  auto last = at::zeros({history.size(0), 124}, count.options());
  last.scatter_reduce_(1, cards, stamps * own, "amax");
  OptionalTensor cells;
  if (with_cells) {
    cells = last.remainder(577);
    last = at::floor_divide(last, 577);
  }
  auto ages = at::where(last > 0, (count.slice(1, -1) - last + 1).clamp_max(16), 0);
  return {ages.to(at::kLong), cells};
}

Tensor card_scores(const Tensor& u, const Tensor& ages, const Weights& w) {
  auto seen = ages > 0;
  // 独立语句固定各分支建图顺序，避免编译器交换求值顺序后改变共享梯度的累加顺序。
  auto logits = mlp(u, w, "card");
  logits = logits + linear(u, w, "cycle").gather(-1, ages);
  logits = logits + mlp(seen.to(u.scalar_type()), w, "deck");
  if (w.contains("rotation.count.weight")) {
    auto flags = at::cat({seen, seen & (ages <= 4)}, -1).to(u.scalar_type());
    auto x = at::embedding(w.at("rotation.count.weight"), seen.sum(-1).clamp_max(8));
    x = x + linear(flags, w, "rotation.state");
    x = x + linear(u, w, "rotation.context");
    auto parts = linear(at::silu(x), w, "rotation.output").split_with_sizes({124, 17}, -1);
    auto correction = parts[0] + parts[1].gather(-1, ages);
    logits = logits + correction.masked_fill(at::arange(124, ages.options()) < 2, 0);
  }
  return logits;
}

using PolicyResult = std::tuple<Tensor, Tensor, Tensor, OptionalTensor>;

PolicyResult memory_policy(const Tensor& h, const Tensor& ages, const OptionalTensor& cells, const Weights& w) {
  auto u = h + at::embedding(w.at("s.weight"), at::full({h.size(0)}, 2, ages.options()));
  auto logits = card_scores(u, ages, w);
  if (w.contains("confidence.0.weight")) {
    auto adj = mlp(u, w, "confidence").clamp(-.5, .25);
    logits = logits + adj * (at::arange(124, ages.options()) >= 2);
  }
  return {logits, h, u, cells};
}

// 每局每侧保存一条完整因果链。按决策位置取隐层，轮转与己方上次落点只来自当时的前缀。
PolicyResult trajectory_policy(const Tensor& history, const Tensor& lanes, const Tensor& positions,
                               const Tensor& ages, const OptionalTensor& cells, const Weights& w) {
  return memory_policy(encode(history, w).index({lanes, positions}), ages, cells, w);
}

PolicyResult policy_heads(const Tensor& history, const Tensor& lengths, const Tensor& h, const Weights& w) {
  auto [ages, cells] = last_rotation(history, w.contains("placement.cell.weight"));
  return memory_policy(h, ages, cells, w);
}

std::tuple<Tensor, Tensor, Tensor, OptionalTensor> policy(const Tensor& history, const Tensor& lengths,
                                                        const Weights& w) {
  TORCH_CHECK(history.dim() == 3 && history.size(2) == 6 && lengths.dim() == 1 &&
              lengths.size(0) == history.size(0), "策略输入与长度不符");
  auto h = encode(history, w).index({at::arange(history.size(0), lengths.options()), lengths - 1});
  return policy_heads(history, lengths, h, w);
}

// 因果注意力只读当前位置及之前的事件。轮转、落点记忆仍使用每行独立的原始前缀。
PolicyResult prefix_policy(const Tensor& history, const Tensor& lengths, const Tensor& representatives,
                           const Tensor& inverse, const Weights& w) {
  TORCH_CHECK(history.dim() == 3 && history.size(2) == 6 && lengths.dim() == 1 &&
              history.size(0) == lengths.size(0) && inverse.sizes() == lengths.sizes() &&
              representatives.dim() == 1 && representatives.numel() > 0, "共享历史维度不符");
  auto encoded = encode(history.index_select(0, representatives), w);
  auto h = encoded.index({inverse, lengths - 1});
  return policy_heads(history, lengths, h, w);
}

std::tuple<Tensor, Tensor> gate_value(const Tensor& card, const Tensor& h, const Tensor& elixir, const Weights& w) {
  auto gate = linear(at::cat({h, elixir}, -1), w, "gate");
  auto scores = at::log_softmax(card, -1) + at::log_sigmoid(gate);
  return {at::cat({at::log_sigmoid(-gate), scores.slice(1, 1)}, -1), linear(h, w, "value").squeeze(-1)};
}

Tensor placement_memory(const Tensor& context, const Tensor& cells, const Weights& w) {
  auto memory = at::embedding(w.at("placement.cell.weight"), cells, 0);
  memory = memory * at::sigmoid(linear(context, w, "placement.context"));
  auto scores = at::linear(memory, w.at("placement.grid.weight"));
  auto bonus = linear(context, w, "placement.repeat") * (cells > 0).unsqueeze(-1);
  auto index = (cells - 1).clamp_min(0).to(at::kLong).unsqueeze(-1);
  // 每行只有一个重复落点。在确定性 CUDA 图中用逐格比较，避免 scatter_add 的排序同步。
  auto same = at::arange(scores.size(-1), index.options()) == index;
  return scores + same * bonus.to(scores.scalar_type());
}

Tensor placement(const Tensor& u, const OptionalTensor& previous, const Tensor& cards, const Tensor& allowed,
                 const Weights& w) {
  auto context = u + at::embedding(w.at("c.weight"), cards);
  auto logits = mlp(context, w, "other").slice(1, 32);
  TORCH_CHECK(allowed.sizes() == logits.sizes() && allowed.scalar_type() == at::kBool, "落点掩码不符");
  TORCH_CHECK(previous.has_value() == w.contains("placement.cell.weight"), "落点记忆与权重不符");
  if (previous) {
    auto cells = previous->gather(1, cards.unsqueeze(1)).squeeze(1);
    logits = logits + placement_memory(context, cells, w);
  }
  return logits.masked_fill(allowed.logical_not(), kBlocked);
}

// 与采样使用的 Categorical 相同，先减 logsumexp 再按动作取值。
Tensor selected_logp(const Tensor& logits, const Tensor& actions) {
  auto normalized = logits - logits.logsumexp(-1, true);
  return normalized.gather(-1, actions.unsqueeze(-1)).squeeze(-1);
}

std::tuple<Tensor, Tensor> action_score(const Tensor& logits, const Tensor& h, const Tensor& u,
                                       const OptionalTensor& previous, const Tensor& elixir, const Tensor& cards,
                                       const Tensor& played, const Tensor& cells, const Tensor& allowed,
                                       const Weights& heads, const Weights& w) {
  auto [scores, value] = gate_value(logits, h, elixir, heads);
  auto logp = selected_logp(scores, cards);
  // 等待行没有落点。索引来自同一批实际出牌，在设备上沿用原来的顺序。
  TORCH_CHECK(played.dim() == 1 && played.sizes() == cells.sizes() && played.size(0) == allowed.size(0),
              "实际出牌和落点数量不符");
  if (played.numel()) {
    OptionalTensor prior;
    if (previous) {
      prior = previous->index({played});
    }
    auto grid = placement(u.index({played}), prior, cards.index({played}), allowed, w);
    logp = logp.index_add(0, played, selected_logp(grid, cells));
  }
  return {logp, value};
}

// 双精度逐项递推，决策持续时间含终局前不足五拍的尾段。
std::vector<double> advantages(const std::vector<double>& rewards, const std::vector<double>& values,
                               const std::vector<double>& durations, double gamma, double lambda, double mc_mix) {
  TORCH_CHECK(!rewards.empty() && rewards.size() == values.size() && rewards.size() == durations.size(),
              "优势计算长度不符");
  TORCH_CHECK(gamma > 0 && gamma <= 1 && lambda >= 0 && lambda <= 1 && mc_mix >= 0 && mc_mix <= 1,
              "折扣或回报混合比例无效");
  std::vector<double> result(rewards.size());
  double next = 0., advantage = 0., full_return = 0.;
  for (size_t i = rewards.size(); i-- > 0;) {
    TORCH_CHECK(std::isfinite(durations[i]) && durations[i] > 0, "决策持续时间无效");
    double discount = std::pow(gamma, durations[i]);
    double delta = rewards[i] + discount * next - values[i];
    advantage = delta + discount * std::pow(lambda, durations[i]) * advantage;
    // 同一条完整轨迹的两种估计。混合只作用于输出，不能让混合结果进入上一拍的 GAE。
    full_return = rewards[i] + discount * full_return;
    result[i] = (1. - mc_mix) * advantage + mc_mix * (full_return - values[i]);
    TORCH_CHECK(std::isfinite(result[i]), "优势出现非有限值");
    next = values[i];
  }
  return result;
}

std::tuple<Tensor, Tensor> ppo_loss(const Tensor& logp, const Tensor& value, const Tensor& old,
                                    const Tensor& advantage, const Tensor& returns, double clip) {
  TORCH_CHECK(logp.dim() == 1 && logp.sizes() == value.sizes() && logp.sizes() == old.sizes() &&
              logp.sizes() == advantage.sizes() && logp.sizes() == returns.sizes(), "PPO 批次维度不符");
  auto diff = logp - old;
  auto ratio = diff.exp();
  auto kl = (ratio - 1 - diff).mean().detach();
  auto clipped = ratio.clamp(1 - clip, 1 + clip);
  auto actor = -at::minimum(ratio * advantage, clipped * advantage).mean();
  return {actor + 0.5 * at::mse_loss(value, returns), kl};
}

Tensor transfer_loss(const Tensor& logits, const Tensor& u, const OptionalTensor& previous, const Tensor& cards,
                     const Tensor& cells, const Tensor& allowed, const Tensor& rewards, const Weights& w) {
  TORCH_CHECK(logits.dim() == 2 && cards.dim() == 1 && cards.size(0) == logits.size(0) &&
              cards.sizes() == rewards.sizes() && cards.sizes() == cells.sizes(), "交叉博弈批次维度不符");
  auto grid = placement(u, previous, cards, allowed, w);
  auto grid_logp = selected_logp(grid, cells);
  auto logp = at::log_softmax(logits, -1).gather(1, cards.unsqueeze(1)).squeeze(1);
  auto weights = rewards.exp();
  return -(weights * (logp + grid_logp)).sum() / weights.sum();
}

#include "replay_training.inc"

}  // 匿名命名空间

// 由组合算子保留 ATen 的设备分派和反向传播，不复制或分离策略参数。
TORCH_LIBRARY(cr_replay252k, m) {
  m.def("last_rotation", TORCH_FN(last_rotation));
  m.def("policy", TORCH_FN(policy));
  m.def("memory_policy", TORCH_FN(memory_policy));
  m.def("trajectory_policy", TORCH_FN(trajectory_policy));
  m.def("prefix_policy", TORCH_FN(prefix_policy));
  m.def("gate_value", TORCH_FN(gate_value));
  m.def("placement", TORCH_FN(placement));
  m.def("action_score", TORCH_FN(action_score));
  m.def("advantages(float[] rewards, float[] values, float[] durations, float gamma, float gae_lambda, "
        "float mc_mix=0.) -> float[]", TORCH_FN(advantages));
  m.def("ppo_loss", TORCH_FN(ppo_loss));
  m.def("transfer_loss", TORCH_FN(transfer_loss));
  m.def("replay_forward", TORCH_FN(replay_forward));
  m.def("replay_objective(Tensor history, Tensor target, Tensor selected, Tensor result, Tensor? game, Tensor? rarity, "
        "Tensor[] labels, Dict(str, Tensor) policy, Dict(str, Tensor) aux, Dict(str, Tensor) heads, "
        "Tensor spells, Tensor offsets, float[] spell_weights, float[] opponent_weights, float scale, "
        "float awr, float critic, float actor, float spatial, float discovery, bool bf16, bool auxiliary, "
        "int primary_rows=-1, float confidence_scale=0., Dict(str, Tensor)? parent=None, float anchor_weight=0.) -> Tensor[]", TORCH_FN(replay_objective));
  m.def("replay_loss", TORCH_FN(replay_loss));
  m.def("spatial_loss", TORCH_FN(spatial_loss));
  m.def("discovery_loss", TORCH_FN(discovery_loss));
  m.def("spell_loss", TORCH_FN(spell_loss));
  m.def("offline_loss", TORCH_FN(offline_loss));
  m.def("opponent_targets", TORCH_FN(opponent_targets));
  m.def("opponent_loss", TORCH_FN(opponent_loss));
  m.def("replay_maskable", TORCH_FN(replay_maskable));
  m.def("apply_mask", TORCH_FN(apply_mask));
  m.def("enforce_mask", TORCH_FN(enforce_mask));
  m.def("rotate_batch", TORCH_FN(rotate_batch));
  m.def("history_input", TORCH_FN(history_input));
}
