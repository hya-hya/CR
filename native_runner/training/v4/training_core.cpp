#include <ATen/ATen.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using at::Tensor;
using std::optional;

bool is_plain_cpu(const Tensor& value) {
    return value.is_cpu() && value.layout() == at::kStrided && value.is_contiguous() &&
           !value.is_neg() && !value.is_conj() && !value.is_quantized() && !value._is_zerotensor() &&
           !at::isTensorSubclassLike(value);
}

bool detached_cpu(const Tensor& value) {
    return is_plain_cpu(value) && !value.requires_grad() && !value._fw_grad(0).defined();
}

bool scan_input(const Tensor& value) {
    return value.dim() == 2 && (value.scalar_type() == at::kFloat || value.scalar_type() == at::kDouble) &&
           detached_cpu(value);
}

bool scan_mask(const Tensor& mask, const Tensor& input) {
    return mask.sizes() == input.sizes() && mask.scalar_type() == at::kBool && detached_cpu(mask);
}

template <typename Float>
Tensor discounted_returns_cpu(const Tensor& rewards, const Tensor& terminated, const Tensor& truncated,
                              const Tensor& bootstrap, Float gamma) {
    auto result = at::empty_like(rewards);
    const auto* reward = rewards.const_data_ptr<Float>();
    const auto* terminal = terminated.const_data_ptr<bool>();
    const auto* time_limit = truncated.const_data_ptr<bool>();
    const auto* bootstrap_value = bootstrap.const_data_ptr<Float>();
    auto* output = result.mutable_data_ptr<Float>();
    const auto lanes = rewards.size(1);
    for (int64_t step = rewards.size(0); step-- > 0;) {
        for (int64_t lane = 0; lane < lanes; ++lane) {
            const auto i = step * lanes + lane;
            const auto next = step + 1 < rewards.size(0) ? output[i + lanes] : Float(0);
            const auto continuation = terminal[i] ? Float(0) : (time_limit[i] ? bootstrap_value[i] : next);
            output[i] = reward[i] + gamma * continuation;
        }
    }
    return result;
}

template <typename Float>
Tensor gae_scan_cpu(const Tensor& deltas, const Tensor& trace, Float decay) {
    auto advantage = at::empty_like(deltas);
    const auto* delta = deltas.const_data_ptr<Float>();
    const auto* continues = trace.const_data_ptr<bool>();
    auto* output = advantage.mutable_data_ptr<Float>();
    const auto lanes = deltas.size(1);
    for (int64_t step = deltas.size(0); step-- > 0;) {
        for (int64_t lane = 0; lane < lanes; ++lane) {
            const auto i = step * lanes + lane;
            const auto next = step + 1 < deltas.size(0) ? output[i + lanes] : Float(0);
            output[i] = delta[i] + (decay * Float(continues[i]) * next);
        }
    }
    return advantage;
}

Tensor discounted_returns(const Tensor& rewards, const Tensor& terminated, const Tensor& truncated,
                          const Tensor& bootstrap, double gamma) {
    if (scan_input(rewards) && scan_mask(terminated, rewards) && scan_mask(truncated, rewards) &&
        bootstrap.sizes() == rewards.sizes() && bootstrap.scalar_type() == rewards.scalar_type() &&
        detached_cpu(bootstrap)) {
        return AT_DISPATCH_FLOATING_TYPES(rewards.scalar_type(), "discounted_returns_cpu", [&] {
            return discounted_returns_cpu(rewards, terminated, truncated, bootstrap, scalar_t(gamma));
        });
    }
    auto running = at::zeros({rewards.size(1)}, rewards.options());
    auto zero = at::zeros_like(running);
    auto result = at::empty_like(rewards);
    // 时间上限可以自举，真实终局不能。两者都截断下一局的回报。
    for (int64_t step = rewards.size(0); step-- > 0;) {
        const auto continuation = at::where(terminated[step], zero,
                                            at::where(truncated[step], bootstrap[step], running));
        running = rewards[step] + gamma * continuation;
        result[step].copy_(running);
    }
    return result;
}

std::tuple<Tensor, Tensor> gae(const Tensor& rewards, const Tensor& values, const Tensor& next_values,
                               const Tensor& terminated, const Tensor& truncated, double gamma,
                               double gae_lambda) {
    const auto not_terminal = terminated.logical_not().to(rewards.scalar_type());
    const auto deltas = rewards + gamma * not_terminal * next_values - values;
    const auto trace_mask = (terminated | truncated).logical_not();
    const auto decay = gamma * gae_lambda;
    if (deltas.scalar_type() == rewards.scalar_type() && scan_input(deltas) && scan_mask(trace_mask, deltas)) {
        auto advantage = AT_DISPATCH_FLOATING_TYPES(deltas.scalar_type(), "gae_scan_cpu", [&] {
            return gae_scan_cpu(deltas, trace_mask, scalar_t(decay));
        });
        return {advantage, advantage + values};
    }
    const auto trace = trace_mask.to(rewards.scalar_type());
    auto advantage = at::empty_like(rewards);
    auto running = at::zeros({rewards.size(1)}, rewards.options());
    for (int64_t step = rewards.size(0); step-- > 0;) {
        running = deltas[step] + (decay * trace[step] * running);
        advantage[step].copy_(running);
    }
    return {advantage, advantage + values};
}

Tensor reset_mask(const Tensor& hidden, const optional<Tensor>& episode_start) {
    if (!episode_start) {
        return at::ones({hidden.size(0), 1}, hidden.options());
    }
    return episode_start->logical_not().unsqueeze(-1).to(hidden.scalar_type());
}

std::tuple<Tensor, Tensor> recurrent_cell(const Tensor& input, const Tensor& hidden, const Tensor& cell,
                                         const optional<Tensor>& episode_start, const Tensor& weight_ih,
                                         const Tensor& weight_hh, const Tensor& bias_ih, const Tensor& bias_hh) {
    const auto keep = reset_mask(hidden, episode_start);
    return at::lstm_cell(input, {hidden * keep, cell * keep}, weight_ih, weight_hh, bias_ih, bias_hh);
}

std::tuple<Tensor, Tensor, Tensor> recurrent_sequence(
    const Tensor& input, const Tensor& hidden, const Tensor& cell, const Tensor& episode_start,
    at::TensorList parameters, bool training) {
    const auto keep = reset_mask(hidden, episode_start);
    return at::lstm(input, {(hidden * keep).unsqueeze(0), (cell * keep).unsqueeze(0)}, parameters,
                    true, 1, 0.0, training, false, false);
}

std::tuple<Tensor, Tensor, Tensor> recurrent_cells(
    const Tensor& input, Tensor hidden, Tensor cell, const Tensor& episode_start,
    const Tensor& weight_ih, const Tensor& weight_hh, const Tensor& bias_ih, const Tensor& bias_hh) {
    const auto keep = episode_start.logical_not().unsqueeze(-1).to(hidden.scalar_type());
    std::vector<Tensor> states;
    states.reserve(input.size(0));
    // 模仿学习允许任意时间步只重置其中部分序列。
    for (int64_t step = 0; step < input.size(0); ++step) {
        const auto mask = keep[step];
        std::tie(hidden, cell) = at::lstm_cell(input[step], {hidden * mask, cell * mask},
                                              weight_ih, weight_hh, bias_ih, bias_hh);
        states.push_back(hidden);
    }
    return {at::stack(states), hidden, cell};
}

Tensor concatenate_padded(at::TensorList values, const optional<Tensor>& indices, int64_t padding_value) {
    TORCH_CHECK(!values.empty(), "合批至少需要一个张量");
    const auto& first = values.front();
    TORCH_CHECK(first.dim() > 0, "合批的张量需要批维度");
    if (indices && indices->dim() == 1 && indices->scalar_type() == at::kLong && is_plain_cpu(*indices) &&
        std::all_of(values.begin(), values.end(), [&](const Tensor& value) {
            return detached_cpu(value) && value.sizes() == first.sizes() && value.scalar_type() == first.scalar_type();
        })) {
        // 固定形状的 CPU 缓存直接拷入连续的时间优先缓冲区。
        const auto batch = indices->size(0);
        auto shape = first.sizes().vec();
        shape[0] = static_cast<int64_t>(values.size()) * batch;
        auto packed = at::empty(shape, first.options());
        const auto* selected = indices->const_data_ptr<int64_t>();
        for (int64_t lane = 0; lane < batch; ++lane) {
            TORCH_CHECK_INDEX(selected[lane] >= 0 && selected[lane] < first.size(0),
                              "PPO 合批序列下标越界");
        }
        if (packed.numel() > 0) {
            const auto row_bytes = (first.numel() / first.size(0)) * first.element_size();
            auto* output = static_cast<char*>(packed.mutable_data_ptr());
            for (const auto& value : values) {
                const auto* input = static_cast<const char*>(value.const_data_ptr());
                for (int64_t lane = 0; lane < batch; ++lane) {
                    std::memcpy(output, input + selected[lane] * row_bytes, row_bytes);
                    output += row_bytes;
                }
            }
        }
        return packed;
    }

    auto target = first.sizes().vec();
    for (const auto& value : values) {
        TORCH_CHECK(value.dim() == static_cast<int64_t>(target.size()), "合批的张量秩不同");
        for (int64_t dim = 1; dim < value.dim(); ++dim) {
            target[dim] = std::max(target[dim], value.size(dim));
        }
    }

    std::vector<Tensor> rows;
    rows.reserve(values.size());
    for (const auto& value : values) {
        auto row = indices ? value.index_select(0, indices->to(value.device())) : value;
        if (row.sizes().slice(1) != at::IntArrayRef(target).slice(1)) {
            std::vector<int64_t> pads;
            pads.reserve(2 * (target.size() - 1));
            for (int64_t dim = row.dim() - 1; dim > 0; --dim) {
                pads.push_back(0);
                pads.push_back(target[dim] - row.size(dim));
            }
            row = at::constant_pad_nd(row, pads, padding_value);
        }
        rows.push_back(row);
    }
    return at::cat(rows, 0);
}

std::pair<Tensor, Tensor> masked_mean(const Tensor& values, const Tensor& mask) {
    TORCH_CHECK(values.sizes() == mask.sizes(), "损失和掩码形状须一致");
    const auto weight = mask.to(values.scalar_type());
    const auto count = weight.sum();
    return {(values * weight).sum() / count.clamp_min(1.0), count};
}

double epsilon(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return std::numeric_limits<float>::epsilon();
        case at::kDouble: return std::numeric_limits<double>::epsilon();
        case at::kHalf: return static_cast<double>(std::numeric_limits<at::Half>::epsilon());
        case at::kBFloat16: return static_cast<double>(std::numeric_limits<at::BFloat16>::epsilon());
        default: TORCH_CHECK(false, "延迟对数概率须为浮点张量");
    }
}

std::vector<Tensor> imitation_objective(
    const Tensor& gate_log_prob, const Tensor& candidate_log_prob, const Tensor& target_log_prob,
    const Tensor& delay_log_probs, const Tensor& delay_legal_mask, const Tensor& continue_log_prob,
    const Tensor& predicted_value, const Tensor& returns, const Tensor& micro_counts, const Tensor& target_cells,
    const Tensor& delay_bins, const Tensor& gates, const Tensor& valid_mask, const Tensor& gate_mask,
    const Tensor& value_mask, at::ArrayRef<double> weights, int64_t max_micro_actions, int64_t gate_act, double gate_act_weight,
    double delay_neighbor_weight, bool huber) {
    const auto micro_indices = at::arange(max_micro_actions, micro_counts.options().dtype(at::kLong));
    const auto micro_mask = (micro_indices < micro_counts.unsqueeze(-1)) & valid_mask.unsqueeze(-1);
    const auto grid_mask = micro_mask & (target_cells >= 0);
    const auto act_rows = gates == gate_act;
    const auto act_mask = valid_mask & act_rows;
    TORCH_CHECK(gate_log_prob.sizes() == gate_mask.sizes() && gate_log_prob.sizes() == gates.sizes(),
                "出牌门损失、掩码和标签形状须一致");
    const auto gate_valid = gate_mask.to(gate_log_prob.scalar_type());
    const auto class_weight =
        at::where(act_rows, at::full_like(gate_log_prob, gate_act_weight), at::ones_like(gate_log_prob));
    const auto gate_count = gate_valid.sum();
    const auto gate = (-gate_log_prob * gate_valid * class_weight).sum() / gate_count.clamp_min(1.0);
    const auto [candidate, candidate_count] = masked_mean(-candidate_log_prob, micro_mask);
    const auto [target, target_count] = masked_mean(-target_log_prob, grid_mask);

    TORCH_CHECK(delay_log_probs.dim() == delay_bins.dim() + 1 &&
                    delay_log_probs.sizes().slice(0, delay_bins.dim()) == delay_bins.sizes() &&
                    delay_log_probs.sizes() == delay_legal_mask.sizes() && delay_legal_mask.scalar_type() == at::kBool,
                "延迟概率、掩码和标签形状或类型不匹配");
    const auto vocabulary = at::arange(delay_log_probs.size(-1), delay_bins.options().dtype(at::kLong));
    const auto distance = (vocabulary - delay_bins.clamp_min(0).unsqueeze(-1)).abs();
    const auto delay_dtype = delay_log_probs.scalar_type();
    auto target_weights = (distance == 0).to(delay_dtype) * (1.0 - 2.0 * delay_neighbor_weight) +
                          (distance == 1).to(delay_dtype) * delay_legal_mask.to(delay_dtype) * delay_neighbor_weight;
    target_weights = target_weights / target_weights.sum(-1, true).clamp_min(epsilon(delay_dtype));
    const auto [delay, delay_count] = masked_mean(-(target_weights * delay_log_probs).sum(-1), micro_mask);
    const auto [continuation, continue_count] = masked_mean(-continue_log_prob, act_mask);

    const auto expected_value = returns.to(predicted_value.scalar_type());
    const auto raw_value = huber ? at::smooth_l1_loss(predicted_value, expected_value, at::Reduction::None, 1.0)
                                 : (predicted_value - expected_value).square();
    const auto [value, value_count] = masked_mean(raw_value, value_mask);
    TORCH_CHECK(weights.size() == 6, "模仿学习需要六个损失权重");
    const auto total = weights[0] * gate + weights[1] * candidate + weights[2] * target +
                       weights[3] * delay + weights[4] * continuation + weights[5] * value;
    return {total, gate, candidate, target, delay, continuation, value,
            gate_count, candidate_count, target_count, delay_count, continue_count, value_count};
}

Tensor win_loss_sum(const Tensor& logits, const Tensor& targets, const Tensor& weight) {
    return (at::binary_cross_entropy_with_logits(logits, targets, {}, {}, at::Reduction::None) * weight).sum();
}

std::tuple<Tensor, Tensor, Tensor> ppo_objective(
    const Tensor& log_prob, const Tensor& entropy, const Tensor& value, const Tensor& old_log_prob,
    const Tensor& advantage, const Tensor& target_return, const Tensor& valid_mask, const optional<Tensor>& old_value,
    const optional<Tensor>& win_logits, const optional<Tensor>& episode_result, const optional<Tensor>& ref_log_prob,
    double clip_range, double value_clip_range, double value_coefficient, double entropy_coefficient,
    double win_coefficient, double kl_coefficient) {
    const auto log_ratio = log_prob - old_log_prob;
    const auto ratio = log_ratio.clamp(-20.0, 20.0).exp();
    const auto policy = -at::minimum(ratio * advantage, ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * advantage);
    auto value_error = (value - target_return).square();
    if (old_value) {
        const auto clipped_value = *old_value + (value - *old_value).clamp(-value_clip_range, value_clip_range);
        value_error = at::maximum(value_error, (clipped_value - target_return).square());
    }

    const auto weight = valid_mask.to(log_prob.scalar_type());
    const auto policy_sum = (policy * weight).sum();
    const auto value_sum = 0.5 * (value_error * weight).sum();
    const auto entropy_sum = (entropy * weight).sum();
    auto loss = policy_sum + value_coefficient * value_sum;
    auto win_sum = at::zeros({}, log_prob.options().dtype(at::kDouble));
    if (win_logits && episode_result) {
        const auto win_target = (*episode_result > 0).to(win_logits->options()).unsqueeze(0).expand_as(*win_logits);
        win_sum = win_loss_sum(*win_logits, win_target, weight).to(at::kDouble);
        loss = loss + win_coefficient * win_sum.to(loss.scalar_type());
    }
    if (entropy_coefficient != 0.0) {
        loss = loss - entropy_coefficient * entropy_sum;
    }
    auto kl_sum = at::zeros_like(win_sum);
    if (ref_log_prob) {
        kl_sum = ((log_prob - ref_log_prob->to(log_prob.scalar_type())) * weight).sum().to(at::kDouble);
        loss = loss + kl_coefficient * kl_sum.to(loss.scalar_type());
    }

    at::NoGradGuard no_grad;
    // 显式指定归约精度，沿用混合精度区域之外的原指标口径。
    const auto metrics = at::stack({
        policy_sum.detach().to(at::kDouble), value_sum.detach().to(at::kDouble), entropy_sum.detach().to(at::kDouble),
        (-log_ratio * weight).sum(log_ratio.scalar_type()).to(at::kDouble),
        (((ratio - 1.0).abs() > clip_range).to(weight.scalar_type()) * weight)
            .sum(weight.scalar_type()).to(at::kDouble),
        weight.sum(weight.scalar_type()).to(at::kDouble), win_sum.detach(), kl_sum.detach(),
    });
    return {loss, policy_sum.detach(), metrics};
}

#include "aux_training.inc"
#include "lane_training.inc"

}  // 匿名命名空间

TORCH_LIBRARY(cr_v4_training, m) {
    m.def("opponent_targets", TORCH_FN(opponent_targets));
    m.def("future_labels", TORCH_FN(future_labels));
    m.def("gate_objective", TORCH_FN(gate_objective));
    m.def("projected_update", TORCH_FN(projected_update));
    m.def("hog_nll", TORCH_FN(hog_nll));
    m.def("lane_encode", TORCH_FN(lane_encode));
    m.def("calibration_loss", TORCH_FN(calibration_loss));
    m.def("anticipation_loss", TORCH_FN(anticipation_loss));
    m.def("opponent_losses", TORCH_FN(opponent_losses));
    m.def("lane_stats", TORCH_FN(lane_stats));
    m.def("live_critic", TORCH_FN(live_critic));
    m.def("live_weights", TORCH_FN(live_weights));
    m.def("project_gate", TORCH_FN(project_gate));
    m.def("interval_nll", TORCH_FN(interval_nll));
    m.def("gate_losses", TORCH_FN(gate_losses));
    m.def("expert_objective", TORCH_FN(expert_objective));
    m.def("distributed_loss", TORCH_FN(distributed_loss));
    m.def("discounted_returns(Tensor rewards, Tensor terminated, Tensor truncated, Tensor bootstrap, float gamma) -> Tensor");
    m.def("gae(Tensor rewards, Tensor values, Tensor next_values, Tensor terminated, Tensor truncated, "
          "float gamma, float gae_lambda) -> (Tensor, Tensor)");
    m.def("recurrent_cell(Tensor input, Tensor hidden, Tensor cell, Tensor? episode_start, "
          "Tensor weight_ih, Tensor weight_hh, Tensor bias_ih, Tensor bias_hh) -> (Tensor, Tensor)");
    m.def("recurrent_sequence(Tensor input, Tensor hidden, Tensor cell, Tensor episode_start, "
          "Tensor[] parameters, bool training) -> (Tensor, Tensor, Tensor)");
    m.def("recurrent_cells(Tensor input, Tensor hidden, Tensor cell, Tensor episode_start, "
          "Tensor weight_ih, Tensor weight_hh, Tensor bias_ih, Tensor bias_hh) -> (Tensor, Tensor, Tensor)");
    m.def("concatenate_padded(Tensor[] values, Tensor? indices, int padding_value) -> Tensor");
    m.def("imitation_objective(Tensor gate_log_prob, Tensor candidate_log_prob, Tensor target_log_prob, "
          "Tensor delay_log_probs, Tensor delay_legal_mask, Tensor continue_log_prob, Tensor predicted_value, "
          "Tensor returns, Tensor micro_counts, Tensor target_cells, Tensor delay_bins, Tensor gates, Tensor valid_mask, "
          "Tensor gate_mask, Tensor value_mask, float[] weights, int max_micro_actions, int gate_act, float gate_act_weight, "
          "float delay_neighbor_weight, bool huber) -> Tensor[]");
    m.def("win_loss_sum(Tensor logits, Tensor targets, Tensor weight) -> Tensor");
    m.def("ppo_objective(Tensor log_prob, Tensor entropy, Tensor value, Tensor old_log_prob, Tensor advantage, "
          "Tensor target_return, Tensor valid_mask, Tensor? old_value, Tensor? win_logits, Tensor? episode_result, "
          "Tensor? ref_log_prob, float clip_range, float value_clip_range, float value_coefficient, "
          "float entropy_coefficient, float win_coefficient, float kl_coefficient) -> (Tensor, Tensor, Tensor)");
}

// ATen 继续负责设备分派、混合精度和反向传播。
TORCH_LIBRARY_IMPL(cr_v4_training, CompositeImplicitAutograd, m) {
    m.impl("discounted_returns", TORCH_FN(discounted_returns));
    m.impl("gae", TORCH_FN(gae));
    m.impl("recurrent_cell", TORCH_FN(recurrent_cell));
    m.impl("recurrent_sequence", TORCH_FN(recurrent_sequence));
    m.impl("recurrent_cells", TORCH_FN(recurrent_cells));
    m.impl("concatenate_padded", TORCH_FN(concatenate_padded));
    m.impl("imitation_objective", TORCH_FN(imitation_objective));
    m.impl("win_loss_sum", TORCH_FN(win_loss_sum));
    m.impl("ppo_objective", TORCH_FN(ppo_objective));
}
