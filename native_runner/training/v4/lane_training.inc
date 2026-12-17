// 速猪稀疏批次。所有索引均为批内地址，补齐行不参与消息传递和池化。
using TensorMap = c10::Dict<std::string, Tensor>;

Tensor lane_embed(Tensor ids, Tensor weight) {
    auto shape = ids.sizes().vec();
    shape.push_back(weight.size(1));
    return weight.index_select(0, ids.flatten()).view(shape);
}

Tensor lane_sum(Tensor values, Tensor rows, int64_t n) {
    return values.new_zeros({n, values.size(-1)}).index_add_(0, rows, values);
}

struct LaneLayers {
    const TensorMap& weights;

    Tensor linear(Tensor x, const std::string& key) const {
        return at::linear(x, weights.at(key + ".weight"), weights.at(key + ".bias"));
    }

    Tensor mlp(Tensor x, const std::string& key) const {
        return linear(at::silu(linear(x, key + ".0")), key + ".2");
    }

    Tensor norm(Tensor x, const std::string& key) const {
        return at::layer_norm(x, {x.size(-1)}, weights.at(key + ".weight"), weights.at(key + ".bias"), 1e-5);
    }

    Tensor normalized(Tensor x, const std::string& key) const {
        return norm(mlp(x, key + ".0"), key + ".1");
    }

    Tensor embed(Tensor ids, const std::string& key) const {
        auto w = weights.at(key + ".weight");
        if (key == "ability") {
            // 技能编号零是填充，反向传播时冻结对应行。
            auto mask = at::arange(w.size(0), ids.options().dtype(at::kLong)).unsqueeze(1) != 0;
            w = at::where(mask, w, w.detach());
        }
        return lane_embed(ids, w);
    }

    Tensor pool(Tensor memory, Tensor mask, const std::string& key) const {
        auto scores = at::einsum("bnd,qd->bqn", {memory, weights.at(key + ".queries")})
                      / std::sqrt(static_cast<double>(memory.size(-1)));
        mask = mask.unsqueeze(1).expand_as(scores);
        auto valid = mask.any(-1, true);
        auto minimum = [](at::ScalarType dtype, bool tiny) -> double {
            switch (dtype) {
                case at::kHalf: return tiny ? 0x1p-14 : -65504.;
                case at::kBFloat16: return tiny ? 0x1p-126 : -0x1.fep127;
                case at::kFloat: return tiny ? std::numeric_limits<float>::min() : std::numeric_limits<float>::lowest();
                case at::kDouble: return tiny ? std::numeric_limits<double>::min() : std::numeric_limits<double>::lowest();
                default: TORCH_CHECK(false, "池化输入应为浮点数");
            }
        };
        auto prob = scores.masked_fill(~mask, minimum(scores.scalar_type(), false)).softmax(-1);
        prob = prob * mask.to(prob.scalar_type());
        auto denom = prob.sum(-1, true).clamp_min(minimum(prob.scalar_type(), true));
        prob = (prob / denom) * valid.to(prob.scalar_type());
        auto pooled = at::einsum("bqn,bnd->bqd", {prob, memory});
        return norm(linear(pooled.flatten(1), key + ".output"), key + ".norm");
    }
};

std::vector<Tensor> lane_encode(const TensorMap& x, const TensorMap& w, Tensor catalog,
                                std::vector<int64_t> widths, int64_t effect, int64_t child) {
    TORCH_CHECK(widths.size() == 3, "塔、己方牌、敌方牌的槽位宽度不完整");
    LaneLayers layer{w};
    auto n = x.at("group_mask").size(0), width = x.at("group_mask").size(1);
    auto fixed_rows = widths[0] + widths[1] + widths[2];
    auto table = layer.mlp(catalog, "static") + w.at("card_id.weight");
    auto ids = x.at("child_ids").unbind(-1);
    auto children = layer.mlp(at::cat({layer.embed(ids.at(0), "archetype"), layer.embed(ids.at(1), "child_kind"),
        table.new_zeros({ids.at(1).size(0), effect}), x.at("child_features").to(at::kFloat),
        x.at("child_extra")}, -1), "child") * x.at("child_valid").unsqueeze(1);
    auto members = lane_sum(children, x.at("child_dest"), x.at("group_valid").size(0));
    ids = x.at("group_ids").unbind(-1);
    auto groups = layer.mlp(at::cat({lane_embed(ids.at(0), table), layer.embed(ids.at(1), "group_kind"),
        layer.embed(ids.at(2), "owner"), layer.embed(ids.at(3), "form"), x.at("group_features"), members}, -1),
        "group") * x.at("group_valid").unsqueeze(1);
    ids = x.at("tower_ids").unbind(-1);
    auto towers = layer.mlp(at::cat({layer.embed(ids.at(0), "tower_kind"), layer.embed(ids.at(1), "tower_troop"),
        layer.embed(ids.at(2), "owner"), x.at("tower"), table.new_zeros({n, widths[0], effect})}, -1), "tower");
    auto cards = layer.mlp(at::cat({lane_embed(x.at("cards_card_vocab_id"), table),
        layer.embed(x.at("cards_runtime_form"), "form"), x.at("card_features").to(at::kFloat)}, -1), "card");
    auto mask = at::cat({x.at("tower_mask"), x.at("cards_mask"), x.at("group_mask")}, 1);
    auto fixed_mask = mask.slice(1, 0, fixed_rows);
    auto fixed = at::cat({towers, cards}, 1) * fixed_mask.unsqueeze(-1);
    auto tokens = at::cat({fixed.flatten(0, 1), groups});
    ids = x.at("edges").unbind(-1);
    auto source = ids.at(0), target = ids.at(1);
    // 无效目标先补零再过带偏置的线性层，保留原布局的偏置贡献。
    auto edges = layer.linear(at::cat({tokens, tokens.new_zeros({1, tokens.size(-1)})}), "edge_value");
    auto messages = edges.index_select(0, target.masked_fill(target < 0, tokens.size(0))) * layer.embed(ids.at(2), "edge_type");
    auto valid = x.at("edge_valid") & (source >= 0);
    messages = lane_sum(messages * valid.unsqueeze(1), source.clamp_min(0), tokens.size(0));
    tokens = layer.norm(tokens + at::linear(messages, w.at("message.weight")), "norm");
    auto flat = tokens * at::cat({fixed_mask.flatten(), x.at("group_valid")}).unsqueeze(1);
    auto parts = flat.slice(0, 0, n * fixed_rows).view({n, fixed_rows, -1}).split_with_sizes(widths, 1);
    auto own = parts.at(1), enemy = parts.at(2);
    auto compact = flat.to(groups.scalar_type());
    auto restore = [&](Tensor memory, int64_t keep) {
        auto rows = memory.slice(0, n * fixed_rows);
        auto dense = memory.new_zeros({n * width + rows.size(0), memory.size(-1)});
        dense.index_copy_(0, x.at("group_dest"), rows);
        auto prefix = memory.slice(0, 0, n * fixed_rows).view({n, fixed_rows, -1});
        return at::cat({prefix.slice(1, 0, keep), dense.slice(0, 0, n * width).view({n, width, -1})}, 1);
    };
    tokens = restore(compact, fixed_rows);
    auto scene = layer.normalized(at::cat({layer.pool(tokens, mask, "scene_pool"),
        own.sum(1) / 3, enemy.sum(1) / 3}, -1), "scene");
    auto values = restore(layer.mlp(compact, "lane_value"), widths[0]);
    auto spatial = layer.normalized(at::bmm(x.at("lane").to(values.scalar_type()), values).flatten(1), "lanes");
    auto lookup = [&](Tensor rows) {
        return flat.index_select(0, rows.clamp_min(0)) * (rows >= 0).unsqueeze(1);
    };
    ids = x.at("event_ids").unbind(-1);
    auto events = layer.mlp(at::cat({layer.embed(ids.at(0), "event_kind"), layer.embed(ids.at(1), "owner"),
        layer.embed(ids.at(2), "form"), lane_embed(ids.at(3), table), x.at("event_features"),
        lookup(x.at("event_source")), lookup(x.at("event_target"))}, -1), "event");
    auto event = lane_sum(events.to(at::kFloat) * x.at("event_valid").unsqueeze(1),
                          x.at("event_row"), n).to(events.scalar_type());
    ids = x.at("prev_ids").unbind(-1);
    auto history = at::cat({lane_embed(ids.at(0), table), lane_embed(ids.at(1), table),
        layer.embed(ids.at(2), "form"), layer.embed(ids.at(3), "ability"), x.at("history")}, -1);
    auto previous = layer.mlp((history * x.at("prev_mask").unsqueeze(-1)).flatten(1), "previous");
    auto rows = x.at("own_row");
    auto input = own.gather(1, rows.clamp(0, own.size(1) - 1).unsqueeze(-1).expand({-1, -1, own.size(2)}))
                 * (rows >= 0).unsqueeze(-1);
    auto empty = own.new_zeros({n, input.size(1), own.size(2) + child});
    ids = x.at("candidate_ids").unbind(-1);
    auto candidates = layer.normalized(at::cat({input, empty, lane_embed(ids.at(0), table), lane_embed(ids.at(1), table),
        layer.embed(ids.at(2), "form"), layer.embed(ids.at(3), "ability"), x.at("candidate")}, -1),
        "candidate") * x.at("candidate_mask").unsqueeze(-1);
    return {scene, spatial, layer.mlp(x.at("scalar"), "scalar"), event, previous,
            layer.pool(candidates, x.at("candidate_mask"), "pool"), enemy,
            tokens.index_select(0, x.at("act")).to(at::kFloat), candidates.index_select(0, x.at("act"))};
}
