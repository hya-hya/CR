"""速猪策略的分路汇总和按需落点编码。输入与动作沿用 V4 内存观测契约。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .catalog import CardCatalogV1
from .components import ActiveEffectEncoder, LearnedSetPool, ResidualSpatialBlock, gather_memory, mlp
from .config import CHILD_FEATURE_NAMES, GROUP_FEATURE_NAMES, ModelConfigV4
from .tensors import ActionCandidatesV4, CardSetV4, EncodedObservationV4, PreviousActionV4, UniversalSemanticBatchV4


def _sum_rows(values: Tensor, indices: Tensor, count: int) -> Tensor:
    """按批内地址累加。调用者在累加前屏蔽无效行。"""
    result = values.new_zeros((values.shape[0], count, values.shape[2]))
    if count and indices.shape[1]:
        result.scatter_add_(1, indices.unsqueeze(-1).expand_as(values), values)
    return result


def _geometry(pos: Tensor) -> Tensor:
    # 坐标已按行动方旋转。保留连续位置和左右、河岸分界。
    x, y = pos.unbind(-1)
    x = x / 9 - 1
    y = y / 16 - 1
    return torch.stack((x, y, x.abs(), y.abs(), torch.sign(x), torch.sign(y)), dim=-1)


_AGE = CHILD_FEATURE_NAMES.index("age_over_60000ms")


def _recent(features: Tensor) -> Tensor:
    # 将归一化的年龄展开为局部时间段，便于区分新出现的单位和存活较久的单位。
    age = features[..., _AGE] * 60
    return torch.stack((age * 2, age - 0.5, (age - 1.5) / 2, (age - 3.5) / 4), dim=-1).clamp(0, 1)


def _river(position: Tensor) -> Tensor:
    # 用连续的距离刻画过河前后，左右路使用相同尺度。
    y = position[..., 1] - 16
    return torch.stack((y / 1.5, y / 4, (y + 6) / 2, (y - 6) / 2), dim=-1).clamp(-1, 1)


_VX = GROUP_FEATURE_NAMES.index("mean_velocity_x_over_10")
_VY = GROUP_FEATURE_NAMES.index("mean_velocity_y_over_10")


def _approach(pos: Tensor, features: Tensor) -> Tensor:
    # 按所在半场较近的一侧编码到桥头和两座边塔的相对距离。
    x, y = pos.unbind(-1)
    vx = features[..., _VX] * 10
    vy = features[..., _VY] * 10
    lane = (x - 9).abs() - 5.5
    return torch.stack((lane / 3, (y - 6.5) / 5, (y - 25.5) / 5, (y - 16 + vy) / 3, vx, vy), dim=-1).clamp(-1, 1)


def _lane_weights(batch: UniversalSemanticBatchV4) -> Tensor:
    t, g = batch.towers, batch.groups
    x = torch.cat((t.position[..., 0], g.position[..., 0]), dim=1)
    owners = torch.cat((t.owner_type, g.owner_type), dim=1)
    known = (owners < 2) & torch.cat((t.mask, g.mask), dim=1)
    # 中线附近连续分配，位置穿过中线时表征不会突然翻转。
    right = (x - 8.5).clamp(0, 1)
    left = 1 - right
    own = known & (owners == 0)
    enemy = known & (owners == 1)
    return torch.stack((own * left, own * right, enemy * left, enemy * right), dim=1)


def _history_features(prev: PreviousActionV4, width: int) -> Tensor:
    cell = prev.target_cell.clamp_min(0)
    pos = torch.stack((cell % width, cell // width), dim=-1) + 0.5
    return torch.cat((
        _geometry(pos) * (prev.target_cell >= 0).unsqueeze(-1),
        prev.source_position / 32,
        torch.stack((prev.variant, prev.delay_offset_bin, prev.action_mask.long()), dim=-1).float(),
    ), dim=-1)


def _scalar_features(batch: UniversalSemanticBatchV4, levels: Tensor) -> Tensor:
    prices = batch.candidates.elixir[:, None] - levels
    return torch.cat((batch.match_scalars, prices.clamp(-1, 1), (prices * 5).clamp(-1, 1)), dim=-1)


def _candidate_features(a: ActionCandidatesV4) -> Tensor:
    balance = a.elixir[:, None] - a.cost
    # ONNX Concat 不隐式提升整数和布尔类型，显式使用余额的浮点精度。
    extra = torch.stack((
        a.variant.to(balance.dtype), balance / 10, balance.clamp(-1, 1), (balance >= -1e-6).to(balance.dtype),
    ), dim=-1)
    return torch.cat((a.runtime_features, extra), dim=-1)


class LaneEncoder(nn.Module):
    """先将每条关系汇入端点，再按阵营和左右路汇总，避免全体两两配对。"""

    def __init__(self, cfg: ModelConfigV4, cards: CardCatalogV1, effect_count: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.token_dim
        c = cfg.card_semantic_dim
        static, mechanics = cards.feature_tensors()
        self.register_buffer("catalog", torch.cat((static, mechanics), dim=1), persistent=False)
        self.register_buffer("price_levels", torch.arange(1, 11, dtype=torch.float32), persistent=False)
        self.card_id = nn.Embedding(cards.vocab_size, c, padding_idx=0)
        self.static = mlp(self.catalog.shape[1], 128, c)
        self.form = nn.Embedding(cfg.form_type_count, 8)
        self.owner = nn.Embedding(cfg.owner_type_count, 8)
        self.ability = nn.Embedding(cfg.ability_vocab_size, 16, padding_idx=0)
        self.card = mlp(c + 8 + 2 + cfg.card_runtime_feature_dim, d, d)
        self.effect = nn.Embedding(effect_count, cfg.effect_dim, padding_idx=0)
        self.active_effect = ActiveEffectEncoder(cfg)
        self.archetype = nn.Embedding(cfg.child_archetype_count, 32)
        self.child_kind = nn.Embedding(cfg.child_type_count, 8)
        self.child = mlp(cfg.child_feature_dim + 32 + 8 + cfg.effect_dim + 5 + 4, 96, cfg.child_dim)
        self.group_kind = nn.Embedding(cfg.group_type_count, 8)
        self.group = mlp(c + cfg.group_feature_dim + cfg.child_dim + 8 * 3 + 6 + 4 + 6, d, d)
        self.tower_kind = nn.Embedding(cfg.tower_type_count, 8)
        self.tower_troop = nn.Embedding(cfg.tower_troop_type_count, 8)
        self.tower = mlp(cfg.tower_feature_dim + cfg.effect_dim + 8 * 3 + 6, d, d)
        self.edge_type = nn.Embedding(cfg.relation_type_count, 32)
        self.edge_value = nn.Linear(d, 32)
        self.message = nn.Linear(32, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.lane_value = mlp(d, d, 64)
        self.lanes = nn.Sequential(mlp(4 * 64, 256, cfg.spatial_summary_dim), nn.LayerNorm(cfg.spatial_summary_dim))
        self.scene_pool = LearnedSetPool(d, d, slots=4)
        self.scene = nn.Sequential(mlp(3 * d, 256, d), nn.LayerNorm(d))
        self.event_kind = nn.Embedding(cfg.event_type_count, 16)
        self.event = mlp(c + 16 + 8 + 8 + cfg.event_feature_dim + 2 * d, 96, cfg.event_summary_dim)
        self.scalar = mlp(cfg.generic_scalar_dim + 20, 128, cfg.scalar_summary_dim)
        self.previous = mlp((2 * c + 8 + 16 + 6 + 2 + 3) * cfg.max_micro_actions, 128, cfg.previous_action_dim)
        self.candidate = nn.Sequential(
            mlp(2 * d + cfg.child_dim + 2 * c + 8 + 16 + cfg.candidate_runtime_feature_dim + 4, 256, cfg.candidate_dim),
            nn.LayerNorm(cfg.candidate_dim),
        )
        self.pool = LearnedSetPool(cfg.candidate_dim, cfg.candidate_summary_dim, slots=2)

    def card_table(self) -> Tensor:
        return self.static(self.catalog) + self.card_id.weight

    def card_tokens(self, cards: CardSetV4, table: Tensor) -> Tensor:
        result = self.card(
            torch.cat(
                (
                    F.embedding(cards.card_vocab_id, table),
                    self.form(cards.runtime_form),
                    cards.role_bits.to(table.dtype),
                    cards.runtime_features,
                ),
                dim=-1,
            )
        )
        return result * cards.mask.unsqueeze(-1)

    def _tokens(self, batch: UniversalSemanticBatchV4, table: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        g, t = batch.groups, batch.towers
        child_effect, tower_effect = self.active_effect(
            batch.active_effects,
            effect_memory=self.effect.weight,
            child_count=g.child_mask.shape[1],
            tower_count=t.mask.shape[1],
        )
        children = self.child(
            torch.cat(
                (
                    self.archetype(g.child_archetype_id),
                    self.child_kind(g.child_type),
                    child_effect,
                    g.child_features,
                    _recent(g.child_features),
                    g.child_extent / 32,
                    g.child_radius.unsqueeze(-1) / 9,
                ),
                dim=-1,
            )
        ) * g.child_mask.unsqueeze(-1)
        members = _sum_rows(children, g.child_group_index, g.mask.shape[1])
        groups = self.group(
            torch.cat(
                (
                    F.embedding(g.source_card_vocab_id, table),
                    self.group_kind(g.group_type),
                    self.owner(g.owner_type),
                    self.form(g.runtime_form),
                    g.features,
                    _geometry(g.position),
                    _river(g.position),
                    _approach(g.position, g.features),
                    members,
                ),
                dim=-1,
            )
        )
        towers = self.tower(
            torch.cat(
                (
                    self.tower_kind(t.tower_type),
                    self.tower_troop(t.tower_troop_type),
                    self.owner(t.owner_type),
                    t.features,
                    _geometry(t.position),
                    tower_effect,
                ),
                dim=-1,
            )
        )
        own = self.card_tokens(batch.own_cards, table)
        enemy = self.card_tokens(batch.opponent_cards, table)
        mask = torch.cat((t.mask, batch.own_cards.mask, batch.opponent_cards.mask, g.mask), dim=1)
        tokens = torch.cat((towers, own, enemy, groups), dim=1) * mask.unsqueeze(-1)
        edges = batch.relation_edges
        messages = gather_memory(self.edge_value(tokens), edges.target) * self.edge_type(edges.relation_type)
        messages = _sum_rows(messages * edges.mask.unsqueeze(-1), edges.source, tokens.shape[1])
        tokens = self.norm(tokens + self.message(messages)) * mask.unsqueeze(-1)
        return tokens, mask, children

    def _lanes(self, batch: UniversalSemanticBatchV4, towers: Tensor, groups: Tensor) -> Tensor:
        weights = _lane_weights(batch)
        values = self.lane_value(torch.cat((towers, groups), dim=1))
        return self.lanes(torch.bmm(weights.to(values.dtype), values).flatten(1))

    def forward(self, batch: UniversalSemanticBatchV4) -> EncodedObservationV4:
        table = self.card_table()
        tokens, mask, children = self._tokens(batch, table)
        towers, own, enemy, groups = tokens.split(
            [
                batch.towers.mask.shape[1],
                batch.own_cards.mask.shape[1],
                batch.opponent_cards.mask.shape[1],
                batch.groups.mask.shape[1],
            ],
            dim=1,
        )
        scene = self.scene(torch.cat((self.scene_pool(tokens, mask), own.sum(1) / 3, enemy.sum(1) / 3), dim=-1))
        spatial = self._lanes(batch, towers, groups)
        e = batch.events
        events = self.event(
            torch.cat(
                (
                    self.event_kind(e.event_type),
                    self.owner(e.owner_type),
                    self.form(e.source_form),
                    F.embedding(e.source_card_vocab_id, table),
                    e.features,
                    gather_memory(groups, e.source_group_index),
                    gather_memory(tokens, e.target_token_index),
                ),
                dim=-1,
            )
        )
        event_summary = (events * e.mask.unsqueeze(-1)).sum(1)
        prev = batch.previous_action
        history = torch.cat(
            (
                F.embedding(prev.visible_card_vocab_id, table),
                F.embedding(prev.effective_card_vocab_id, table),
                self.form(prev.effective_form),
                self.ability(prev.ability_vocab_id),
                _history_features(prev, self.cfg.board_width),
            ),
            dim=-1,
        )
        previous = self.previous((history * prev.action_mask.unsqueeze(-1)).flatten(1))
        a = batch.candidates
        scalar = self.scalar(_scalar_features(batch, self.price_levels))
        candidates = self.candidate(
            torch.cat(
                (
                    gather_memory(own, a.own_card_row),
                    gather_memory(groups, a.source_group_index),
                    gather_memory(children, a.source_child_index),
                    F.embedding(a.visible_card_vocab_id, table),
                    F.embedding(a.effective_card_vocab_id, table),
                    self.form(a.effective_form),
                    self.ability(a.ability_vocab_id),
                    _candidate_features(a),
                ),
                dim=-1,
            )
        ) * a.mask.unsqueeze(-1)
        return EncodedObservationV4(
            scene_state=scene,
            token_memory=torch.cat((scene[:, None], tokens), dim=1),
            token_mask=torch.cat((torch.ones_like(mask[:, :1]), mask), dim=1),
            own_card_memory=own,
            group_memory=groups,
            child_memory=children,
            spatial_memory=batch.explicit_spatial_planes,
            spatial_summary=spatial,
            scalar_summary=scalar,
            event_summary=event_summary,
            previous_action_summary=previous,
            candidate_memory=candidates,
            candidate_summary=self.pool(candidates, a.mask),
        )


class ResponseEncoder(nn.Module):
    """在选卡时让各候选分别查询当前场面，保留手牌换序等变性。"""

    def __init__(self, cfg: ModelConfigV4):
        super().__init__()
        d = cfg.candidate_dim
        self.state = nn.Linear(cfg.lstm_hidden_dim, d)
        self.attention = nn.MultiheadAttention(
            d, cfg.attention_heads, kdim=cfg.token_dim, vdim=cfg.token_dim, batch_first=True
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, policy_context: Tensor, encoded: EncodedObservationV4) -> Tensor:
        cards = encoded.candidate_memory
        responses, _ = self.attention(
            cards + self.state(policy_context).unsqueeze(1),
            encoded.token_memory,
            encoded.token_memory,
            key_padding_mask=~encoded.token_mask,
            need_weights=False,
        )
        return self.norm(cards + responses)


class PlacementEncoder(nn.Module):
    """出牌分支才铺开棋盘。共享状态只含按路汇总，训练与部署共用落点逻辑。"""

    def __init__(self, cfg: ModelConfigV4):
        super().__init__()
        self.cfg = cfg
        d = cfg.spatial_hidden_channels
        self.project = nn.Linear(cfg.token_dim, cfg.learned_scatter_channels)
        y, x = torch.meshgrid(torch.arange(cfg.board_height), torch.arange(cfg.board_width), indexing="ij")
        coords = _geometry(torch.stack((x, y), dim=-1) + 0.5).permute(2, 0, 1).unsqueeze(0)
        self.register_buffer("coords", coords, persistent=False)
        self.position = nn.Parameter(torch.randn(1, d, cfg.board_height, cfg.board_width) * 0.04)
        self.input = nn.Conv2d(cfg.explicit_spatial_channels + cfg.learned_scatter_channels + 6, d, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualSpatialBlock(d) for _ in range(cfg.spatial_res_blocks)))

    def forward(self, batch: UniversalSemanticBatchV4, encoded: EncodedObservationV4) -> Tensor:
        g = batch.groups
        # 只依赖部署和 PPO 都传输的 token_memory；训练时可能已裁掉无引用的尾列。
        start = 1 + batch.global_token_count - g.mask.shape[1]
        group_tokens = encoded.token_memory[:, start:]
        count = group_tokens.shape[1]
        # 仅用行动方可见的单位与塔，按格心进行双线性分配。
        t = batch.towers
        tokens = torch.cat((encoded.token_memory[:, 1 : 1 + t.mask.shape[1]], group_tokens), dim=1)
        valid = torch.cat((t.mask, g.mask[:, :count]), dim=1)
        xy = torch.cat((t.position, g.position[:, :count]), dim=1)
        return self.place(tokens, valid, xy, encoded.spatial_memory)

    def place(self, tokens: Tensor, valid: Tensor, xy: Tensor, planes: Tensor) -> Tensor:
        """部署和按出牌行整理的训练批次共用棋盘计算。"""
        h, w = self.cfg.board_height, self.cfg.board_width
        xy = xy - 0.5
        corners = xy.floor()
        dx, dy = (xy - corners).unbind(-1)
        x, y = corners.long().unbind(-1)
        x0, x1 = x.clamp(0, w - 1), (x + 1).clamp(0, w - 1)
        y0, y1 = y.clamp(0, h - 1) * w, (y + 1).clamp(0, h - 1) * w
        cells = torch.stack((y0 + x0, y0 + x1, y1 + x0, y1 + x1), dim=2)
        weights = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), dim=2)
        values = self.project(tokens) * valid.unsqueeze(-1)
        values = values[:, :, None] * weights.to(values.dtype).unsqueeze(-1)
        board = _sum_rows(values.flatten(1, 2), cells.flatten(1, 2), h * w)
        board = board.transpose(1, 2).unflatten(-1, (h, w))
        features = torch.cat((planes, board, self.coords.expand(tokens.shape[0], -1, -1, -1)), dim=1)
        hidden = self.input(features)
        return self.blocks(hidden + self.position.to(hidden.dtype))
