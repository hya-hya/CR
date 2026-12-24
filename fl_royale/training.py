"""FL Royale 人机环境与逐拍奖励训练。"""

from collections import Counter, deque
from dataclasses import replace

import numpy as np

from native_runner.contracts import ActionKind
from native_runner.timeline import load_game_mode_timeline

from .hog26_deck import FIRST, LIMIT, STRIDE, TEACHER_FIRST
from .on_device.python.mobile_fair import CapturedNative, policy_environment
from .on_device.python.replay_policy import Hog26Policy, wait_action
from .phone_timing import execution_floors
from .reward_match import match_config, match_digest, opponent_for
from .tools.engine_profiles import V16

ARCHITECTURE = "fl-royale-local-v16"
WIDTH = 1024
# v16_game_state_step 先处理旧命令，发布第 5、10、… 拍的观测后推进一拍。
# 本次决策最早在下一拍入队，submit_local_command 再保证至少一拍的执行间隔。
FIRST_FRAME = STRIDE
MIN_EXECUTION_TICKS = 2
REWARD = {"win": 1, "draw": 0, "loss": -1}


def environment(native, config):
    from .on_device.python.local_v16 import LocalBattleEnv, local_bundle

    bundle = local_bundle()
    return LocalBattleEnv(
        native=native,
        card_catalog=bundle.native_card_catalog,
        semantic_subset_contract=bundle.semantic_subset_contract,
        ruleset_id=V16.ruleset_id,
        include_native_digest=False,
        **{
            key: getattr(config, key)
            for key in (
                "warmup_ticks",
                "max_battle_ticks",
                "entity_limit",
                "event_limit",
                "event_window_ticks",
                "shaping_beta",
                "shaping_tau_ticks",
                "margin",
                "pending_busy_mask",
                "hold_slack_ticks",
            )
        },
    )


def perspective(raw, owner):
    if owner == 1:
        return raw
    players = [dict(p, owner=1 - p["owner"]) for p in reversed(raw["players"])]
    objects = []
    for row in raw["objects"]:
        obj = dict(row)
        if obj.get("owner") in (0, 1):
            obj["owner"] = 1 - obj["owner"]
        if isinstance(obj.get("x"), int):
            obj["x"] = 18000 - obj["x"]
        if isinstance(obj.get("y"), int):
            obj["y"] = 32000 - obj["y"]
        objects.append(obj)
    return dict(raw, objects=objects, players=players, crownsRaw=list(reversed(raw["crownsRaw"])))


def tracking_rules():
    from .on_device.python.local_v16 import CARDS

    return CARDS, load_game_mode_timeline(72000006).timeline


class TrainingPolicy(Hog26Policy):
    """每个阵营在单局内固定权重，各分支仅保留最近一次相同输入的输出。"""

    def __init__(self, weights):
        super().__init__(weights)
        self.enable_opponent_tracking(*tracking_rules())
        self._card_key = self._tower_key = None
        self._board_key = self._event_key = None

    def board_features(self, board, b):
        # 排除两个计时字段，保留手牌顺序、六塔和当前及三秒前的分区兵力。
        key = board.dtype, board[2:].tobytes()
        if key != self._board_key:
            self._board_parts = super().board_features(board, b)
            self._board_key = key
        return self._board_parts

    def event_features(self):
        # 仅复用事件嵌入和原始时间。事件距当前拍的时长仍在 scores 中逐拍计算。
        key = tuple(self.public_events)
        if key != self._event_key:
            self._event_parts = super().event_features()
            self._event_key = key
        return self._event_parts

    def card_scores(self, side):
        # 历史只在 append 中追加，双方事件都会改变隐层，不能只看己方手牌。
        key = self.count, side
        if key != self._card_key:
            self._cards = super().card_scores(side)
            self._card_key = key
        return self._cards

    def tower_scores(self, b, cards):
        # 六塔当前血量、最大血量和可出牌集合共同决定融合项。
        key = b[6:18].tobytes(), tuple(cards)
        if key != self._tower_key:
            self._tower = super().tower_scores(b, cards)
            self._tower_key = key
        return self._tower


def scheduled_action(action, minimum=MIN_EXECUTION_TICKS):
    """只缩短引擎推进步长，不提前执行动作或再次抽样。老师主动指定的更晚期限仍有效。"""
    if action.kind == ActionKind.WAIT:
        return wait_action(action.owner, 1)
    if action.kind not in (ActionKind.PLAY_CARD, ActionKind.ACTIVATE_ABILITY):
        raise ValueError("师生训练收到不支持的动作")
    return replace(
        action, next_decision_ticks=1, execute_offset_ticks=max(minimum, action.execute_offset_ticks)
    )


class PolicyFrames(CapturedNative):
    """按手机节奏交付原生帧。策略环境只重读已实际提交的命令回执。"""

    def __init__(self, raw, match, owner, audit_env):
        super().__init__({"ordinary": raw})
        self.owner = owner
        self.receipts = deque()
        self.actions = ()
        self.environment, self.initial = policy_environment(self, match)
        self.environment._placement_mask_cache = audit_env._placement_mask_cache
        self.environment._runtime_placement_cache = audit_env._runtime_placement_cache
        self.environment._tower_state = audit_env._tower_state

    def advance(self, raw, receipts):
        if raw["tick"] != self.capture["ordinary"]["tick"] + STRIDE:
            raise ValueError("策略观测缺少连续的手机决策帧")
        self.capture = {"ordinary": raw}
        self.receipts.extend(receipts)
        observations, *_ = self.environment.step(
            {self.owner: self.actions}, record_trace=False,
            observation_owners=(self.owner,), policy_features_only=True,
        )
        if self.receipts or observations[self.owner].tick != raw["tick"]:
            raise ValueError("原生回执或观测拍号与策略动作不符")
        return observations[self.owner]

    def queue_hand_action_at(self, action, **_):
        return self._receipt(action)

    def queue_ability_action_at(self, action, **_):
        return self._receipt(action)

    def _receipt(self, action):
        if not self.receipts:
            raise ValueError("策略动作缺少实际队列回执")
        submitted, receipt = self.receipts.popleft()
        if submitted != action:
            raise ValueError("策略与审计的原生命令参数不符")
        return receipt


def reward_game(env, seed, side, *, student, audit, opponent, phone_timing=None):
    """双方按手机时钟决策，原生执行和塔血仍逐拍核验。"""
    from native_runner.training.v4.parallel_fl16 import Actors

    match = match_config(seed, side, opponent, phone_timing=phone_timing)
    match = env.native.prepare_training_match(match)
    obs, _ = env.reset(
        match_config=match,
        options={
            "render_mode": "headless",
            "decision_ticks": STRIDE,
            "defer_headless_warmup": True,
            "event_driven_decisions": False,
            "allow_initial_remaining_runtime_rejections": True,
        },
    )
    # 原生建局核验了第零拍与空命令队列。不跳过手机端用来初始化历史的开局观测。
    start = env.native.training_evidence["initial_tick"]
    if type(start) is not int or start != 0 or obs[side].tick != start or student.frame_ticks != STRIDE:
        raise ValueError("师生对局缺少零拍或预热时间线异常")
    other = 1 - side
    floors = execution_floors(phone_timing, seed)
    actors = None
    policy_frames = None
    first_frame = None
    student.rng = np.random.default_rng(seed)
    env.native.policies[side] = student
    waits = {i: (wait_action(i, 1),) for i in (0, 1)}
    windows = 0
    try:
        audit.observe(obs)
        while obs[0].tick < 7000:
            tick = obs[0].tick
            if tick != obs[1].tick:
                raise RuntimeError("双方原生拍号不一致")
            actions = waits.copy()
            # 零拍只做建局审计。手机 JNI 首次请求的参数是 0，实际交付第 5 拍。
            if FIRST_FRAME <= tick < LIMIT and tick % STRIDE == 0:
                raw_frame = env.raw_observation
                if actors is None:
                    first_frame = tick
                    if tick != FIRST_FRAME:
                        raise ValueError("端上首帧拍号不符")
                    payload = match.to_replay_dict()
                    policy_frames = [PolicyFrames(raw_frame, payload, owner, env) for owner in (0, 1)]
                    teacher_view = policy_frames[other]
                    initial = {
                        i: next(x.elixir_exact for x in o.players if x.owner == i)
                        for i, o in teacher_view.initial.items()
                    }
                    actors = Actors(teacher_view.environment, teacher_view.initial, initial, owners=(other,))
                    policy_obs = {i: frame.initial[i] for i, frame in enumerate(policy_frames)}
                    for frame in policy_frames:
                        frame.initial = None
                else:
                    policy_obs = {
                        i: frame.advance(raw_frame, env.native.policy_receipts[i])
                        for i, frame in enumerate(policy_frames)
                    }
                env.native.policy_receipts = [[], []]
                student_floor, teacher_floor = (
                    (MIN_EXECUTION_TICKS, MIN_EXECUTION_TICKS) if floors is None
                    else (int(floors[0][tick // STRIDE]), int(floors[1][tick // STRIDE]))
                )
                decoded = actors.decide({other: policy_obs[other]}, tick >= TEACHER_FIRST)
                if decoded and (commands := decoded[other]):
                    policy_frames[other].actions = commands
                    actions[other] = tuple(scheduled_action(a, teacher_floor) for a in commands)
                else:
                    policy_frames[other].actions = ()
                raw = perspective(raw_frame, side)
                board = student.observe_board(raw)
                observation = policy_obs[side]
                own = raw["players"][1]
                if tick >= FIRST:
                    if student.source:
                        # 手机的速猪直接读原生技能控制器。审计仅将同一施法者映射为实体键。
                        sources = env.action_mask(side, legal_placements_only=True).ability_sources
                        if len(sources) != 1:
                            raise ValueError("手机技能控制器与原生审计的就绪状态冲突")
                        observation = replace(
                            observation, action_mask=replace(observation.action_mask, ability_sources=sources)
                        )
                    action = student.native_action(observation, board, own["elixirRaw"], training=True)
                    policy_frames[side].actions = () if action.kind == ActionKind.ACTIVATE_ABILITY else (action,)
                    actions[side] = (scheduled_action(action, student_floor),)
                    windows += 1
            audit.request(tick, actions)
            obs, _, terms, truncs, _ = env.step(
                actions, record_trace=False, policy_features_only=True, battle_evidence_only=True
            )
            audit.observe(obs)
            if truncs["__all__"]:
                raise RuntimeError("对局被截断")
            if terms["__all__"]:
                terminal = obs[side].terminal
                if not terminal.ended or terminal != obs[other].terminal or not env.native.verify_training_result():
                    raise RuntimeError("缺少一致的完整终局")
                end = obs[side].tick
                if windows != len(range(FIRST, min(end, LIMIT), STRIDE)):
                    raise RuntimeError("终局决策拍覆盖不符")
                if not 0 < student.decisions <= windows:
                    raise RuntimeError("学生训练决策缺失")
                rejected = {
                    (owner, *item) for owner, evidence in enumerate(audit.sides) for item in evidence["rejected"]
                }
                result = "draw" if terminal.winner is None else "win" if terminal.winner == side else "loss"
                row = dict(
                    env.native.training_evidence,
                    seed=seed,
                    student_owner=side,
                    first_frame=first_frame,
                    opponent=opponent,
                    winner=terminal.winner,
                    result=result,
                    ticks=end,
                    windows=windows,
                    rejected=[list(item) for item in sorted(rejected, key=str)],
                    audit=audit.report(),
                    decisions=student.decisions,
                    reward=REWARD[result],
                    parity=student.checked,
                    boundary_checks=student.boundary_checks,
                    boundary_changes=student.boundary_changes,
                )
                return row
        raise RuntimeError("未产生真实终局")
    finally:
        env.native.policies.clear()
        env.native.policy_receipts = None
        if actors is not None:
            actors.close()


def training_plan(seed, *, evaluation=False):
    if seed <= 0 or seed + (WIDTH - 1) * 7919 >= 2**31:
        raise ValueError("对局种子越界")
    return [(seed + i * 7919, 1 if evaluation else i % 2) for i in range(WIDTH)]


def verify(rows, plan, *, evaluation=False, phone_timing=None):
    if len(plan) != WIDTH or plan != training_plan(plan[0][0], evaluation=evaluation):
        raise ValueError("对局必须使用 1024 个独立种子和指定阵营")
    if len(rows) != len(plan) or len({row["generation"] for row in rows}) != len(plan):
        raise ValueError("终局不全或重复")
    result = Counter()
    for index, (row, (seed, side)) in enumerate(zip(rows, plan, strict=True)):
        opponent = "hog26" if evaluation else opponent_for(index)
        winner = row["winner"]
        target = "draw" if winner is None else "win" if winner == side else "loss"
        if (
            (winner is not None and (type(winner) is not int or winner not in (0, 1)))
            or type(row["result_raw"]) is not int
            or row["result_raw"] != (-1 if winner is None else winner)
            or type(row["student_owner"]) is not int
            or type(row["terminal_tick"]) is not int
            or not FIRST < row["terminal_tick"] <= 7000
            or (row["seed"], row["student_owner"], row["result"]) != (seed, side, target)
            or row["ticks"] != row["terminal_tick"]
            or row["opponent"] != opponent
            or row["match_sha256"] != match_digest(seed, side, opponent, phone_timing=phone_timing)
            or row["rejected"]
        ):
            raise ValueError("终局、阵营、种子不符，或任一方有动作拒绝")
        if row["reward"] != REWARD[target]:
            raise ValueError("奖励与胜负不符")
        result[target] += 1
    return result
