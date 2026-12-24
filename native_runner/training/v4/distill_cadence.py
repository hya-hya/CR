"""离线蒸馏的决策间隔与终局采集核验。"""

DECISION_STRIDE = 20
FIRST_DECISION = 130
DECISION_LIMIT = 6000


def verify_windows(terminal_tick, counts, stride):
    """包含所有等待、不可表示和被拒绝的决策，不把有效标签数当作采集次数。"""
    expected = len(range(FIRST_DECISION, min(terminal_tick, DECISION_LIMIT), DECISION_STRIDE))
    if (stride != DECISION_STRIDE or not counts or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != expected):
        raise ValueError(f"蒸馏采集窗口不完整，终局拍 {terminal_tick}，应有 {expected} 次决策")
