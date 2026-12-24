"""只用结构化字段检查逐拍局面，不建局。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_runner.training.replay252k import batch_actor, batch_field, skills, tactics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@pytest.mark.parametrize("special", [False, True])
def test_field_perspective_history_and_deployment(special):
    extra = skills.EXTRA if special else 0
    words = batch_actor.INPUT_WORDS + extra
    actor = SimpleNamespace(width=2, skills=special, device=torch.empty((4, words), dtype=torch.int32, device="cuda"))
    masks = np.zeros((124, 2, 16, 576), np.uint8)
    masks[2:4, :, 3] = 1
    field = batch_field.Battlefield(actor, [(42, 2, 2, 2), (43, 3, 0, 0)], masks)
    source, units, result = field.buffers
    # 交叉对局按策略分区，同一世界的两个视角不相邻。
    for lane, owner in ((0, 0), (2, 1)):
        row = source[lane]
        row[:8] = [1, 1, 40000, 0, 40000, 50000, 0, 0]
        row[22:26] = [2, 3, 0, 0]
        row[26:32] = [3000, 0, 0, 3200, 400, 500]
        row[32:38] = [4000, 2100, 2200, 4100, 2300, 2400]
        row[54:] = [owner, 1, 0, 3, 17, 1]
        if special:
            row[47:51] = [3000, 7000, 101, 400]
    units[0, 1, 1:, 3] = -1
    units[0, 1, 0] = [9000, 16000, 250, 0, 2, 2]
    units[1, 1, 0] = [100, 100, 50, 1, 0, 0]

    def advance(sample, hp):
        source[[0, 2], 20] = sample + 130
        source[[0, 2], 56] = sample
        units[0, 1, 0, 2] = hp
        field.update()
        torch.cuda.current_stream().synchronize()
        raw = actor.device.cpu().numpy()
        np.testing.assert_array_equal(raw[:, 4:8], result[:, :4])
        np.testing.assert_array_equal(raw[:, -tactics.BOARD-extra:], result[:, batch_field.PACKED:])
        assert not raw[[1, 3]].any()
        return raw

    raw = advance(0, 250)
    assert raw[0, 3:8].tolist() == [1, 2, 0, 0, 0]
    legal = raw[:, batch_actor.HEADER:batch_actor.HEADER + 576].copy().view(np.uint8).reshape(4, 4, 576)
    packed = result[:, 4:76].copy().view(np.uint8)
    np.testing.assert_array_equal(np.unpackbits(packed, axis=1, bitorder="little").reshape(4, 4, 576), legal)
    for lane in (0, 2):
        assert legal[lane, 0, 295:300].tolist() == [1, 0, 0, 0, 1]
        assert not legal[lane, 1:].any()
    board = result[:, batch_field.PACKED:]
    assert board[0, 6:12].tolist() == [3000, 0, 0, 3200, 500, 400]
    assert board[2, 12:18].tolist() == [4100, 2300, 2400, 4000, 2100, 2200]
    assert board[0, 30:32].tolist() == [1, 250]
    assert board[2, 46:48].tolist() == [1, 250]
    assert board[2, 18:20].tolist() == [1, 50]
    if special:
        assert board[0, 91:93].tolist() == [15000, 25000]
        assert board[2, 91:93].tolist() == [3000, 7000]
        assert board[0, 98 + 27] == 250
        assert board[2, 98 + 48 + 27] == 250
    for sample in (1, 59, 60, 61):
        advance(sample, 250 + sample)
        assert board[0, 31] == 250 + sample
        assert board[0, 63] == 250 + max(0, sample - 60)
