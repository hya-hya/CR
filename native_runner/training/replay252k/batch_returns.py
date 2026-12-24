"""原生终局奖励与逐轨迹双精度回报。每个程序独立逆序递推，不跨阵营。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _returns(offsets, values, discounts, traces, terminal, blend, output):
    lane = tl.program_id(0)
    start = tl.load(offsets + lane)
    end = tl.load(offsets + lane + 1)
    mix = tl.load(blend)
    one = tl.full((), 1., tl.float64)
    following = tl.full((), 0., tl.float64)
    gae = tl.full((), 0., tl.float64)
    total = tl.full((), 0., tl.float64)
    reward = tl.load(terminal + lane)
    for j in range(0, end - start):
        i = end - 1 - j
        value = tl.load(values + i)
        discount = tl.load(discounts + i)
        trace = tl.load(traces + i)
        delta = reward + discount * following - value
        gae = delta + discount * trace * gae
        total = reward + discount * total
        tl.store(output + i, (one - mix) * gae + mix * (total - value))
        following = value
        reward = tl.full((), 0., tl.float64)


def advantages(stats, offsets, recipe):
    gamma, decay, mix = (recipe[k] for k in ("gamma", "gae_lambda", "mc_mix"))
    if not (0 < gamma <= 1 and 0 <= decay <= 1 and 0 <= mix <= 1 and recipe["shaping_beta"] == 0):
        raise ValueError("终局折扣或回报配方无效")
    if (not stats.is_cuda or stats.dtype != torch.float64 or stats.ndim != 2 or stats.size(1) != 5
            or offsets.device != stats.device or offsets.dtype != torch.long or offsets.ndim != 1
            or not offsets.is_contiguous() or len(offsets) < 2):
        raise ValueError("需要同一 CUDA 设备上的双精度轨迹和连续边界")
    duration = stats[:, 3].contiguous()
    if not ((offsets[0] == 0) & (offsets[-1] == len(stats)) & (offsets.diff() > 0).all()
            & torch.isfinite(stats).all() & (duration > 0).all()):
        raise ValueError("决策边界、持续时间或行为记录无效")
    last = offsets[1:] - 1
    delay, outcome = stats[last, 2], stats[last, 4]
    if not ((delay >= 0) & (delay < duration[last]) & ((outcome.abs() == 1) | (outcome == 0))).all():
        raise ValueError("终局前等待时间或胜负无效")
    # 最后一次推进的奖励在累加该段拍数之前入账。保留不足五拍的尾段。
    terminal = torch.pow(gamma, delay) * outcome
    output = torch.empty_like(duration)
    with torch.cuda.device(stats.device):
        _returns[(len(last),)](offsets, stats[:, 0].contiguous(), torch.pow(gamma, duration),
                               torch.pow(decay, duration), terminal, stats.new_tensor(mix), output,
                               num_warps=1, enable_fp_fusion=False)
    if not torch.isfinite(output).all():
        raise ValueError("优势出现非有限值")
    return output
