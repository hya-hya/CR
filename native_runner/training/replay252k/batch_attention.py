"""双事件增量注意力。每个程序独占一个视角的一头，写入缓存并只读它之前的有效前缀。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _append_attention(qkv, storage, positions, output, lanes, B: tl.constexpr, T: tl.constexpr, N: tl.constexpr):
    idx = tl.program_id(0)
    lane = idx // 3
    head = idx % 3
    start = tl.load(positions + lane).to(tl.int32)
    d = tl.arange(0, 64)
    base = lane * (2 * 576) + head * 64 + d
    query0 = tl.load(qkv + base)
    key0 = tl.load(qkv + base + 192)
    value0 = tl.load(qkv + base + 384)
    query1 = tl.load(qkv + base + 576)
    key1 = tl.load(qkv + base + 576 + 192)
    value1 = tl.load(qkv + base + 576 + 384)
    slot = lane if lanes is None else tl.load(lanes + lane).to(tl.int32)
    block = (slot * 3 + head) * T * 64
    stride: tl.constexpr = B * 3 * T * 64
    dest = block + start * 64 + d
    tl.store(storage + dest, key0)
    tl.store(storage + dest + stride, value0)
    tl.store(storage + dest + 64, key1)
    tl.store(storage + dest + 64 + stride, value1)

    # 首个事件永远看不到其后的事件。在线归一化以本次追加项起步，空历史也有合法分母。
    m0 = tl.sum(query0 * key0, 0) * 0.125
    acc0 = value0
    sum0 = tl.full((), 1., tl.float32)
    l10 = tl.sum(query1 * key0, 0) * 0.125
    l11 = tl.sum(query1 * key1, 0) * 0.125
    m1 = tl.maximum(l10, l11)
    w10 = tl.exp(l10 - m1)
    w11 = tl.exp(l11 - m1)
    acc1 = w10 * value0 + w11 * value1
    sum1 = w10 + w11

    for t in range(0, start, N):
        rows = t + tl.arange(0, N)
        valid = rows < start
        offset = block + rows[:, None] * 64 + d[None, :]
        k = tl.load(storage + offset, valid[:, None], 0.)
        v = tl.load(storage + stride + offset, valid[:, None], 0.)
        s0 = tl.where(valid, tl.sum(k * query0[None, :], 1) * 0.125, -float("inf"))
        s1 = tl.where(valid, tl.sum(k * query1[None, :], 1) * 0.125, -float("inf"))
        next0 = tl.maximum(m0, tl.max(s0, 0))
        next1 = tl.maximum(m1, tl.max(s1, 0))
        scale0 = tl.exp(m0 - next0)
        scale1 = tl.exp(m1 - next1)
        w0 = tl.exp(s0 - next0)
        w1 = tl.exp(s1 - next1)
        acc0 = scale0 * acc0 + tl.sum(v * w0[:, None], 0)
        acc1 = scale1 * acc1 + tl.sum(v * w1[:, None], 0)
        sum0 = scale0 * sum0 + tl.sum(w0, 0)
        sum1 = scale1 * sum1 + tl.sum(w1, 0)
        m0 = next0
        m1 = next1
    out = lane * 384 + head * 64 + d
    tl.store(output + out, acc0 / sum0)
    tl.store(output + out + 192, acc1 / sum1)


def attend(qkv, storage, start, lanes=None):
    b = qkv.shape[0]
    width = storage.size(1)
    if lanes is None and b != width:
        raise ValueError("完整前向的视角数与缓存不符")
    if lanes is not None and (lanes.shape != (b,) or lanes.dtype != torch.long or
                              lanes.device != qkv.device or not lanes.is_contiguous()):
        raise ValueError("增量视角索引不符")
    if (qkv.shape != (b, 2, 576) or storage.shape != (2, width, 3, 289, 64) or start.shape != (b,)
            or qkv.dtype != torch.float32 or storage.dtype != torch.float32 or start.dtype != torch.long
            or not all(x.is_contiguous() and x.device == qkv.device for x in (qkv, storage, start))):
        raise ValueError("增量注意力的缓存或输入形状不符")
    out = torch.empty((b, 2, 192), device=qkv.device, dtype=qkv.dtype)
    _append_attention[(b * 3,)](qkv, storage, start, out, lanes, width, storage.size(3), 32, num_warps=4)
    return out
