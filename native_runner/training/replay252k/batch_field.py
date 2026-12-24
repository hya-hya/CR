"""用已核验的原生内存帧更新双侧局势、三秒历史和可部署区域。"""

import torch
import triton
import triton.language as tl

from .batch_actor import HEADER, INPUT_WORDS, CELLS
from .skills import EXTRA
from .tactics import BOARD


# 整数布局与 batch_host.cpp 的 Source、Unit、Decision 一致。实体按世界存一份。
SOURCE = 60
MAX_UNITS = 256
PACKED = 4 + 4 * (CELLS // 32)
HISTORY = 61


@triton.jit
def _unit_index(world, i):
    # 每层连续存放所有世界的 16 个槽，只上传当前拍用到的层。
    width = tl.num_programs(0) // 2
    return ((i // 16 * width + world) * 16 + i % 16) * 6


@triton.jit
def _aggregate(source, units, force, SKILLS: tl.constexpr):
    lane = tl.program_id(0)
    row = source + lane * 60
    owner = tl.load(row + 54)
    world = tl.load(row + 55)
    n = tl.load(row + 58)
    i = tl.arange(0, 256)
    obj = units + _unit_index(world, i)
    team = tl.load(obj + 3, i < n, -1)
    live = (team == 0) | (team == 1)
    x = tl.load(obj, live, 0)
    y = tl.load(obj + 1, live, 0)
    hp = tl.load(obj + 2, live, 0)
    x = tl.where(owner == 0, 18000 - x, x)
    y = tl.where(owner == 0, 32000 - y, y)
    enemy = (team != owner).to(tl.int32)
    region = enemy * 8 + (x >= 9000).to(tl.int32) * 4 + tl.minimum(tl.maximum(y // 8000, 0), 3)
    result = force + lane * 128
    tl.atomic_add(result + 2 * region, tl.full((256,), 1, tl.int32), mask=live, sem="relaxed")
    tl.atomic_add(result + 2 * region + 1, hp, mask=live, sem="relaxed")
    if SKILLS:
        cell = tl.minimum(tl.maximum(x // 3000, 0), 5) + 6 * tl.minimum(tl.maximum(y // 4000, 0), 7)
        tl.atomic_add(result + 32 + enemy * 48 + cell, hp, mask=live, sem="relaxed")


@triton.jit
def _legal(source, units, masks, shapes, grid, decision, WORDS: tl.constexpr, OUT: tl.constexpr):
    lane = tl.program_id(0)
    slot = tl.program_id(1)
    row = source + lane * 60
    owner = tl.load(row + 54)
    card = tl.load(row + 22 + slot)
    cost = tl.load(row + 4 + slot)
    mana = tl.load(row + 2)
    destroyed = tl.load(row + 57)
    width = tl.load(shapes + 2 * card)
    height = tl.load(shapes + 2 * card + 1)
    i = tl.arange(0, 1024)
    base = ((card * 2 + owner) * 16 + destroyed) * 576
    affordable = (card >= 2) & (cost <= mana)
    allowed = tl.load(masks + base + i, (i < 576) & affordable, 0).to(tl.int32)
    # 偶数边长按原生格线对齐。只有两个轴都严格相交才占用，边界相切仍合法。
    if (width > 0) & affordable:
        world = tl.load(row + 55)
        obstacles = tl.load(row + 59)
        cell = tl.where(owner == 0, 575 - i, i)
        shift = tl.where(owner == 0, 500, -500)
        x = cell % 18 * 1000 + 500 + tl.where(width % 2 == 0, shift, 0)
        y = cell // 18 * 1000 + 500 + tl.where((height > 0) & (height % 2 == 0), shift, 0)
        for j in range(0, obstacles):
            other = units + _unit_index(world, j)
            dx = 2 * tl.abs(x - tl.load(other))
            dy = 2 * tl.abs(y - tl.load(other + 1))
            collision = (dx < 1000 * (width + tl.load(other + 4))) & (dy < 1000 * (height + tl.load(other + 5)))
            allowed = tl.where(collision, 0, allowed)
    tl.store(grid + (lane * WORDS + 20) * 4 + slot * 576 + i, allowed, i < 576)
    dst = decision + lane * OUT
    tl.store(dst + slot, tl.where(tl.max(allowed, 0) > 0, card, 0))
    # 只向归档端回传每格一位。出牌决策使用同一次计算产生的字节掩码。
    bits = allowed.to(tl.int64) << (i % 32)
    packed = tl.sum(tl.reshape(bits, (32, 32)), 1)
    word = tl.arange(0, 32)
    tl.store(dst + 4 + slot * 18 + word, packed.to(tl.int32), word < 18)


@triton.jit
def _publish(source, force, ring, inputs, decision, WORDS: tl.constexpr, OUT: tl.constexpr,
             SKILLS: tl.constexpr):
    lane = tl.program_id(0)
    row = source + lane * 60
    dst = decision + lane * OUT
    actor = inputs + lane * WORDS
    owner = tl.load(row + 54)
    sample = tl.load(row + 56)
    slots = tl.load(dst + tl.arange(0, 4))
    active = (tl.max(slots, 0) > 0) | (tl.load(row + 3) != 0)
    i = tl.arange(0, 32)
    header = tl.load(row + i, i < 20, 0)
    header = tl.where(i == 3, active.to(tl.int32), header)
    header = tl.where((i >= 4) & (i < 8), tl.load(dst + i % 4), header)
    tl.store(actor + i, header, i < 20)
    # 0 方视角交换左右公主塔，王塔保持每组三塔的首位。
    team = tl.where(i % 6 < 3, owner, 1 - owner)
    k = i % 3
    tower = team * 3 + tl.where((owner == 0) & (k != 0), 3 - k, k)
    index = tl.where(i < 6, 20 + i, 26 + tower + tl.where(i >= 12, 6, 0))
    board = tl.load(row + index, i < 18, 0)
    tl.store(actor + 596 + i, board, i < 18)
    tl.store(dst + 76 + i, board, i < 18)
    now = tl.load(force + lane * 128 + i)
    history = ring + lane * 61 * 32
    # 首个策略窗口为第 130 拍。未满三秒时固定取首个窗口，首拍直接用当前值。
    past = tl.load(history + (tl.maximum(0, sample - 60) % 61) * 32 + i)
    past = tl.where(sample == 0, now, past)
    tl.store(history + (sample % 61) * 32 + i, now)
    tl.store(actor + 614 + i, now)
    tl.store(actor + 646 + i, past)
    tl.store(dst + 94 + i, now)
    tl.store(dst + 126 + i, past)
    if SKILLS:
        j = tl.arange(0, 128)
        extra = tl.load(row + 38 + j, j < 16, 0)
        rotate = (owner == 0) & (tl.load(row + 50) > 0)
        extra = tl.where(rotate & (j == 9), 18000 - extra, extra)
        extra = tl.where(rotate & (j == 10), 32000 - extra, extra)
        spatial = tl.load(force + lane * 128 + 16 + j, (j >= 16) & (j < 112), 0)
        extra = tl.where(j < 16, extra, spatial)
        tl.store(actor + 678 + j, extra, j < 112)
        tl.store(dst + 158 + j, extra, j < 112)


class Battlefield:
    """每批新建，按固定视角持有历史。原生端只写入当前拍已读到的字段。"""

    def __init__(self, actor, specs, masks):
        width = actor.width
        self.skills = actor.skills
        extra = EXTRA if self.skills else 0
        if (HEADER, CELLS, INPUT_WORDS, BOARD, EXTRA) != (20, 576, 678, 82, 112):
            raise ValueError("策略与设备局面布局不匹配")
        self.words = INPUT_WORDS + extra
        self.out = PACKED + BOARD + extra
        self.lanes = 2 * width
        self.inputs = actor.device
        device = self.inputs.device
        if (not self.inputs.is_cuda or self.inputs.dtype != torch.int32 or not self.inputs.is_contiguous()
                or self.inputs.shape != (self.lanes, self.words) or masks.shape != (124, 2, 16, CELLS)):
            raise ValueError("原生局面更新需要完整的 CUDA 策略输入和合法格表")
        shapes = torch.zeros((124, 2), dtype=torch.int32)
        for _, card, w, h in specs:
            shapes[card, 0], shapes[card, 1] = w, h
        self.shapes = shapes.to(device)
        self.masks = torch.as_tensor(masks, dtype=torch.uint8, device=device).contiguous()
        self.host = torch.zeros((self.lanes, SOURCE), dtype=torch.int32, pin_memory=True)
        self.objects = torch.zeros((MAX_UNITS // 16, width, 16, 6), dtype=torch.int32, pin_memory=True)
        self.result = torch.empty((self.lanes, self.out), dtype=torch.int32, pin_memory=True)
        self.buffers = self.host.numpy(), self.objects.numpy(), self.result.numpy()
        self.headers = self.buffers[0][:, :2]
        self.source = torch.empty_like(self.host, device=device)
        self.units = torch.empty_like(self.objects, device=device)
        self.decisions = torch.empty_like(self.result, device=device)
        self.force = torch.empty((self.lanes, 128), dtype=torch.int32, device=device)
        self.ring = torch.zeros((self.lanes, HISTORY, 32), dtype=torch.int32, device=device)

    @torch.no_grad()
    def update(self):
        with torch.cuda.device(self.inputs.device):
            self.source.copy_(self.host, non_blocking=True)
            layers = (int(self.buffers[0][:, 58].max()) + 15) // 16
            if layers:
                self.units[:layers].copy_(self.objects[:layers], non_blocking=True)
            self.force.zero_()
            _aggregate[(self.lanes,)](self.source, self.units, self.force, self.skills)
            _legal[(self.lanes, 4)](self.source, self.units, self.masks, self.shapes,
                                     self.inputs.view(torch.uint8), self.decisions, self.words, self.out)
            _publish[(self.lanes,)](self.source, self.force, self.ring, self.inputs, self.decisions,
                                    self.words, self.out, self.skills, num_warps=1)
            self.result.copy_(self.decisions, non_blocking=True)
