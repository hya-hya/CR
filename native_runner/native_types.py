"""native_types — 原生引擎共享类型与常量（无 socket/协议层）。

原 cr_native_env.py 中被 battle_env / native_overlay / natobs /
user_interface / royaleapi_replay / crx_env 共用的纯数据部分，
抽到本模块后 V4 socket 协议层整体删除。

语义锚定真实 libg.so（16.635 实测定案，见 crx_engine/FINDINGS.md）：
land = cmd.t + LIVE_COMMAND_AGE_TICKS；部署窗沿 FIRST_PLAYABLE_TICK；
pd 打包位 = form[0:4) | deckSlot+1[22:28) | cost[28:32)。
"""
from __future__ import annotations

from dataclasses import dataclass

# ---- 网络默认（socket 协议层已退役；保留仅为 CLI 默认值兼容） ----
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 26789

# ---- 命令生命周期（引擎实测定案） ----
FIRST_PLAYABLE_TICK = 90
LIVE_COMMAND_AGE_TICKS = 20
NATIVE_RENDER_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)

# ---- 实体键/卡描述符 ----
NATIVE_OBJECT_ID_ENTITY_KEY_TAG = -2
MAX_DECK_SLOTS = 8
MIRROR_CARD_GLOBAL_ID = 28_000_006
CARD_FORM_LABELS = ("BasicForm", "EvoForm", "HeroForm", "AutoChessForm", "FormEnd", "FlexSlot")


class RunnerError(RuntimeError):
    """Raised when the native runner rejects a request or is unavailable."""


@dataclass(frozen=True, slots=True)
class NativeCardDescriptorV1:
    """Exact public fields decoded from one native 20-byte card descriptor.

    The probe's native selection builder already validates the descriptor's
    data pointer and encoded deck slot.  This host-side view preserves the
    remaining packed command provenance, most importantly the consumed form.
    """

    packed: int
    deck_slot: int
    cost: int
    form_code: int
    form_name: str


def decode_native_card_parameter(
    card_parameter: object, *, expected_deck_slot: int | None = None, expected_cost: int | None = None
) -> NativeCardDescriptorV1:
    """Decode and fail-close one exact native card-selection packed word.

    Exact-build RE proves form in bits 0..3, deck slot plus one in bits
    22..27, and elixir cost in bits 28..31.  Other packed bits remain opaque
    and are deliberately retained without interpretation.
    """

    if isinstance(card_parameter, bool) or not isinstance(card_parameter, int) or not 0 <= card_parameter <= 0xFFFFFFFF:
        raise ValueError("card_parameter must be a uint32")
    form_code = card_parameter & 0xF
    if form_code >= len(CARD_FORM_LABELS):
        raise ValueError("card_parameter carries an unknown native form code")
    deck_slot = ((card_parameter >> 22) & 0x3F) - 1
    if not 0 <= deck_slot < MAX_DECK_SLOTS:
        raise ValueError("card_parameter carries an invalid native deck slot")
    cost = card_parameter >> 28
    if expected_deck_slot is not None and deck_slot != expected_deck_slot:
        raise ValueError("card_parameter deck slot does not match observation")
    if expected_cost is not None and cost != expected_cost:
        raise ValueError("card_parameter cost does not match observation")
    return NativeCardDescriptorV1(
        packed=card_parameter,
        deck_slot=deck_slot,
        cost=cost,
        form_code=form_code,
        form_name=CARD_FORM_LABELS[form_code],
    )


@dataclass(frozen=True, slots=True)
class HandAction:
    """Play the card currently visible in one native hand slot."""

    owner: int
    hand_index: int
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class AbilityAction:
    """Activate the ready ability of one exact live champion entity.

    The tagged, vector-unique native-object key is accepted here instead of
    the private ``cgid`` process value. Legacy nonnegative raw tuples remain
    accepted for persisted callers. The probe resolves either representation
    against the current bounded object graph and never exposes ``cgid``.
    """

    owner: int
    object_index: int
    secondary_index: int
