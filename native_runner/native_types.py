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
from typing import Any, Mapping

# ---- 网络默认（socket 协议层已退役；保留仅为 CLI 默认值兼容） ----
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 26789

# ---- 命令生命周期（引擎实测定案） ----
FIRST_PLAYABLE_TICK = 90
LIVE_COMMAND_AGE_TICKS = 20
LIVE_TOUCH_MAX_FUTURE_TICKS = 100
LIVE_TOUCH_MAX_STALE_TICKS = 20
LIVE_TOUCH_RETRY_LEAD_TICKS = 10
COMMAND_CONSUMPTION_STEPS = LIVE_COMMAND_AGE_TICKS + 1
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


def _decode_observed_hand_card(card: Mapping[str, Any]) -> NativeCardDescriptorV1:
    try:
        deck_slot = _response_int(
            card.get("deckSlot"), "selected native hand deckSlot", minimum=0, maximum=MAX_DECK_SLOTS - 1
        )
        cost = _response_int(card.get("cost"), "selected native hand cost", minimum=0, maximum=15)
        return decode_native_card_parameter(card.get("cardParameter"), expected_deck_slot=deck_slot, expected_cost=cost)
    except ValueError as error:
        raise RunnerError("selected native hand card descriptor failed exact packed validation") from error


def _observed_command_card_id(card: Mapping[str, Any]) -> int:
    """Return the exact card ID carried in a native deploy command.

    Ordinary selections use their visible deck card ID. Mirror keeps the
    visible/root card as Mirror while the native selection's secondary data
    supplies the effective card expected in the command ``os`` field.
    """

    value = card.get("commandCardId", card.get("cardId"))
    return _response_int(value, "selected native hand commandCardId", minimum=1, maximum=0xFFFFFFFF)


def _response_int(value: object, label: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RunnerError(f"invalid {label} in native runner response")
    if minimum is not None and value < minimum:
        raise RunnerError(f"invalid {label} in native runner response")
    if maximum is not None and value > maximum:
        raise RunnerError(f"invalid {label} in native runner response")
    return value


def _response_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise RunnerError(f"invalid {label} in native runner response")
    return value


def _response_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RunnerError(f"invalid {label} in native runner response")
    return value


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
