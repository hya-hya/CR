"""16.635.1 离线收藏增量。保留训练词表的编号及原模型权重。"""
from dataclasses import replace
from functools import lru_cache

if __package__:
    # 宿主与打包阶段使用同一份底包收藏生成器。
    from fl_royale.tools.local_collection import collection
    _, CARDS, _ = collection(True)
else:
    from local_cards import CARDS
from native_runner.battle_env import BattleEnvV1, BattleEnvError
from native_runner.contracts import AbilitySpecV1, CardSpecV1, EvolutionSpecV1, TargetSchemaV1, TargetKind
from native_runner.training.v4.catalog import UNKNOWN_CARD_VOCAB_ID
from native_runner.training.v4.factory import (
    _public_tracker_v4, deck_roles_from_form_availability, production_semantic_bundle,
)
from native_runner.training.v4.tensorizer import UniversalObservationTensorizerV4

MINION_GIANT = 26000107
WIZARDS = {26000023: ("IceWizardHero_ability", 0), 26000042: ("ElectroWizardHero_Ability", 450)}
ELECTRO_GIANT = 26000085


class LocalVocabulary:
    """唯一新增卡使用模型的未知牌向量。解码时仍核对原生手牌和费用。"""
    def __init__(self, base, scope):
        self.base = base
        self.raw_card_ids = scope
        self.vocab_size = base.vocab_size

    def vocab_id(self, card_id):
        return self.base.vocab_id(card_id)

    def require_vocab_id(self, card_id, *, context):
        if card_id == MINION_GIANT:
            return UNKNOWN_CARD_VOCAB_ID
        return self.base.require_vocab_id(card_id, context=context)

    def raw_card_id(self, vocab_id):
        if vocab_id == UNKNOWN_CARD_VOCAB_ID:
            return MINION_GIANT
        return self.base.raw_card_id(vocab_id)


@lru_cache(maxsize=1)
def local_bundle():
    base = production_semantic_bundle()
    cards, abilities = dict(base.card_specs), dict(base.ability_specs)
    # 底包 characters/minion_giant.toml、hero_form/*_wizard_hero.toml 和 spells_evolved.csv。
    cards[MINION_GIANT] = CardSpecV1(
        card_id=MINION_GIANT, name="MinionGiant", kind="troop", elixir_cost=4,
        hitpoints=710, hit_speed_ms=1700, range_tiles=4, deploy_time_ms=1000, count=1,
        target_schema=TargetSchemaV1((TargetKind.GRID,), placement_mask_key="own_deployment_zone"),
        categorical_features={"rarity": "Rare"})
    for cid, (name, cast) in WIZARDS.items():
        abilities[name] = AbilitySpecV1(ability_id=name, source_card_id=cid, elixir_cost=2,
                                        cast_time_ms=cast, charges=1)
        cards[cid] = replace(cards[cid], ability_ids=(name,))
    cards[ELECTRO_GIANT] = replace(cards[ELECTRO_GIANT], evolution=EvolutionSpecV1(
        base_form_id="ElectroGiant", evolution_form_id="ElectroGiant_EV1", cycle_required=1))
    if set(cards) != set(CARDS) or set(cards) - set(base.card_specs) != {MINION_GIANT}:
        raise ValueError("端上收藏与模型词表差异不符合当前底包")
    scope = tuple(sorted(cards))
    return replace(base, card_specs=cards, ability_specs=abilities,
                   card_catalog=LocalVocabulary(base.card_catalog, scope),
                   ability_catalog=replace(base.ability_catalog, card_scope=scope),
                   entity_archetype_catalog=replace(base.entity_archetype_catalog, card_scope=scope),
                   effect_catalog=replace(base.effect_catalog, card_scope=scope))


class LocalBattleEnv(BattleEnvV1):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bundle = local_bundle()
        self.card_specs.update(bundle.card_specs)
        self.ability_specs.update(bundle.ability_specs)
        self._policy_form_masks = {cid: row["forms"] for cid, row in CARDS.items()}
        self._explicit_hero_form_base_ids = self._explicit_hero_form_base_ids.union(WIZARDS)

    def _validate_match_decks(self, match):
        for deck, forms in ((match.deck0, match.deck0_form_availability),
                            (match.deck1, match.deck1_form_availability)):
            for i, (cid, form) in enumerate(zip(deck, forms, strict=True)):
                allowed = (1, 2, 3, 0, 0, 0, 0, 0)[i]
                if cid not in CARDS or form not in (0, 1, 2) or form & ~(allowed & CARDS[cid]["forms"]):
                    raise BattleEnvError(f"当前底包不支持该卡或槽位形态 {cid}/{i}/{form}")


def local_tensorizer(episode, actor):
    bundle = local_bundle()
    decks = (episode.deck0, episode.deck1)
    roles = tuple(deck_roles_from_form_availability(deck, episode.tags[f"deck{i}_form_availability"])
                  for i, deck in enumerate(decks))
    return UniversalObservationTensorizerV4(
        actor_owner=actor, card_catalog=bundle.card_catalog, ability_catalog=bundle.ability_catalog,
        entity_archetype_catalog=bundle.entity_archetype_catalog, effect_catalog=bundle.effect_catalog,
        card_specs=bundle.card_specs, deck=decks[actor], tracker=_public_tracker_v4(bundle, decks, roles),
        deck_roles=roles[actor], reject_unknown_public_semantics=True)
