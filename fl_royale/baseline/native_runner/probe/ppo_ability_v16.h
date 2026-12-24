#pragma once
#include "ppo_packets_v16.h"

// 本地训练局的技能只认玩家根节点下的控制器。缺席、冷却和不可读分别保留，不按出牌时间推算。
bool training_abilities(JsonWriter &json, const PlayerStateView &player, int owner, const NativeVectorView &objects,
                        fl16_batch::Skill *skill = nullptr, Readable readable = current_readable()) {
  if (!readable(player.player, 0x3b0)) return false;
  auto **items = static_cast<void **>(objects.data);
  if (!skill && !json.append("[")) return false;
  for (int i = 0; i < 2; ++i) {
    auto *controller = read_field<void *>(player.player, 0x3a0 + i * sizeof(void *));
    if (!controller) continue;
    if (!readable(controller, 0xa8) || read_field<void *>(controller, 0x20) != player.player) {
      return false;
    }
    auto *selected = read_field<void *>(controller, 0x90);
    const int state = read_field<int>(controller, 0x98);
    auto *vector = read_field<void *>(controller, 0xa0);
    NativeVectorView members{};
    if (!read_native_vector(vector, 0, kMaxObservedObjects, &members, readable) ||
        (members.count && !readable(members.data, members.count * sizeof(void *)))) return false;
    if (!members.count && (state == 1 || (!selected && state == 0))) continue;
    if (!selected) return false;
    auto *action = read_field<void *>(controller, 0x18);
    if (!readable(action, 0x44) || !readable(selected, 0x718)) return false;
    auto *ability = read_field<void *>(selected, 0x710);
    char name[129]{};
    std::size_t size = 0;
    if (!readable(ability, 0xb8) ||
        !read_bounded_libg_string_utf8(static_cast<const std::uint8_t *>(ability) + 0x28, name, sizeof(name), &size, readable) ||
        size == 0 || std::strlen(name) != size) {
      return false;
    }
    const auto action_id = read_field<std::uint32_t>(action, 0x40);
    const auto character_id = read_field<std::uint32_t>(selected, 0x40);
    const int remaining = read_field<int>(controller, 0x78);
    const int cooldown = read_field<int>(controller, 0x7c);
    const int charges = read_field<int>(controller, 0x80);
    // 16.635.1 此处是施法费用。次数上限交由 Python 按技能名称、费用和冷却绑定冻结卡表。
    const int cost = read_field<int>(ability, 0xb4);
    if (!action_id || !character_id || state < 0 || state > 14 || remaining < 0 || remaining > cooldown ||
        cost < 0 || cost > 10 || charges < -1) return false;
    if (skill) {
      if (skill->slot || members.count > 4 || std::strcmp(name, "Musketeer_hero_Ability")) return false;
      *skill = {i + 1, state, charges, remaining, cooldown, cost, members.count, action_id, character_id, {}};
    }
    // 二进制批次只消费结构体，仍执行下方相同的成员、身份和归属验证。
    if (!skill) {
      json.object_element();
      json.field("controllerSlot", i + 1);
      json.field("actionDataGlobalId", action_id);
      json.field("actionDataName", static_cast<const char *>(name));
      json.field("selectedCharacterDataGlobalId", character_id);
      json.field("remainingCooldownMs", remaining);
      json.field("configuredCooldownMs", cooldown);
      json.field("remainingChargesRaw", charges);
      json.field("elixirCost", cost);
      json.field("buttonState", state);
      json.begin_array("championObjectIds");
    }
    for (int j = 0; j < members.count; ++j) {
      auto *member = static_cast<void **>(members.data)[j];
      if (!readable(member, 0xb0) || read_field<void *>(member, 0x48) != selected ||
          read_field<int>(member, 0x78) != owner || read_field<int>(member, 0xac) <= 0 ||
          std::count(items, items + objects.count, member) != 1) return false;
      const auto oid = read_field<std::uint32_t>(member, 0x08);
      if (!oid || (!skill && !json.element(oid))) return false;
      if (skill) skill->members[j] = oid;
    }
    if (!skill) {
      json.end_array();
      json.end_object();
    }
  }
  return skill || json.end_array();
}
