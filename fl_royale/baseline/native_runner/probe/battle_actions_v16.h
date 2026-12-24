#pragma once

struct PlayerStateView {
  void *player = nullptr;
  void *identity = nullptr;
  void *deck = nullptr;
  std::uint32_t account_id_high = 0;
  std::uint32_t account_id_low = 0;
  std::int32_t elixir_raw = 0;
  std::int32_t crowns_raw = 0;
  NativeVectorView deck_slots;
  NativeVectorView hand;
  NativeVectorView cycle;
};

struct CardStateView {
  std::int32_t deck_slot = -1;
  void *battle_deck_slot = nullptr;
  void *card_data = nullptr;
  std::int32_t card_id = 0;
  std::int32_t command_card_id = 0;
  std::uint32_t card_parameter = 0;
  std::int32_t cost = -1;
  bool selection_valid = false;
};

struct BattleResultView {
  bool finalized = false;
  std::int32_t world_result_raw = -1;
  std::int32_t crowns_raw[kPlayerCount] = {};
};

bool read_hitpoints_and_shield(const void *obj, std::int32_t *hp, std::int32_t *max_hp,
                               bool *has_shield, std::int32_t *shield, std::int32_t *max_shield, Readable readable = current_readable()) {
  if (!obj || !hp || !max_hp) return false;
  if (has_shield) *has_shield = false;
  auto **comps = read_field<void **>(obj, 0x18);
  const std::int32_t cap = read_field<std::int32_t>(obj, 0x20);
  const std::int32_t cnt = read_field<std::int32_t>(obj, 0x24);
  if (cnt <= 2 || cap < cnt || cap > kMaxObjectComponents || !readable(comps, 3 * sizeof(void *))) {
    return false;
  }
  void *c2 = comps[2];
  if (!readable(c2, 0x30) || read_field<const void *>(c2, 0x08) != obj) return false;
  *hp = read_field<std::int32_t>(c2, 0x10);
  *max_hp = read_field<std::int32_t>(c2, 0x14);
  if (has_shield && shield && max_shield) {
    const std::int32_t sh = read_field<std::int32_t>(c2, 0x28);
    const std::int32_t msh = read_field<std::int32_t>(c2, 0x2c);
    if (msh > 0 && sh >= 0 && sh <= msh) {
      *has_shield = true;
      *shield = sh;
      *max_shield = msh;
    }
  }
  return *max_hp >= 0;
}

bool read_player_state(void *world, std::int32_t owner, PlayerStateView *out, Readable readable = current_readable()) {
  if (!world || !out || owner < 0 || owner >= kPlayerCount || !readable(world, 0x100)) return false;
  out->player = read_field<void *>(world, 0xe0 + static_cast<std::size_t>(owner) * 8);
  out->identity = read_field<void *>(world, 0x30 + static_cast<std::size_t>(owner) * 8);
  out->deck = read_field<void *>(world, 0x88 + static_cast<std::size_t>(owner) * 8);
  if (!readable(out->player, 0x300) || !readable(out->identity, 8) ||
      !readable(out->deck, 0x30)) {
    return false;
  }
  out->account_id_high = read_field<std::uint32_t>(out->identity, 0x00);
  out->account_id_low = read_field<std::uint32_t>(out->identity, 0x04);
  out->elixir_raw = read_field<std::int32_t>(out->player, 0x2f8);
  out->crowns_raw = 0;
  // 16.635.1 实锤（0x01094d2c / crx_engine/env.py）：hand=+0x210, cycle=+0x220
  return read_native_vector(out->deck, 0x20, kMaxDeckCards, &out->deck_slots, readable) &&
         read_native_vector(out->player, 0x210, kMaxHandCards, &out->hand, readable) &&
         read_native_vector(out->player, 0x220, kMaxCycleCards, &out->cycle, readable);
}

static bool build_card_selection(const PlayerStateView &player, CardStateView &card, Readable readable) {
  if (!g_card_selection_build) return false;
  NativeCardSelection sel{};
  cr_call_card_selection_build(card.battle_deck_slot, player.player, 0, &sel, g_card_selection_build);
  const std::int32_t encoded_slot = static_cast<std::int32_t>((sel.packed >> 22) & 0x3fu) - 1;
  if (sel.card_data != card.card_data || encoded_slot != card.deck_slot) return false;
  const std::int32_t form_code = static_cast<std::int32_t>(sel.packed & 0x0fu);
  if (form_code == 0 && sel.secondary_data && readable(sel.secondary_data, 0x44)) {
    const std::int32_t sec_id = read_field<std::int32_t>(sel.secondary_data, 0x40);
    if (sec_id > 0) card.command_card_id = sec_id;
  }
  card.card_parameter = sel.packed;
  card.cost = static_cast<std::int32_t>(sel.packed >> 28);
  card.selection_valid = true;
  return true;
}

bool read_card_state(const PlayerStateView &player, std::int32_t deck_slot, bool build_selection, CardStateView *out, Readable readable = current_readable()) {
  if (!out || deck_slot < 0 || deck_slot >= player.deck_slots.count || !player.deck_slots.data) return false;
  auto **slots = static_cast<void **>(player.deck_slots.data);
  if (!readable(slots + deck_slot, sizeof(void *))) return false;
  void *slot_obj = slots[deck_slot];
  if (!readable(slot_obj, 0x20)) return false;
  void *card_data = read_field<void *>(slot_obj, 0x10);
  if (!readable(card_data, 0x44)) return false;
  out->deck_slot = deck_slot;
  out->battle_deck_slot = slot_obj;
  out->card_data = card_data;
  out->card_id = read_field<std::int32_t>(card_data, 0x40);
  out->command_card_id = out->card_id;
  out->selection_valid = false;
  return !build_selection || build_card_selection(player, *out, readable);
}

bool inject_logic_command(void *manager, const char *cmd_json) {
  if (!manager || !cmd_json || !g_cmd_parse || !g_cmd_append) return false;
  void *queue = read_field<void *>(manager, 0x38);
  void *cmd_ctx = read_field<void *>(manager, kManagerCommandContextOffset);
  if (!queue || !cmd_ctx) return false;
  void *jobj = parse_json_text(cmd_json);
  if (!jobj) {
    LOGE("命令 JSON 解析失败");
    return false;
  }
  void *cmd = nullptr;
  cr_call_logic_command_parse(jobj, cmd_ctx, &cmd, g_cmd_parse);
  release_json_object(jobj);
  if (!cmd) {
    LOGE("LogicCommandParse 拒绝命令 json=%s", cmd_json);
    return false;
  }
  g_cmd_append(queue, &cmd);
  return true;
}

bool find_champion_oid_for_owner(void *manager, int owner, int obj_idx, int sec_idx, std::uint32_t *oid_out) {
  void *world = read_field<void *>(manager, 0xa8);
  void *p0 = process_range_is_readable(world, 0xf0) ? read_field<void *>(world, 0xe0) : nullptr;
  void *om = process_range_is_readable(p0, 0x18) ? read_field<void *>(p0, 0x10) : nullptr;
  NativeVectorView objs;
  if (!read_native_vector(om, 0x08, 100000, &objs)) return false;
  auto **items = static_cast<void **>(objs.data);
  for (int i = 0; i < objs.count; ++i) {
    void *o = items[i];
    if (!process_range_is_readable(o, 0xb0)) continue;
    if (read_field<int>(o, 0x78) != owner) continue;
    // FAIR 用 (owner,-2,nativeObjectId) 标识实体，旧调用方仍可传两级索引。
    if (obj_idx == -2 ? read_field<std::uint32_t>(o, 0x08) == static_cast<std::uint32_t>(sec_idx)
                      : (obj_idx >= 0 && read_field<int>(o, 0x94) == obj_idx && read_field<int>(o, 0x98) == sec_idx)) {
      *oid_out = read_field<std::uint32_t>(o, 0x08);
      return *oid_out != 0;
    }
  }
  return false;
}

std::string submit_local_command(void *manager, int tick, const LocalCommand &req, bool active) {
  char receipt[512]{}, cmd_json[512]{};
  const int due = std::max(req.due, tick + 1);
  bool ok = active && !req.cancelled.load() &&
            req.observed >= 0 && req.observed <= tick && tick - req.observed <= 40 && due <= tick + 40;
  if (ok && !req.ability) {
    PlayerStateView ps;
    CardStateView card;
    void *world = read_field<void *>(manager, 0xa8);
    ok = read_player_state(world, req.owner, &ps) && req.hand >= 0 && req.hand < ps.hand.count;
    if (ok) {
      const int deck_slot = static_cast<const std::int32_t *>(ps.hand.data)[req.hand];
      ok = read_card_state(ps, deck_slot, true, &card) && card.selection_valid &&
           card.card_id == req.expected_card;
    }
    if (ok) {
      const int form_code = static_cast<int>(card.card_parameter & 0x0fu);
      const char *form_label = form_code == 1 ? "evolved" : (form_code == 2 ? "hero" : "normal");
      // 16.635.1 ct=153 线格式：t=due-20-1, t2=due-1（与引擎 exec 在 t2+1、land=t+20 严格对齐）
      const int cmd_t = due - kLiveCommandAgeTicks - 1;
      const int cmd_t2 = due - 1;
      std::snprintf(cmd_json, sizeof(cmd_json),
                    "{\"ct\":153,\"c\":{\"t\":%d,\"t2\":%d,\"idHi\":%u,\"idLo\":%u,"
                    "\"px\":%d,\"py\":%d,\"sid\":-1,\"sel\":{\"os\":%d,\"pd\":%u}}}",
                    cmd_t, cmd_t2, ps.account_id_high, ps.account_id_low, req.x, req.y, card.command_card_id,
                    card.card_parameter);
      ok = inject_logic_command(manager, cmd_json);
      if (ok) {
        std::snprintf(receipt, sizeof(receipt),
                      "{\"ok\":true,\"async\":true,\"executeTick\":%d,\"queuedTick\":%d,\"cardId\":%d,"
                      "\"commandCardId\":%d,\"cardParameter\":%u,\"deckSlot\":%d,\"cost\":%d,"
                      "\"formCode\":%d,\"formName\":\"%s\"}",
                      due, tick, card.card_id, card.command_card_id, card.card_parameter, card.deck_slot, card.cost,
                      form_code, form_label);
      }
    }
  } else if (ok && req.ability) {
    PlayerStateView ps;
    std::uint32_t hero_oid = 0;
    void *world = read_field<void *>(manager, 0xa8);
    ok = read_player_state(world, req.owner, &ps) &&
         find_champion_oid_for_owner(manager, req.owner, req.object_index, req.secondary_index, &hero_oid);
    if (ok) {
      const int cmd_t = std::max(0, due - 2);
      std::snprintf(cmd_json, sizeof(cmd_json),
                    "{\"ct\":189,\"c\":{\"t\":%d,\"t2\":%d,\"idHi\":%u,\"idLo\":%u,\"cgid\":%u}}", cmd_t, cmd_t + 1,
                    ps.account_id_high, ps.account_id_low, hero_oid);
      ok = inject_logic_command(manager, cmd_json);
      if (ok) {
        std::snprintf(receipt, sizeof(receipt),
                      "{\"ok\":true,\"async\":true,\"executeTick\":%d,\"queuedTick\":%d}", due, tick);
      }
    }
  }
  if (!ok) {
    std::snprintf(receipt, sizeof(receipt), "{\"ok\":false,\"error\":\"native action rejected\",\"tick\":%d}", tick);
  }
  return receipt;
}
