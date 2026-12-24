#pragma once

// 单局和并发离线策略共用同一份完整内存观测。
bool read_battle_result(void *world, BattleResultView *out, Readable readable = current_readable()) {
  if (!world || !out || !readable(world, 0x1f0)) return false;
  void *p0 = read_field<void *>(world, 0xe0);
  void *p1 = read_field<void *>(world, 0xe8);
  if (!readable(p0, 0x18) || !p1) return false;
  void *om = read_field<void *>(p0, 0x10);
  NativeVectorView objs;
  if (!read_native_vector(om, 0x08, 100000, &objs, readable)) return false;

  constexpr std::int32_t kKingX = 9000, kLeftX = 3500, kRightX = 14500;
  constexpr std::int32_t kKingY[2] = {3000, 29000};
  constexpr std::int32_t kPrincY[2] = {6500, 25500};
  bool king_alive[2]{}, left_alive[2]{}, right_alive[2]{};
  int recognized = 0;
  auto **items = static_cast<void **>(objs.data);
  for (int i = 0; i < objs.count; ++i) {
    void *o = items[i];
    if (!readable(o, 0xb0) || read_field<std::int32_t>(o, 0xac) != -1) continue;
    const int owner = read_field<std::int32_t>(o, 0x78);
    if (owner < 0 || owner >= 2) continue;
    const int x = read_field<std::int32_t>(o, 0x7c);
    const int y = read_field<std::int32_t>(o, 0x80);
    std::int32_t hp = 0, max_hp = 0;
    if (!read_hitpoints_and_shield(o, &hp, &max_hp, nullptr, nullptr, nullptr, readable)) continue;
    bool *flag = nullptr;
    if (x == kKingX && y == kKingY[owner]) flag = &king_alive[owner];
    else if (x == kLeftX && y == kPrincY[owner]) flag = &left_alive[owner];
    else if (x == kRightX && y == kPrincY[owner]) flag = &right_alive[owner];
    if (flag) {
      ++recognized;
      *flag = (hp > 0);
    }
  }
  if (recognized == 0) return false;
  out->finalized = read_field<std::uint8_t>(world, 0x1e0) != 0;
  out->world_result_raw = read_field<std::int32_t>(world, 0x1b8);
  for (int o = 0; o < 2; ++o) {
    const int opp = 1 - o;
    out->crowns_raw[o] = !king_alive[opp] ? 3 : (static_cast<int>(!left_alive[opp]) + static_cast<int>(!right_alive[opp]));
  }
  return true;
}

bool build_ordinary_frame_json(void *manager, std::uint64_t generation, std::int32_t tick,
                               char *buf, std::size_t cap, std::size_t *length = nullptr, int *entity_count = nullptr) {
  const auto readable = current_readable();
  if (!manager || !buf || cap < 4096) return false;
  void *world = read_field<void *>(manager, 0xa8);
  void *p0 = readable(world, 0xf0) ? read_field<void *>(world, 0xe0) : nullptr;
  void *om = readable(p0, 0x18) ? read_field<void *>(p0, 0x10) : nullptr;
  NativeVectorView obj_vec;
  if (!read_native_vector(om, 0x08, 100000, &obj_vec, readable)) return false;

  BattleResultView result;
  if (!read_battle_result(world, &result, readable)) return false;

  void *queue = read_field<void *>(manager, 0x38);
  const int queued = readable(queue, 0x18) ? read_field<int>(queue, 0x14) : -1;
  const std::string_view finalized = result.finalized ? "true" : "false";
  const bool has_winner = result.finalized && (result.world_result_raw == 0 || result.world_result_raw == 1);

  std::size_t used = 0;
  JsonWriter json(buf, cap, used);
  // 外层包：不附带 rich，使端上 mobile_fair.py 自动走本仓自训模型一致的 rich_synth 路径
  if (!json.append_parts("{\"ok\":true,\"schema\":\"native-normal-tick-capture.v1\",\"atomic\":true,"
                         "\"source\":\"normal-player-v16\",\"maxObjects\":", kMaxObservedObjects,
                         ",\"generation\":", generation, ",\"tick\":", tick,
                         ",\"ordinary\":{\"ok\":true,\"generation\":", generation, ",\"stateEpoch\":", generation,
                         ",\"tick\":", tick, ",\"steps\":", tick, ",\"ended\":", finalized,
                         ",\"finalized\":", finalized, ",\"worldResult\":") ||
      !(result.finalized ? json.append_parts(result.world_result_raw) : json.append_parts("null")) ||
      !json.append_parts(",\"worldResultRaw\":", result.world_result_raw, ",\"winner\":") ||
      !(has_winner ? json.append_parts(result.world_result_raw) : json.append_parts("null")) ||
      !json.append_parts(",\"crownsRaw\":[", result.crowns_raw[0], ",", result.crowns_raw[1],
                         "],\"snapshotHandles\":0,\"count\":", obj_vec.count,
                         ",\"queuedCommands\":", queued, ",\"players\":[")) {
    return false;
  }

  for (int owner = 0; owner < kPlayerCount; ++owner) {
    PlayerStateView ps;
    if (!read_player_state(world, owner, &ps, readable)) return false;
    ps.crowns_raw = result.crowns_raw[owner];
    const std::uint64_t acct = (static_cast<std::uint64_t>(ps.account_id_high) << 32) | ps.account_id_low;
    const auto raw = static_cast<std::int64_t>(ps.elixir_raw);
    const auto amount = raw < 0 ? -raw : raw;
    const auto fraction = amount % 10000;
    const char decimals[] = {'.', static_cast<char>('0' + fraction / 1000),
                             static_cast<char>('0' + fraction / 100 % 10),
                             static_cast<char>('0' + fraction / 10 % 10),
                             static_cast<char>('0' + fraction % 10)};
    if (!json.object_element() ||
        !json.append_parts("\"owner\":", owner, ",\"accountId\":", acct, ",\"accountIdHigh\":", ps.account_id_high,
                           ",\"accountIdLow\":", ps.account_id_low, ",\"elixirRaw\":", ps.elixir_raw,
                           ",\"elixir\":", std::string_view(raw < 0 ? "-" : ""), amount / 10000,
                           std::string_view(decimals, sizeof(decimals)), ",\"crownsRaw\":", ps.crowns_raw,
                           ",\"hand\":[")) {
      return false;
    }

    // 同一原子帧内，手牌、轮转、下一张和全卡组共用卡槽内存证据。
    CardStateView selected[kMaxDeckCards]{};
    bool read_slot[kMaxDeckCards]{};
    bool read_selection[kMaxDeckCards]{};
    auto read_deck_card = [&](int slot, bool selection) {
      if (slot < 0 || slot >= ps.deck_slots.count) return false;
      auto &card = selected[slot];
      if (!read_slot[slot]) {
        if (!read_card_state(ps, slot, false, &card, readable)) return false;
        read_slot[slot] = true;
      }
      if (selection && !read_selection[slot]) {
        build_card_selection(ps, card, readable);
        read_selection[slot] = true;
      }
      return true;
    };
    const auto *hand_slots = static_cast<const std::int32_t *>(ps.hand.data);
    for (int hi = 0; hi < ps.hand.count; ++hi) {
      if (hand_slots[hi] < 0) continue;
      if (!read_deck_card(hand_slots[hi], true)) return false;
      const auto &card = selected[hand_slots[hi]];
      if (!json.object_element() ||
          !json.append_parts("\"handIndex\":", hi, ",\"deckSlot\":", card.deck_slot, ",\"cardId\":", card.card_id))
        return false;
      if (card.selection_valid) {
        if (!json.append_parts(",\"commandCardId\":", card.command_card_id, ",\"cardParameter\":", card.card_parameter,
                               ",\"cost\":", card.cost, "}")) return false;
      } else if (!json.append_parts(",\"cardParameter\":null,\"cost\":null}")) return false;
    }

    if (!json.append_parts("],\"cycle\":[")) return false;
    const auto *cycle_slots = static_cast<const std::int32_t *>(ps.cycle.data);
    for (int ci = 0; ci < ps.cycle.count; ++ci) {
      if (!read_deck_card(cycle_slots[ci], false)) return false;
      const auto &card = selected[cycle_slots[ci]];
      if (!json.object_element() ||
          !json.append_parts("\"cycleIndex\":", ci, ",\"deckSlot\":", card.deck_slot, ",\"cardId\":", card.card_id, "}"))
        return false;
    }

    if (!json.append_parts("],\"nextCard\":")) return false;
    if (ps.cycle.count == 0) {
      if (!json.append_parts("null")) return false;
    } else {
      const auto &nc = selected[cycle_slots[0]];
      if (!json.append_parts("{\"deckSlot\":", nc.deck_slot, ",\"cardId\":", nc.card_id, "}")) return false;
    }

    if (!json.append_parts(",\"deck\":[")) return false;
    for (int ds = 0; ds < ps.deck_slots.count; ++ds) {
      if (!read_deck_card(ds, true)) return false;
      const auto &card = selected[ds];
      if (!json.object_element() ||
          !json.append_parts("\"deckSlot\":", card.deck_slot, ",\"cardId\":", card.card_id,
                             ",\"commandCardId\":", card.command_card_id, ",\"cardParameter\":", card.card_parameter,
                             ",\"cost\":", card.selection_valid ? card.cost : 0,
                             ",\"levelIndex\":", read_field<int>(card.battle_deck_slot, 0x18), "}")) return false;
    }
    if (!json.end_array()) return false;
    // 单局和批量使用相同的原生控制器证据；手机端只读取 AI 自己的技能。
#if defined(FIRSTLIGHT_PPO)
    if (manager == g_training_manager) {
#else
    if (owner == 1) {
#endif
      char abilities[4096]{};
      std::size_t length = 0;
      JsonWriter writer(abilities, sizeof(abilities), length);
      const bool valid = training_abilities(writer, ps, owner, obj_vec, nullptr, readable);
      if (!json.raw("abilityRuntime", valid ? abilities : "null")) return false;
    }
    if (!json.end_object()) return false;
  }

  if (!json.append_parts("],\"objects\":[")) return false;
  auto **objects = static_cast<void **>(obj_vec.data);
  const int limit = std::min(obj_vec.count, kMaxObservedObjects);
  bool truncated = obj_vec.count > kMaxObservedObjects;
  int returned = 0;
  for (int i = 0; i < limit; ++i) {
    void *obj = objects[i];
    if (obj && !readable(obj, 0xb0)) return false;
    const std::uint32_t oid = obj ? read_field<std::uint32_t>(obj, 0x08) : 0;
    const auto start = used;
    if (!json.object_element() || !json.append_parts("\"slot\":", i)) return false;
    if (!oid) {
      if (!json.append_parts(",\"null\":true}")) return false;
      ++returned;
      continue;
    }
    const std::int32_t owner = read_field<std::int32_t>(obj, 0x78);
    const std::int32_t x = read_field<std::int32_t>(obj, 0x7c);
    const std::int32_t y = read_field<std::int32_t>(obj, 0x80);
    const std::int32_t tx = read_field<std::int32_t>(obj, 0x84);
    const std::int32_t ty = read_field<std::int32_t>(obj, 0x88);
    const std::int32_t obj_idx = read_field<std::int32_t>(obj, 0x94);
    const std::int32_t sec_idx = read_field<std::int32_t>(obj, 0x98);
    const std::int32_t card_id = read_field<std::int32_t>(obj, 0xac);
    std::uint32_t data_gid = 0;
    void *logic_data = read_field<void *>(obj, 0x48);
    if (readable(logic_data, 0x44)) {
      data_gid = read_field<std::uint32_t>(logic_data, 0x40);
    }
    std::int32_t hp = 0, max_hp = 0, sh = 0, max_sh = 0;
    bool has_sh = false;
    const bool has_hp = read_hitpoints_and_shield(obj, &hp, &max_hp, &has_sh, &sh, &max_sh, readable);

    if (!json.append_parts(",\"nativeObjectId\":", oid, ",\"owner\":", owner, ",\"cardId\":", card_id,
                           ",\"dataGlobalId\":", data_gid, ",\"x\":", x, ",\"y\":", y, ",\"targetX\":", tx,
                           ",\"targetY\":", ty, ",\"objectIndex\":", obj_idx, ",\"secondaryIndex\":", sec_idx))
      return false;
    if (has_hp) {
      if (!json.append_parts(",\"hp\":", hp, ",\"maxHp\":", max_hp)) return false;
      if (has_sh && !json.append_parts(",\"shield\":", sh, ",\"maxShield\":", max_sh)) return false;
    } else if (!json.append_parts(",\"hp\":null,\"maxHp\":null")) return false;
    // 和原协议相同，每个实体最多 511 字节，末尾保留汇总字段空间。
    if (!json.end_object() || used - start >= 512 || cap - used <= 128) return false;
    ++returned;
  }
  const bool complete = json.append_parts("],\"returned\":", returned, ",\"truncated\":",
                                          std::string_view(truncated ? "true" : "false"), "}}") && !truncated;
  if (complete && length) *length = used;
  if (complete && entity_count) *entity_count = returned;
  return complete;
}
