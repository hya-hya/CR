// 二进制传输仅省去反复发送相同键名。每一帧按普通训练桥的 JSONL 结构无损落盘，
// 供原有独立核验工具复查。动作字段保留请求值，回执必须与原生响应逐字节相同。
template <class... Values> void write_parts(string &s, Values... values) {
  auto write_one = [&](auto x) {
    if constexpr (std::is_integral_v<decltype(x)>) append(s, x);
    else s += x;
  };
  (write_one(values), ...);
}

string expected_receipt(std::uint64_t gen, int tick, int o, int ds, const Card &card) {
  string s;
  write_parts(s, R"({"ok":true,"async":true,"executeTick":)", tick + 1, R"(,"queuedTick":)", tick,
              R"(,"cardId":)", card.id, R"(,"commandCardId":)", card.command, R"(,"cardParameter":)", card.parameter,
              R"(,"deckSlot":)", ds, R"(,"cost":)", card.parameter >> 28,
              R"(,"formCode":0,"formName":"normal","generation":)", gen, R"(,"owner":)", o, "}");
  return s;
}

void emit_card(string &s, int ds, const Card &card, bool selection) {
  write_parts(s, R"("deckSlot":)", ds, R"(,"cardId":)", card.id);
  if (selection)
    write_parts(s, R"(,"commandCardId":)", card.command, R"(,"cardParameter":)", card.parameter,
                R"(,"cost":)", card.parameter >> 28);
}

void emit_player(string &s, int o, const Player &p, int crowns) {
  write_parts(s, R"({"owner":)", o, R"(,"accountId":)", p.low, R"(,"accountIdHigh":)", p.high,
              R"(,"accountIdLow":)", p.low, R"(,"elixirRaw":)", p.elixir, R"(,"elixir":)", p.elixir / 10000, ".");
  for (int base = 1000; base; base /= 10) s += char('0' + p.elixir / base % 10);
  write_parts(s, R"(,"crownsRaw":)", crowns, R"(,"hand":[)");
  bool comma = false;
  for (int slot = 0; slot < 4; ++slot) {
    int ds = p.hand[slot];
    if (ds < 0) continue;
    if (comma) s += ',';
    comma = true;
    write_parts(s, R"({"handIndex":)", slot, ",");
    emit_card(s, ds, p.deck[ds], true);
    s += '}';
  }
  s += R"(],"cycle":[)";
  for (int i = 0; i < p.cycle_count; ++i) {
    int ds = p.cycle[i];
    if (i) s += ',';
    write_parts(s, R"({"cycleIndex":)", i, ",");
    emit_card(s, ds, p.deck[ds], false);
    s += '}';
  }
  s += R"(],"nextCard":)";
  if (p.cycle_count) {
    s += '{';
    emit_card(s, p.cycle[0], p.deck[p.cycle[0]], false);
    s += '}';
  } else s += "null";
  s += R"(,"deck":[)";
  for (int i = 0; i < 8; ++i) {
    if (i) s += ',';
    s += '{';
    emit_card(s, i, p.deck[i], true);
    write_parts(s, R"(,"levelIndex":)", p.deck[i].level, "}");
  }
  s += R"(],"abilityRuntime":[]})";
}

void emit_object(string &s, const Object &obj, int slot) {
  write_parts(s, R"({"slot":)", slot);
  if (!obj.id) {
    s += R"(,"null":true})";
    return;
  }
  write_parts(s, R"(,"nativeObjectId":)", obj.id, R"(,"owner":)", obj.owner, R"(,"cardId":)", obj.card,
              R"(,"dataGlobalId":)", obj.gid, R"(,"x":)", obj.x, R"(,"y":)", obj.y, R"(,"targetX":)", obj.tx,
              R"(,"targetY":)", obj.ty, R"(,"objectIndex":)", obj.index, R"(,"secondaryIndex":)", obj.secondary);
  if (obj.max_hp < 0) s += R"(,"hp":null,"maxHp":null)";
  else {
    write_parts(s, R"(,"hp":)", obj.hp, R"(,"maxHp":)", obj.max_hp);
    if (obj.max_shield >= 0) write_parts(s, R"(,"shield":)", obj.shield, R"(,"maxShield":)", obj.max_shield);
  }
  s += '}';
}

string json_lines(const Game &game) {
  string s;
  s.reserve(game.packets.size() * 8);
  Reader reader{game.packets};
  std::size_t cursors[2]{};
  while (!reader.data.empty()) {
    auto packet = reader.get<Packet>();
    auto gen = packet.generation;
    for (int o = 0; o < 2; ++o) {
      if (!packet.bytes[o]) continue;
      const auto &side = game.sides[o];
      auto &index = cursors[o];
      while (index < side.rows.size() && !side.rows[index].card) ++index;
      require(index < side.rows.size(), "回执没有对应的已执行决策");
      const auto &row = side.rows[index++];
      const auto receipt = reader.take(packet.bytes[o]);
      const auto &p = side.requests.at(row.request);
      write_parts(s, R"({"type":"action","fields":[)", p.hand, ",", p.id, ",", p.x, ",", p.y,
                  R"(,0,0,0],"receipt":)", receipt, "}\n");
    }
    for (int j = 0; j < packet.frames; ++j) {
      auto f = reader.get<Frame>();
      const char *ended = f.ended ? "true" : "false";
      write_parts(s, R"({"type":"state","frame":{"ok":true,"schema":"native-normal-tick-capture.v1","atomic":true,)",
                  R"("source":"normal-player-v16","maxObjects":256,"generation":)", gen, R"(,"tick":)", f.tick,
                  R"(,"ordinary":{"ok":true,"generation":)", gen, R"(,"stateEpoch":)", gen, R"(,"tick":)", f.tick,
                  R"(,"steps":)", f.tick, R"(,"ended":)", ended, R"(,"finalized":)", ended, R"(,"worldResult":)");
      if (f.ended) append(s, f.result);
      else s += "null";
      write_parts(s, R"(,"worldResultRaw":)", f.result, R"(,"winner":)");
      if (f.ended && f.result >= 0) append(s, f.result);
      else s += "null";
      write_parts(s, R"(,"crownsRaw":[)", f.crowns[0], ",", f.crowns[1], R"(],"snapshotHandles":0,"count":)",
                  f.count, R"(,"queuedCommands":)", f.queue, R"(,"players":[)");
      emit_player(s, 0, f.players[0], f.crowns[0]);
      s += ',';
      emit_player(s, 1, f.players[1], f.crowns[1]);
      s += R"(],"objects":[)";
      for (int i = 0; i < f.count; ++i) {
        if (i) s += ',';
        emit_object(s, reader.get<Object>(), i);
      }
      write_parts(s, R"(],"returned":)", f.count, R"(,"truncated":false},"matchSha256":")",
                  string_view(packet.sha, 64), R"(","rndSeed":)", packet.seed, "}}\n");
    }
    if (packet.finalized) {
      write_parts(s, R"({"type":"verified","status":{"ok":true,"generation":)", gen, R"(,"tick":)",
                  packet.status_tick, R"(,"finalized":true,"worldResultRaw":)", packet.result,
                  R"(,"matchSha256":")", string_view(packet.sha, 64), "\"}}\n");
    }
  }
  return s;
}
