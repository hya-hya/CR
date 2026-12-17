#pragma once

#include "ppo_packets_v16.h"

namespace fl16_batch {

constexpr int kCapacity = 32;

// 用一次选牌构造同时服务手牌、轮转和全牌组。相同窗口内没有任何一步引擎推进。
bool capture_player(void *world, const NativeVectorView &objects, int owner, Player &p) {
  PlayerStateView ps;
  if (!read_player_state(world, owner, &ps) || ps.hand.count > 4 || ps.cycle.count > 8 ||
      ps.deck_slots.count != 8 || (ps.hand.count && !process_range_is_readable(ps.hand.data, 4 * ps.hand.count)) ||
      (ps.cycle.count && !process_range_is_readable(ps.cycle.data, 4 * ps.cycle.count))) return false;
  char abilities[4096];
  std::size_t used = 0;
  JsonWriter writer(abilities, sizeof(abilities), used);
  if (!training_abilities(writer, ps, owner, objects) || std::strcmp(abilities, "[]") != 0) return false;
  p.high = ps.account_id_high;
  p.low = ps.account_id_low;
  p.elixir = ps.elixir_raw;
  for (int i = 0; i < 8; ++i) {
    CardStateView card;
    if (!read_card_state(ps, i, true, &card) || card.command_card_id != card.card_id ||
        (card.card_parameter & 15) != 0) return false;
    p.deck[i] = {card.card_id, card.command_card_id, card.card_parameter, read_field<int>(card.battle_deck_slot, 0x18)};
  }
  for (int i = 0; i < 4; ++i) {
    int slot = i < ps.hand.count ? static_cast<int *>(ps.hand.data)[i] : -1;
    if (slot >= 8) return false;
    p.hand[i] = slot < 0 ? -1 : slot;
  }
  p.cycle_count = ps.cycle.count;
  for (int i = 0; i < ps.cycle.count; ++i) {
    int slot = static_cast<int *>(ps.cycle.data)[i];
    if (slot < 0 || slot >= 8) return false;
    p.cycle[i] = slot;
  }
  return true;
}

bool capture_frame(void *manager, void *world, std::string &buffer, Packet &packet, DeltaFrame *delta, int *affordable = nullptr) {
  Frame frame{};
  NativeVectorView objects;
  if (!process_range_is_readable(world, 0x1f0)) return false;
  void *p0 = read_field<void *>(world, 0xe0);
  if (!process_range_is_readable(p0, 0x18) || !read_field<void *>(world, 0xe8)) return false;
  void *om = read_field<void *>(p0, 0x10);
  void *queue = read_field<void *>(manager, 0x38);
  if (!read_native_vector(om, 8, 100000, &objects) || objects.count <= 0 || objects.count > kMaxObservedObjects ||
      !process_range_is_readable(objects.data, sizeof(void *) * objects.count) ||
      !process_range_is_readable(queue, 0x18)) return false;
  frame.tick = g_gs_tick(manager);
  frame.ended = read_field<std::uint8_t>(world, 0x1e0) != 0;
  frame.result = read_field<int>(world, 0x1b8);
  frame.queue = read_field<int>(queue, 0x14);
  frame.count = objects.count;
  for (int owner = 0; owner < 2; ++owner) {
    auto &p = frame.players[owner];
    if (!capture_player(world, objects, owner, p)) return false;
    if (affordable) {
      for (int slot : p.hand)
        if (slot >= 0 && int(p.deck[slot].parameter >> 28) * 10000 <= p.elixir) *affordable |= 1 << owner;
    }
  }
  // 与 read_battle_result 相同的塔位和存活判定，复用本帧实体的实读血量。
  const auto start = buffer.size();
  buffer.resize(start + sizeof(Frame) + objects.count * sizeof(Object));
  auto *dest = buffer.data() + start;
  bool alive[2][3]{};
  bool recognized = false;
  for (int i = 0; i < objects.count; ++i) {
    Object row{};
    void *obj = static_cast<void **>(objects.data)[i];
    if (obj && !process_range_is_readable(obj, 0xb0)) return false;
    if (obj && (row.id = read_field<std::uint32_t>(obj, 8))) {
      row.owner = read_field<int>(obj, 0x78);
      row.card = read_field<int>(obj, 0xac);
      void *data = read_field<void *>(obj, 0x48);
      if (process_range_is_readable(data, 0x44)) row.gid = read_field<std::uint32_t>(data, 0x40);
      row.x = read_field<int>(obj, 0x7c);
      row.y = read_field<int>(obj, 0x80);
      row.tx = read_field<int>(obj, 0x84);
      row.ty = read_field<int>(obj, 0x88);
      row.index = read_field<int>(obj, 0x94);
      row.secondary = read_field<int>(obj, 0x98);
      bool shield = false;
      if (!read_hitpoints_and_shield(obj, &row.hp, &row.max_hp, &shield, &row.shield, &row.max_shield)) {
        row.max_hp = -1;
      }
      if (!shield) row.max_shield = -1;
      if (row.card == -1 && row.owner >= 0 && row.owner < 2 && row.max_hp >= 0) {
        const int y = row.owner ? 32000 - row.y : row.y;
        int tower = -1;
        if (y == 3000 && row.x == 9000) tower = 0;
        if (y == 6500 && row.x == 3500) tower = 1;
        if (y == 6500 && row.x == 14500) tower = 2;
        if (tower >= 0) {
          recognized = true;
          alive[row.owner][tower] = row.hp > 0;
        }
      }
    }
    std::memcpy(dest + sizeof(Frame) + i * sizeof(Object), &row, sizeof(row));
  }
  if (!recognized) return false;
  for (int o = 0; o < 2; ++o)
    frame.crowns[1 - o] = alive[o][0] ? (!alive[o][1] + !alive[o][2]) : 3;
  std::memcpy(dest, &frame, sizeof(frame));
  if (delta) delta->encode(buffer, start);
  ++packet.frames;
  return true;
}

struct Slot {
  void *manager = nullptr;
  Packet binding{};
  DeltaFrame previous;
  DeltaFrame *delta = nullptr;
  int tick = 0, steps = 0, mask = 0, interval = 0, wake = 0;
  bool ended = false;
  LocalCommand commands[2];
  std::string output;
  const char *error = nullptr;

  bool parse(std::string_view args) {
    std::uint64_t gen;
    int now;
    if (!training_number(args, gen) || gen != binding.generation ||
        !training_number(args, now) || now != tick || !training_number(args, steps) ||
        steps < 0 || steps > 7200 - now || !training_number(args, mask) || mask < 0 || mask > 3 ||
        (ended && steps) || (!steps && mask) || (now >= 6000 && mask)) return false;
    for (int o = 0; o < 2; ++o) {
      if (!(mask & (1 << o))) continue;
      auto &cmd = commands[o];
      cmd.owner = o;
      cmd.observed = now;
      cmd.due = now + 1;
      if (!training_number(args, cmd.hand) || !training_number(args, cmd.expected_card) ||
          !training_number(args, cmd.x) || !training_number(args, cmd.y) ||
          cmd.hand < 0 || cmd.hand >= 4 || cmd.expected_card <= 0 ||
          cmd.x < 0 || cmd.x >= 18000 || cmd.y < 0 || cmd.y >= 32000) return false;
    }
    // 等待合并仅允许在没有发令时进行。每个窗口保留实读全帧，可能出牌时立即交回策略。
    interval = wake = 0;
    if (args.empty()) return true;
    return !mask && steps > 0 && training_number(args, interval) && training_number(args, wake) && args.empty()
           && interval >= 5 && interval <= 40 && steps <= interval * 8 && wake >= 0 && wake < (1 << 16);
  }

  const char *advance() {
    auto packet = binding;
    output.clear();
    if (!steps) return nullptr;
    packet.observed = tick;
    packet.status_tick = -1;
    output.resize(sizeof(packet));
    void *world = read_field<void *>(manager, 0xa8);
    if (!process_range_is_readable(world, 0x1f0) || g_gs_tick(manager) != tick ||
        read_field<std::uint8_t>(world, 0x1e0) || read_field<int>(manager, 0xa0) != packet.seed)
      return "批次世界、种子或起拍变化";
    if (tick == 0 && !capture_frame(manager, world, output, packet, delta)) return "批次首帧不可读";
    for (int o = 0; o < 2; ++o) {
      if (!(mask & (1 << o))) continue;
      auto receipt = submit_local_command(manager, tick, commands[o], true);
      if (receipt.compare(0, 10, "{\"ok\":true") != 0) return "批次原生出牌被拒绝";
      receipt.pop_back();
      receipt += ",\"generation\":" + std::to_string(packet.generation) + ",\"owner\":" + std::to_string(o) + "}";
      packet.bytes[o] = static_cast<int>(receipt.size());
      output += receipt;
    }
    for (int i = 0; i < steps; ++i) {
      g_orig_gs_step(manager);
      if (read_field<void *>(manager, 0xa8) != world || g_gs_tick(manager) != ++tick)
        return "批次世界变化或拍号不连续";
      ended = read_field<std::uint8_t>(world, 0x1e0) != 0;
      if (!ended && i + 1 != steps && (!interval || (i + 1) % interval)) continue;
      int affordable = 0;
      if (read_field<int>(manager, 0xa0) != packet.seed || !capture_frame(manager, world, output, packet, delta, &affordable))
        return "批次内存帧不完整或种子变化";
      if (ended || (affordable & wake)) break;
      wake >>= 2;
    }
    if (ended) {
      packet.status_tick = g_gs_tick(manager);
      packet.finalized = read_field<std::uint8_t>(world, 0x1e0) != 0;
      packet.result = read_field<int>(world, 0x1b8);
      if (!capture_frame(manager, world, output, packet, delta)) return "批次终局复读失败";
    }
    std::memcpy(output.data(), &packet, sizeof(packet));
    return nullptr;
  }
};

// 只有主游戏线程建局、销毁和调度。每个独立训练世界独占一个执行槽。
// 屏障两侧传递所有权，控制线程不接触引擎。所有槽完成后才允许下一次派发。
struct Group {
  Slot slots[kCapacity];
  int count = 0;
  bool parallel = false, failed = false;
  std::vector<std::thread> pool;
  std::mutex slot_mutex[kCapacity], completion_mutex;
  std::condition_variable launch[kCapacity], complete;
  bool ready[kCapacity]{};
  std::atomic<bool> stopping{false};
  std::atomic<int> remaining{0};
  std::vector<ReadableRange> ranges;

  void run_slot(int i) {
    auto &slot = slots[i];
    g_training_manager = slot.manager;
    g_training_ranges = &ranges;
    slot.error = slot.advance();
    g_training_ranges = nullptr;
    g_training_manager = nullptr;
  }

  void worker(int i) {
    std::unique_lock<std::mutex> lock(slot_mutex[i]);
    for (;;) {
      launch[i].wait(lock, [&] { return stopping || ready[i]; });
      if (stopping) return;
      ready[i] = false;
      lock.unlock();
      run_slot(i);
      if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> done(completion_mutex);
        complete.notify_one();
      }
      lock.lock();
    }
  }

  void clear(bool stop) {
    if (stop) {
      stopping = true;
      for (std::size_t i = 0; i < pool.size(); ++i) {
        std::lock_guard<std::mutex> lock(slot_mutex[i]);
        launch[i].notify_one();
      }
      for (auto &t : pool) t.join();
      pool.clear();
      stopping = false;
    }
    for (int i = 0; i < count; ++i) {
      g_training_manager = slots[i].manager;
      close_training_match();
      slots[i].manager = nullptr;
    }
    count = 0;
    failed = false;
  }

  const char *create(std::string_view args) {
    int mode;
    if (count || g_training_manager || !training_number(args, mode) || (mode < 0 || mode > 2))
      return "批次建局模式错误或尚有对局";
    parallel = mode != 0;
    while (!args.empty()) {
      if (count >= kCapacity || args.front() != ' ') return "批次配置格式或数量不符";
      args.remove_prefix(1);
      auto sep = args.find('\t');
      configure_training_match(std::string(args.substr(0, sep)), true);
      if (!g_training_manager) return "批次建局失败";
      auto &slot = slots[count++];
      slot.binding = {};
      slot.previous.finish(0);
      slot.delta = mode == 2 ? &slot.previous : nullptr;
      slot.binding.generation = g_training_generation;
      slot.binding.seed = read_field<int>(g_training_manager, 0xa0);
      std::memcpy(slot.binding.sha, g_training_match_hash, 64);
      slot.manager = g_training_manager;
      g_training_manager = nullptr;
      slot.ended = false;
      slot.steps = 130;
      slot.tick = slot.mask = slot.interval = slot.wake = 0;
      if (sep == args.npos) break;
      args.remove_prefix(sep + 1);
    }
    if (!count) return "批次不能为空";
    return nullptr;
  }

  const char *prepare(std::string_view args) {
    if (!count || failed) return "批次不活跃或已失败";
    bool active = false;
    for (int i = 0; i < count; ++i) {
      const auto sep = args.find('\t');
      if ((sep == args.npos) != (i == count - 1) || !slots[i].parse(args.substr(0, sep)))
        return "批次回执、拍号或动作参数不符";
      if (slots[i].steps) active = true;
      if (sep != args.npos) args.remove_prefix(sep + 1);
    }
    return active ? nullptr : "没有需要推进的对局";
  }

  std::string execute() {
    const auto started = monotonic_now_ns();
    {
      std::lock_guard<std::mutex> lock(g_maps_mutex);
      if (!g_maps_refreshed_ns || monotonic_now_ns() - g_maps_refreshed_ns >= 150000000LL)
        refresh_readable_ranges_locked();
      ranges = g_readable_ranges;
    }
    if (parallel) {
      // 独立唤醒，先派发长窗口。只由最后一个完成的槽通知主线程。
      while (static_cast<int>(pool.size()) < count) {
        int i = static_cast<int>(pool.size());
        pool.emplace_back([this, i] { worker(i); });
      }
      int active = 0;
      for (int i = 0; i < count; ++i) {
        if (slots[i].steps) ++active;
        else slots[i].output.clear();
      }
      remaining = active;
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < count; ++i) {
          if (!slots[i].steps || (slots[i].steps <= 5) != bool(pass)) continue;
          {
            std::lock_guard<std::mutex> lock(slot_mutex[i]);
            ready[i] = true;
          }
          launch[i].notify_one();
        }
      }
      std::unique_lock<std::mutex> lock(completion_mutex);
      complete.wait(lock, [&] { return remaining.load(std::memory_order_acquire) == 0; });
    } else {
      for (int i = 0; i < count; ++i) run_slot(i);
    }
    std::size_t bytes = 0;
    for (int i = 0; i < count; ++i) {
      if (slots[i].error) {
        failed = true;
        return training_error(slots[i].error);
      }
      bytes += slots[i].output.size();
    }
    std::string reply = "{\"ok\":true,\"batch_v\":1,\"bytes\":" + std::to_string(bytes)
                        + ",\"engine_ns\":" + std::to_string(monotonic_now_ns() - started) + "}\n";
    reply.reserve(reply.size() + bytes);
    for (int i = 0; i < count; ++i) reply += slots[i].output;
    return reply;
  }
};

Group &group() {
  static Group instance;
  return instance;
}

}  // namespace fl16_batch

void close_training_group() { fl16_batch::group().clear(true); }
