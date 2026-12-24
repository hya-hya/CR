#pragma once

// 独立训练包和宿主共享的小端传输格式。只记录定长整数，不传本机指针。
// 每条响应是一个包头、两段原生出牌回执、若干帧。每帧紧跟 count 个实体，保留空槽。
// 模式 2 传输普通差分帧，模式 4 另传包头与技能控制器差分。
namespace fl16_batch {
// 仅本机基准使用。在同一次完整响应前标明各连续区间的长度，供宿主并行校验。
// 这不改变引擎的并发宽度、调度和各世界的独立差分状态。
constexpr int kSpanCount = 32, kSpanWidth = 32;
struct BatchIndex { std::uint32_t bytes[kSpanCount]; };
struct Skill {
  // slot 为 0 表示不存在，-1 表示本拍证据不完整。禁止据此推断可施法。
  std::int32_t slot, state, charges, remaining, cooldown, cost, count;
  std::uint32_t action, character, members[4];
  bool ready(int elixir) const {
    return slot > 0 && count == 1 && members[0] && (state == 2 || state == 4) &&
           charges == 1 && remaining == 0 && cost == 3 && elixir >= cost * 10000 &&
           character == 130283371 && action == 1171272209;
  }
};
struct Controllers { Skill side[2]; };
static_assert(sizeof(Controllers) == 104);
struct Packet {
  std::uint64_t generation;
  char sha[64];
  std::int32_t seed, observed, bytes[2], frames, status_tick, finalized, result;
};
struct Card {
  std::int32_t id, command;
  std::uint32_t parameter;
  std::int32_t level;
};
struct Player {
  std::uint32_t high, low;
  std::int32_t elixir, hand[4], cycle_count, cycle[8];
  Card deck[8];
};
struct Frame {
  std::int32_t tick, ended, result, queue, crowns[2], count;
  Player players[2];
};
struct Object {
  std::uint32_t id;
  std::int32_t owner, card;
  std::uint32_t gid;
  std::int32_t x, y, tx, ty, index, secondary, hp, max_hp, shield, max_shield;
};
static_assert(sizeof(Packet) == 104 && sizeof(Card) == 16 && sizeof(Player) == 192 &&
              sizeof(Frame) == 412 && sizeof(Object) == 56);
}

// 每个槽单独维护上一帧。以 32 个原始字为一组，只发送变化位图和对应的实读新值。
// 哈希覆盖还原后的全部原始字。槽从零开始，实体数缩小时清除尾部，不跨局复用。
namespace fl16_batch {
// 模式 4 的包头和技能控制器各自按槽差分。每次都校验还原后的全部字段，
// 包括没有变化的代号、建局摘要和种子。两次终局复读也独立编码。
template<class T> struct DeltaFields {
  static_assert(sizeof(T) % 4 == 0 && sizeof(T) < 32 * 4);
  static constexpr unsigned count = sizeof(T) / 4;
  std::uint32_t words[count]{};

  std::uint64_t checksum() const {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto word : words) hash = (hash ^ word) * 1099511628211ULL;
    return hash;
  }

  void encode(const T &value, std::string &out, std::size_t offset, std::size_t replace) {
    std::uint32_t raw[count], packed[count + 3];
    std::memcpy(raw, &value, sizeof(T));
    packed[0] = 0;
    unsigned n = 1;
    for (unsigned i = 0; i < count; ++i) {
      if (raw[i] == words[i]) continue;
      packed[0] |= 1U << i;
      packed[n++] = words[i] = raw[i];
    }
    const auto hash = checksum();
    std::memcpy(packed + n, &hash, sizeof(hash));
    out.replace(offset, replace, reinterpret_cast<const char *>(packed), (n + 2) * 4);
  }

  template<class Reader> bool decode(Reader &src, T &value) {
    auto mask = src.template get<std::uint32_t>();
    if (mask >> count) return false;
    while (mask) {
      words[__builtin_ctz(mask)] = src.template get<std::uint32_t>();
      mask &= mask - 1;
    }
    if (src.template get<std::uint64_t>() != checksum()) return false;
    std::memcpy(&value, words, sizeof(T));
    return true;
  }
};

struct SkillDelta {
  DeltaFields<Packet> header;
  DeltaFields<Controllers> controllers;
};

struct DeltaFrame {
  static constexpr unsigned limit = (sizeof(Frame) + 256 * sizeof(Object)) / 4;
  std::uint32_t words[limit]{};
  unsigned used = 0;

  void finish(unsigned n) {
    if (used > n) std::memset(words + n, 0, (used - n) * 4);
    used = n;
  }

  std::uint64_t checksum() const {
    std::uint64_t hash = 14695981039346656037ULL;
    for (unsigned i = 0; i < used; ++i) hash = (hash ^ words[i]) * 1099511628211ULL;
    return hash;
  }

  void encode(std::string &out, std::size_t start) {
    const unsigned n = (out.size() - start) / 4;
    // 先读入原始字再改写缓冲区，允许首帧在所有字都不同的情况下略微扩张。
    std::uint32_t raw[limit];
    std::memcpy(raw, out.data() + start, n * 4);
    out.resize(start + 12 + (n + (n + 31) / 32) * 4);
    char *dest = out.data() + start;
    std::memcpy(dest, &n, 4);
    unsigned pos = 4;
    for (unsigned i = 0; i < n; i += 32) {
      std::uint32_t mask = 0;
      const unsigned offset = pos;
      pos += 4;
      for (unsigned j = i; j < std::min(n, i + 32); ++j) {
        if (words[j] == raw[j]) continue;
        mask |= 1U << (j - i);
        words[j] = raw[j];
        std::memcpy(dest + pos, raw + j, 4);
        pos += 4;
      }
      std::memcpy(dest + offset, &mask, 4);
    }
    finish(n);
    const auto hash = checksum();
    std::memcpy(dest + pos, &hash, 8);
    out.resize(start + pos + 8);
  }

  template<class Reader>
  bool decode(Reader &src, std::string &out) {
    const unsigned n = src.template get<std::uint32_t>();
    if (n > limit || n * 4 < sizeof(Frame) + sizeof(Object) || (n * 4 - sizeof(Frame)) % sizeof(Object))
      return false;
    for (unsigned i = 0; i < n; i += 32) {
      auto mask = src.template get<std::uint32_t>();
      if (n - i < 32 && (mask >> (n - i))) return false;
      while (mask) {
        words[i + __builtin_ctz(mask)] = src.template get<std::uint32_t>();
        mask &= mask - 1;
      }
    }
    finish(n);
    if (src.template get<std::uint64_t>() != checksum() ||
        words[offsetof(Frame, count) / 4] != (4 * n - sizeof(Frame)) / sizeof(Object)) return false;
    out.append(reinterpret_cast<const char *>(words), n * 4);
    return true;
  }
};
}  // namespace fl16_batch
