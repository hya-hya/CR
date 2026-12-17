// 原生普通牌组的批量采集器。只消费独立训练桥实读的内存帧和回执。
// 推理输入、已执行事件和可供复核的轨迹共享一次解包，任何一局证据异常都会拒绝整个更新。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "../../../fl_royale/baseline/native_runner/probe/ppo_packets_v16.h"

namespace {
namespace py = pybind11;
using namespace fl16_batch;
using std::string;
using std::string_view;
using std::vector;
using Token = std::array<int, 6>;
constexpr int kCards = 124, kCells = 576, kLimit = 288, kEnd = 6000;
template <class T> using Array = py::array_t<T, py::array::c_style>;

void require(bool condition, const char *message) {
  if (!condition) throw std::invalid_argument(message);
}

struct Reader {
  string_view data;
  string_view take(std::size_t n) {
    require(n <= data.size(), "批次响应缺少原始字段");
    auto result = data.substr(0, n);
    data.remove_prefix(n);
    return result;
  }
  template <class T> T get() {
    T value;
    std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
    return value;
  }
};

template <class T> void append(string &s, T n) {
  char text[32];
  const auto ret = std::to_chars(text, text + sizeof(text), n);
  s.append(text, ret.ptr);
}

struct Memory {
  int ages[kCards]{}, cells[kCards]{};
  void play(int card, int cell) {
    for (auto &age : ages) if (age > 0 && age < 16) ++age;
    ages[card] = 1;
    cells[card] = cell + 1;
  }
};

// 双方每路按纵深四等分，各记录存活单位数量和血量。塔单列。
using Forces = std::array<int, 2 * 2 * 4 * 2>;
struct Board {
  int tick, elapsed, hand[4], hp[6], maximum[6];
  Forces now, past;
};
static_assert(sizeof(Board) == 82 * sizeof(int));

// 每个决策只传至多两个新增事件及本侧公开轮转。落点按行展开，0 方转 180 度。
struct Input {
  int length, added, elixir, active, slots[4];
  Token tokens[2];
  Memory memory;
  std::uint8_t legal[4][kCells];
  Board board;
};
static_assert(sizeof(Input) == (844 + 82) * sizeof(int));
struct Row {
  Board board;
  int length, elixir, slots[4], card, cell, request;
  double value, logp, reward, duration;
  std::array<std::uint8_t, kCells> legal{};
};
struct Pending {
  int hand = -1, slot = -1, id = 0, vocab = 0, cell = 0, x = 0, y = 0;
  string receipt;
};
struct Side {
  vector<Token> history{Token{}};
  Memory memory;
  vector<Row> rows;
  Pending pending;
  struct Request { int hand, id, x, y; };
  vector<Request> requests;
  double base = 0., slope = 0., value = 0.;
  int plays = 0, last_tick = 0, added = 1, lane = 0;
  void event(int tick, bool own, const Pending &p, const vector<int> &cuts) {
    require(tick >= last_tick && tick <= kEnd && history.size() < kLimit, "已执行事件的时序或数量异常");
    int delta = static_cast<int>(std::lower_bound(cuts.begin(), cuts.end(), tick - last_tick) - cuts.begin());
    history.push_back({p.vocab, own ? 2 : 1, own ? p.cell + 1 : 0, tick / 20, delta, int(history.size())});
    last_tick = tick;
    ++added;
    if (own) {
      memory.play(p.vocab, p.cell);
      ++plays;
    }
  }
};
struct Spec {
  int vocab = 0, width = 0, height = 0;
};
struct Obstacle { int x, y, width, height; };
struct Tower { std::uint32_t id = 0; int max_hp = 0; };
struct Game {
  int seed, tick = 0, requested = 130, result = -2, windows = 0;
  std::uint64_t gen = 0;
  string sha;
  int decks[2][8][2];
  Side sides[2];
  Tower towers[6]{};
  int hp[6]{};
  Forces forces[2][13]{};
  Frame last{};
  double potential = 0;
  string packets;
  DeltaFrame previous;
  bool ended() const { return last.ended; }
  int outcome() const { return result < 0 ? 0 : (result == 0 ? 1 : -1); }
};

#include "batch_trace.inc"

class Batch {
  int width_, stride_, windows_;
  Array<int> uniform_;
  vector<Game> games_;
  vector<int> cuts_;
  Array<std::uint8_t> masks_;
  Array<int> inputs_;
  std::unordered_map<int, Spec> table_;
  double gamma_, beta_;
  bool expect_reply_ = true, complete_ = false;
  std::uint64_t generation_;
  vector<Obstacle> obstacles_;

  Input &input(const Side &side) {
    return reinterpret_cast<Input *>(inputs_.mutable_data())[side.lane];
  }

  void verify_players(const Game &game, const Frame &frame) {
    for (int o = 0; o < 2; ++o) {
      const Player &p = frame.players[o];
      require(p.high == 0 && p.low == unsigned(o + 1) && p.elixir >= 0 && p.elixir <= 100000 &&
              p.cycle_count >= 0 && p.cycle_count <= 8, "批次玩家、圣水或轮转错误");
      unsigned seen = 0;
      for (int i = 0; i < 8; ++i) {
        const auto &c = p.deck[i];
        require(c.id == game.decks[o][i][0] && c.level == game.decks[o][i][1] &&
                c.command == c.id && (c.parameter & 15) == 0 &&
                ((c.parameter >> 22) & 63) == unsigned(i + 1), "普通牌组身份、选择槽位、形态或等级变化");
      }
      for (int slot : p.hand) {
        if (slot == -1) continue;
        require(slot >= 0 && slot < 8 && !(seen & (1U << slot)), "手牌下标或重复状态错误");
        seen |= 1U << slot;
      }
      for (int j = 0; j < p.cycle_count; ++j) {
        int slot = p.cycle[j];
        require(slot >= 0 && slot < 8 && !(seen & (1U << slot)), "轮转槽位不符");
        seen |= 1U << slot;
      }
      require(seen == 255, "手牌和轮转缺少牌组成员");
    }
  }

  // 坐标只用于首帧绑定。后续要求同一个原生实体，不能把重用的实体槽当作塔。
  int field(Game &game, const Frame &frame, Reader &reader, double &potential) {
    constexpr int xs[] = {9000, 3500, 14500}, ys[] = {3000, 6500, 6500};
    int hp[6]{}, seen = 0;
    obstacles_.clear();
    const int sample = game.windows % 13;
    for (auto &history : game.forces) history[sample].fill(0);
    for (int i = 0; i < frame.count; ++i) {
      auto obj = reader.get<Object>();
      if (!obj.id) continue;
      bool tower = false;
      for (int index = 0; index < 6; ++index) {
        auto &t = game.towers[index];
        const int o = index / 3, k = index % 3;
        const bool located = obj.owner == o && obj.card == -1 && obj.x == xs[k] &&
                             obj.y == (o ? 32000 - ys[k] : ys[k]);
        if (!frame.tick && located) t = {obj.id, obj.max_hp};
        if (obj.id != t.id) continue;
        require(located && obj.max_hp == t.max_hp && t.max_hp > 0 && !(seen & (1 << index)),
                "塔身份、位置或最大血量冲突");
        hp[index] = std::max(0, obj.hp);
        seen |= 1 << index;
        tower = true;
        break;
      }
      if (!tower && obj.max_hp > 0 && obj.hp > 0) {
        if (obj.owner == 0 || obj.owner == 1) {
          for (int o = 0; o < 2; ++o) {
            const int x = o ? obj.x : 18000 - obj.x, y = o ? obj.y : 32000 - obj.y;
            const int region = (obj.owner != o) * 8 + (x >= 9000) * 4 + std::clamp(y / 8000, 0, 3);
            auto &force = game.forces[o][sample];
            ++force[region * 2];
            force[region * 2 + 1] += obj.hp;
          }
        }
        auto it = table_.find(obj.card);
        if (it != table_.end() && it->second.width)
          obstacles_.push_back({obj.x, obj.y, it->second.width, it->second.height});
      }
    }
    if (!frame.tick) require(seen == 63, "缺少首帧六塔");
    std::copy_n(hp, 6, game.hp);
    int destroyed = 0;
    potential = frame.crowns[0] - frame.crowns[1];
    for (int i = 0; i < 6; ++i) {
      if (i % 3 && !hp[i]) destroyed |= 1 << (2 * (i / 3) + i % 3 - 1);
      potential += (i < 3 ? -1 : 1) * (1. - double(hp[i]) / game.towers[i].max_hp);
    }
    for (int o = 0; o < 2; ++o) {
      const int k = o * 3;
      const int crowns = !hp[k] ? 3 : (!hp[k + 1] + !hp[k + 2]);
      require(crowns == frame.crowns[1 - o], "实读皇冠与六塔存活状态冲突");
    }
    if (frame.ended) {
      require(frame.result >= -1 && frame.result <= 1 &&
              (frame.result != -1 || (frame.crowns[0] == frame.crowns[1] && !hp[0] == !hp[3])),
              "原生终局、王塔或平局证据冲突");
      potential = 0;
    }
    return hp[0] && hp[3] ? destroyed : -1;
  }

  static int coordinate(int cell, int dimension, int owner) {
    // 偶数边长的固定建筑采用原生整格锚点，其余实体与法术使用格心。
    return cell * 1000 + 500 + (dimension && dimension % 2 == 0 ? (owner ? -500 : 500) : 0);
  }

  bool legal(std::uint8_t *dst, const Spec &spec, int owner, int destroyed) {
    const auto *src = masks_.data() + ((spec.vocab * 2 + owner) * 16 + destroyed) * kCells;
    std::memcpy(dst, src, kCells);
    if (spec.width && !obstacles_.empty()) {
      for (int i = 0; i < kCells; ++i) {
        if (!dst[i]) continue;
        const int cell = owner ? i : 575 - i;
        int x = coordinate(cell % 18, spec.width, owner), y = coordinate(cell / 18, spec.height, owner);
        for (const auto &other : obstacles_) {
          if (2 * std::abs(x - other.x) < 1000 * (spec.width + other.width) &&
              2 * std::abs(y - other.y) < 1000 * (spec.height + other.height)) {
            dst[i] = 0;
            break;
          }
        }
      }
    }
    return std::memchr(dst, 1, kCells);
  }

  // 每个五拍决策提前分配独立的门随机数。1 表示零，0 仅用于无合法牌的行。
  int gate_draw(const Side &side, int tick) const {
    require(tick >= 130 && tick < 7200 && (tick - 130) % stride_ == 0, "门采样拍号错误");
    const int value = uniform_.data()[side.lane * 1440 + (tick - 130) / stride_];
    require(value > 0 && value <= 16777216, "门采样随机数越界");
    return value;
  }

  bool may_play(const Side &side, int tick) const {
    if (tick >= kEnd) return false;
    // 对全部可能的真实圣水取保守上界。边界附近始终回到设备外的完整门判断。
    const double limit = 1. / (1. + std::exp(-(side.base + std::max(0., side.slope))));
    return (gate_draw(side, tick) - 1) / 16777216. <= limit + 1e-6;
  }

  void features(Game &game, int o, int destroyed) {
    auto &side = game.sides[o];
    auto &x = input(side);
    x = {};
    if (game.ended() || game.tick >= kEnd || destroyed < 0) return;
    const auto &p = game.last.players[o];
    x.length = int(side.history.size());
    x.added = std::max(1, side.added);
    require(x.added <= 2 && x.added <= x.length, "新增事件数量错误");
    for (int i = 0; i < x.added; ++i) x.tokens[i] = side.history[x.length - x.added + i];
    side.added = 0;
    x.elixir = p.elixir;
    x.memory = side.memory;
    auto &board = x.board;
    board.tick = game.tick;
    board.elapsed = game.tick - side.last_tick;
    const int sample = game.windows - 1;
    board.now = game.forces[o][sample % 13];
    board.past = game.forces[o][std::max(0, sample - 12) % 13];
    for (int i = 0; i < 6; ++i) {
      const int k = i % 3;
      const int index = (i < 3 ? o : 1 - o) * 3 + (o || !k ? k : 3 - k);
      board.hp[i] = game.hp[index];
      board.maximum[i] = game.towers[index].max_hp;
    }
    for (int slot = 0; slot < 4; ++slot) {
      int ds = p.hand[slot];
      if (ds == -1) continue;
      const auto &card = p.deck[ds];
      board.hand[slot] = table_.at(card.id).vocab;
      if (int(card.parameter >> 28) * 10000 > p.elixir) continue;
      const Spec &spec = table_.at(card.id);
      if (legal(x.legal[slot], spec, o, destroyed)) {
        x.slots[slot] = spec.vocab;
        x.active = gate_draw(side, game.tick);
      }
    }
  }

  void confirm_actions(Game &game, const Frame &frame) {
    for (int o = 0; o < 2; ++o) {
      auto &p = game.sides[o].pending;
      if (p.hand < 0) continue;
      require(frame.players[o].hand[p.hand] != p.slot, "命令已入队但手牌未轮转");
      for (int view = 0; view < 2; ++view) game.sides[view].event(game.tick + 1, o == view, p, cuts_);
      p = {};
    }
  }

  void consume_game(Game &game, Reader &reader) {
    const char *start = reader.data.data();
    const Packet packet = reader.get<Packet>();
    if (!game.gen) {
      require(packet.generation > generation_, "批次代号重复或回退");
      generation_ = game.gen = packet.generation;
    }
    require(packet.generation == game.gen && packet.seed == game.seed &&
            string_view(packet.sha, 64) == game.sha && packet.observed == game.tick &&
            (packet.finalized == 0 || packet.finalized == 1) &&
            packet.frames > packet.finalized && packet.frames <= windows_ + 1 &&
            (game.tick || (packet.frames == 2 && !packet.finalized)), "对局配置摘要、拍号或帧数错误");
    for (int o = 0; o < 2; ++o) {
      auto &pending = game.sides[o].pending;
      require(reader.take(packet.bytes[o]) == pending.receipt, "批次出牌回执与槽位、拍号或命令不符");
    }
    const int target = game.tick + game.requested;
    const int frames = packet.frames - packet.finalized;
    for (int j = 0; j < frames; ++j) {
      const char *frame_start = reader.data.data();
      auto frame = reader.get<Frame>();
      const bool first = packet.observed == 0 && j == 0;
      const int next_tick = packet.observed ? std::min(target, game.tick + stride_) : target;
      const bool last = j + 1 == frames;
      require(frame.count >= 1 && frame.count <= 256 && frame.queue == 0 &&
              (frame.ended == 0 || frame.ended == 1) &&
              (first ? frame.tick == 0 && !frame.ended && !frame.crowns[0] && !frame.crowns[1] :
               frame.tick > game.tick && frame.tick <= next_tick && (frame.tick == next_tick || frame.ended) &&
               frame.ended == (last && packet.finalized)), "批次推进不连续、命令残留或实体溢出");
      verify_players(game, frame);
      double potential;
      const int destroyed = field(game, frame, reader, potential);
      if (!first) {
        confirm_actions(game, frame);
        if (frame.ended) {
          require(packet.status_tick == frame.tick && packet.result == frame.result &&
                  reader.take(sizeof(Frame) + frame.count * sizeof(Object)) ==
                      string_view(frame_start, sizeof(Frame) + frame.count * sizeof(Object)), "原生终局复读不一致");
          game.result = frame.result;
          require(game.sides[0].plays && game.sides[1].plays, "缺少双方已执行动作");
        } else {
          require((!last || packet.status_tick == -1) && frame.tick < 7200, "状态与原生终局不一致");
        }
        double dt = (frame.tick - game.tick) / 5.;
        double reward = game.outcome() + beta_ * (std::pow(gamma_, dt) * potential - game.potential);
        for (int o = 0; o < 2; ++o) {
          auto &rows = game.sides[o].rows;
          if (!rows.empty()) {
            auto &row = rows.back();
            row.reward += std::pow(gamma_, row.duration) * (o ? -reward : reward);
            row.duration += dt;
          }
        }
        ++game.windows;
      }
      game.tick = frame.tick;
      game.last = frame;
      game.potential = potential;
      if (!first) {
        for (int o = 0; o < 2; ++o) {
          features(game, o, destroyed);
          auto &side = game.sides[o];
          const auto &x = input(side);
          if (!last && x.active) {
            require(!may_play(side, frame.tick), "合并等待时遗漏可能出牌的窗口");
            const double g = side.base + side.slope * (x.elixir / 100000.);
            const double logp = -std::max(0., g) - std::log1p(std::exp(-std::abs(g)));
            const float wait[] = {0, 0, float(side.value), float(logp)};
            select(game, o, wait);
          }
        }
      }
    }
    game.packets.append(start, reader.data.data() - start);
  }

  void select(Game &game, int o, const float *pick) {
    auto &side = game.sides[o];
    const auto &x = input(side);
    if (!x.active) return;
    for (int j = 0; j < 4; ++j) require(std::isfinite(pick[j]), "决策出现非有限值");
    require(pick[0] >= 0 && pick[0] < kCards && pick[0] == int(pick[0]) && pick[1] >= 0 &&
            pick[1] < kCells && pick[1] == int(pick[1]) && pick[3] <= 1e-5, "动作编号或行为概率错误");
    side.rows.emplace_back();
    auto &row = side.rows.back();
    row.board = x.board;
    row.length = x.length;
    row.elixir = x.elixir;
    std::copy_n(x.slots, 4, row.slots);
    row.card = int(pick[0]);
    row.cell = int(pick[1]);
    row.value = pick[2];
    row.logp = pick[3];
    if (!row.card) return;
    int hand = int(std::find(x.slots, x.slots + 4, row.card) - x.slots);
    require(hand < 4 && x.legal[hand][row.cell], "采样了非法牌或落点");
    std::copy_n(x.legal[hand], kCells, row.legal.begin());
    auto &p = side.pending;
    p.hand = hand;
    p.slot = game.last.players[o].hand[hand];
    const auto &card = game.last.players[o].deck[p.slot];
    p.id = card.id;
    p.vocab = row.card;
    p.cell = row.cell;
    const auto &spec = table_.at(p.id);
    const int world = o ? p.cell : 575 - p.cell;
    p.x = coordinate(world % 18, spec.width, o);
    p.y = coordinate(world / 18, spec.height, o);
    require(p.x >= 0 && p.x < 18000 && p.y >= 0 && p.y < 32000, "原生锚点越界");
    row.request = int(side.requests.size());
    side.requests.push_back({p.hand, p.id, p.x, p.y});
    p.receipt = expected_receipt(game.gen, game.tick, o, p.slot, card);
  }

 public:
  Batch(int width, int stride, int windows, Array<int> uniform, const vector<int> &seeds, const vector<string> &hashes, const vector<int> &owners,
        const Array<int> &decks, const vector<std::array<int, 4>> &specs, const vector<int> &cuts,
        Array<std::uint8_t> masks, Array<int> inputs, double gamma, double beta, std::uint64_t previous)
      : width_(width), stride_(stride), windows_(windows), uniform_(uniform), cuts_(cuts), masks_(masks), inputs_(inputs),
        gamma_(gamma), beta_(beta), generation_(previous) {
    int count = int(seeds.size());
    require(windows >= 1 && windows <= 8 && uniform_.size() == 2 * width * 1440, "等待窗口或门采样缓冲区错误");
    require(count > 0 && width >= count && width <= 32 && (stride == 5 || stride == 10 || stride == 15 ||
            stride == 20 || stride == 25 || stride == 30 || stride == 40) && hashes.size() == seeds.size() &&
            owners.size() == seeds.size() && decks.size() == count * 32 && inputs_.ndim() == 2 &&
            inputs_.shape(0) == 2 * width && inputs_.shape(1) == sizeof(Input) / sizeof(int) && inputs_.writeable() &&
            masks_.size() == kCards * 2 * 16 * kCells && std::is_sorted(cuts.begin(), cuts.end()) &&
            cuts.size() < 32 && gamma > 0 && gamma <= 1 && std::isfinite(beta), "采集配置或输入缓冲区错误");
    for (auto spec : specs) {
      require(spec[1] >= 2 && spec[1] < kCards && spec[2] >= 0 && spec[3] >= 0, "卡牌词表无效");
      table_.emplace(spec[0], Spec{spec[1], spec[2], spec[3]});
    }
    games_.resize(count);
    for (int i = 0; i < count; ++i) {
      auto &g = games_[i];
      g.seed = seeds[i];
      g.sha = hashes[i];
      require(g.sha.size() == 64 && owners[i] >= -1 && owners[i] <= 1 &&
              (owners[i] == -1) == (owners[0] == -1), "对局摘要或阵营不符");
      std::memcpy(g.decks, decks.data() + i * 32, sizeof(g.decks));
      for (int o = 0; o < 2; ++o) {
        auto &side = g.sides[o];
        side.lane = owners[i] < 0 ? 2 * i + o : (owners[i] == o ? width : 0) + i;
        side.rows.reserve(1 + kEnd / stride);
        for (auto &c : g.decks[o]) require(table_.count(c[0]), "未登记的卡牌");
      }
    }
  }

  bool consume(py::bytes payload, bool delta) {
    require(expect_reply_ && !complete_, "没有待确认请求");
    Reader reader{static_cast<string_view>(payload)};
    complete_ = true;
    string raw;
    for (auto &g : games_) {
      if (g.ended()) continue;
      if (delta) {
        // 还原后沿用完整包的所有检查，归档中没有差分依赖。
        const Packet packet = reader.get<Packet>();
        require(packet.frames > 0 && packet.frames <= windows_ + 1, "差分包帧数错误");
        raw.assign(reinterpret_cast<const char *>(&packet), sizeof(packet));
        for (int size : packet.bytes) raw.append(reader.take(size));
        for (int i = 0; i < packet.frames; ++i)
          require(g.previous.decode(reader, raw), "差分帧长度、实体数或校验值错误");
        Reader restored{raw};
        consume_game(g, restored);
        require(restored.data.empty(), "差分帧残留数据");
      } else {
        consume_game(g, reader);
      }
      complete_ &= g.ended();
    }
    require(reader.data.empty(), "批次响应末尾存在多余数据");
    expect_reply_ = false;
    return complete_;
  }

  string command(const Array<float> &picks) {
    require(!expect_reply_ && !complete_ && picks.ndim() == 2 && picks.shape(0) == 2 * width_ &&
            picks.shape(1) == 6, "没有可用的决策或输出形状不符");
    string text = "roll";
    for (auto &g : games_) {
      if (&g != &games_[0]) text += '\t';
      g.requested = g.ended() ? 0 : std::min(stride_, 7200 - g.tick);
      int mask = 0;
      if (!g.ended()) {
        for (int o = 0; o < 2; ++o) {
          auto &side = g.sides[o];
          const float *pick = picks.data() + 6 * side.lane;
          side.base = pick[4];
          side.slope = pick[5];
          side.value = pick[2];
          require(std::isfinite(side.base) && std::isfinite(side.slope) && std::isfinite(side.value),
                  "门参数或价值异常");
          select(g, o, pick);
          if (side.pending.hand >= 0) mask |= 1 << o;
        }
      }
      // 任何出牌都必须在下一决策拍回到宿主核实轮转，然后才能重新编码。
      int wake = 0;
      const bool scan = !mask && !g.ended() && windows_ > 1;
      if (scan) {
        g.requested = std::min(stride_ * windows_, 7200 - g.tick);
        for (int j = 1; j * stride_ < g.requested; ++j) {
          for (int o = 0; o < 2; ++o) {
            if (may_play(g.sides[o], g.tick + j * stride_)) wake |= 1 << (2 * (j - 1) + o);
          }
        }
      }
      auto add = [&](auto value) { text += ' '; append(text, value); };
      add(g.gen); add(g.tick); add(g.requested); add(mask);
      if (scan) { add(stride_); add(wake); }
      for (auto &side : g.sides) {
        auto &p = side.pending;
        if (p.hand >= 0) { add(p.hand); add(p.id); add(p.x); add(p.y); }
      }
    }
    expect_reply_ = true;
    return text;
  }

  py::list summaries() const {
    require(complete_ && !expect_reply_, "尚未完成全部原生对局");
    py::list result;
    for (const auto &g : games_)
      result.append(py::make_tuple(g.gen, g.tick, g.result, g.last.crowns[0], g.last.crowns[1],
                                  g.sides[0].plays, g.sides[1].plays, g.windows));
    return result;
  }

  py::bytes trace(std::size_t index) const {
    require(complete_ && !expect_reply_, "尚未完成全部原生对局");
    const Game &game = games_.at(index);
    string bytes;
    {
      py::gil_scoped_release release;
      bytes = json_lines(game);
    }
    return py::bytes(bytes);
  }

  py::tuple arrays(bool plays_only) const;
};

#include "batch_rows.inc"
}  // 匿名命名空间

PYBIND11_MODULE(cr_fl16_batch, m) {
  py::class_<Batch>(m, "Batch")
      .def(py::init<int,int,int,Array<int>,const vector<int>&,const vector<string>&,const vector<int>&,const Array<int>&,
                    const vector<std::array<int,4>>&,const vector<int>&,Array<std::uint8_t>,Array<int>,
                    double,double,std::uint64_t>())
      .def("consume", &Batch::consume, py::arg("payload"), py::arg("delta") = false)
      .def("command", &Batch::command)
      .def("summaries", &Batch::summaries)
      .def("trace", &Batch::trace)
      .def("arrays", &Batch::arrays);
}
