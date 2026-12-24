// 原生牌组的批量采集器。只消费独立训练桥实读的内存帧和回执。
// 推理输入、已执行事件和可供复核的轨迹共享一次解包，任何一局证据异常都会拒绝整个更新。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdio>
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

// 双方每路按纵深四等分，各记录存活单位数量和血量。塔单列。
using Forces = std::array<int, 2 * 2 * 4 * 2>;
struct Board {
  int tick, elapsed, hand[4], hp[6], maximum[6];
  Forces now, past;
};
static_assert(sizeof(Board) == 82 * sizeof(int));

using Special = std::array<int, 112>;
// 与 batch_field.py 共享整数布局。源行按策略视角，活实体按世界只上传一次。
// 0..19 为事件与费用，20..37 为原始塔和手牌，38..53 为技能，54..59 为索引。
struct Source {
  int length, added, elixir, cast, costs[4];
  Token tokens[2];
  int tick, elapsed, hand[4], hp[6], maximum[6];
  int skill[16];
  int owner, world, sample, destroyed, count, obstacles;
};
struct Unit { int x, y, hp, owner, width, height; };
// 设备只回传可出牌、压缩格表及实际进入策略的局势。原生回执仍独立校验。
struct Decision {
  int slots[4];
  std::uint32_t legal[4][18];
  Board board;
};
static_assert(sizeof(Source) == 60 * 4 && sizeof(Unit) == 6 * 4 && sizeof(Decision) == 158 * 4);
struct Row {
  Special extra{};
  Board board;
  int length, elixir, slots[4], card, cell, request;
  double value, logp, terminal_delay, duration;
  std::array<std::uint8_t, kCells> legal{};
};
struct Pending {
  int hand = -1, slot = -1, id = 0, vocab = 0, cell = 0, x = 0, y = 0;
  string receipt;
};
struct Side {
  vector<Token> history{Token{}};
  vector<Row> rows;
  Pending pending;
  struct Request { int hand, id, x, y; };
  vector<Request> requests;
  int plays = 0, last_tick = 0, added = 1, lane = 0;
  void event(int tick, bool own, const Pending &p, const vector<int> &cuts, bool reveal = false) {
    require(tick >= last_tick && tick <= kEnd && history.size() < kLimit, "已执行事件的时序或数量异常");
    int delta = static_cast<int>(std::lower_bound(cuts.begin(), cuts.end(), tick - last_tick) - cuts.begin());
    history.push_back({p.vocab, own ? 2 : 1, own ? p.cell + 1 : (reveal ? kCells - p.cell : 0), tick / 20, delta, int(history.size())});
    last_tick = tick;
    ++added;
    if (own) ++plays;
  }
};
struct Spec {
  int vocab = 0, width = 0, height = 0;
};
struct Tower { std::uint32_t id = 0; int max_hp = 0; };
struct Game {
  int seed, tick = 0, requested = 130, result = -2, windows = 0;
  std::uint64_t gen = 0;
  string sha;
  int decks[2][8][2];
  int forms[2][8]{};
  bool skills = false;
  Controllers controllers{};
  int world = 0, count = 0, obstacles = 0;
  int caster[2][4]{};
  int casts[2]{}, unconfirmed[2]{}, missed[2]{}, evolved[2][8]{};
  Side sides[2];
  Tower towers[6]{};
  int hp[6]{};
  Frame last{};
  string packets;
  SkillDelta changes{};
  DeltaFrame previous;
  bool ended() const { return last.ended; }
  int outcome() const { return result < 0 ? 0 : (result == 0 ? 1 : -1); }
};

#include "batch_trace.inc"

// 批次归档共享同一个只读缓冲区，压缩、校验和摘要不再逐次复制整局文本。
struct TraceBuffer {
  string bytes;
  bool matches(py::bytes raw) const {
    const auto data = static_cast<string_view>(raw);
    py::gil_scoped_release release;
    return data == bytes;
  }
};

// 每批复用同一组宿主线程。主线程也领取区间，所有线程归还后才能读写下一拍。
// 工作线程只接触已经校验过形状的原始缓冲区，异常在所有工作完成后传回 Python。
class SpanPool {
  std::mutex mutex_;
  std::condition_variable start_, done_;
  std::vector<std::thread> threads_;
  std::function<void(int)> task_;
  std::exception_ptr failure_;
  std::atomic<int> next_{0};
  int epoch_ = 0, remaining_ = 0;
  bool stopped_ = false;

  void drain() {
    try {
      for (;;) {
        const int i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= kSpanCount) return;
        task_(i);
      }
    } catch (...) {
      std::lock_guard lock(mutex_);
      if (!failure_) failure_ = std::current_exception();
    }
  }

  void worker() {
    int last = 0;
    std::unique_lock lock(mutex_);
    for (;;) {
      start_.wait(lock, [&] { return stopped_ || epoch_ != last; });
      if (stopped_) return;
      last = epoch_;
      lock.unlock();
      drain();
      lock.lock();
      if (!--remaining_) done_.notify_one();
    }
  }

public:
  void run(std::function<void(int)> task) {
    while (threads_.size() < 7) threads_.emplace_back([this] { worker(); });
    std::unique_lock lock(mutex_);
    next_ = 0;
    failure_ = nullptr;
    task_ = std::move(task);
    remaining_ = int(threads_.size());
    ++epoch_;
    lock.unlock();
    start_.notify_all();
    drain();
    lock.lock();
    done_.wait(lock, [&] { return remaining_ == 0; });
    task_ = {};
    if (failure_) std::rethrow_exception(failure_);
  }

  ~SpanPool() {
    {
      std::lock_guard lock(mutex_);
      stopped_ = true;
    }
    start_.notify_all();
    for (auto &thread : threads_) thread.join();
  }
};

enum class Rows { All, Learner };

class Batch {
  static constexpr int width_ = kSpanCount * kSpanWidth;
  bool skills_, paired_, reveal_enemy_cells_ = false, reveal_both_ = false;
  vector<Game> games_;
  vector<int> cuts_;
  Array<int> sources_, units_, decisions_;
  std::unordered_map<int, Spec> table_;
  bool expect_reply_ = true, complete_ = false;
  std::uint64_t generation_;
  std::unique_ptr<SpanPool> pool_;
  std::array<string, kSpanCount> commands_;
  Source *source_;
  Unit *units_data_;
  int *decision_;
  int decision_words_;

  void verify_players(const Game &game, const Frame &frame) {
    for (int o = 0; o < 2; ++o) {
      const Player &p = frame.players[o];
      require(p.high == 0 && p.low == unsigned(o + 1) && p.elixir >= 0 && p.elixir <= 100000 &&
              p.cycle_count >= 0 && p.cycle_count <= 8, "批次玩家、圣水或轮转错误");
      unsigned seen = 0;
      for (int i = 0; i < 8; ++i) {
        const auto &c = p.deck[i];
        require(c.id == game.decks[o][i][0] && c.level == game.decks[o][i][1] &&
                c.command == c.id && ((c.parameter & 15) == 0 || (c.parameter & 15) == unsigned(game.forms[o][i])) &&
                ((c.parameter >> 22) & 63) == unsigned(i + 1), "牌组身份、选择槽位、形态或等级变化");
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
  int field(Game &game, const Frame &frame, Reader &reader) {
    constexpr int xs[] = {9000, 3500, 14500}, ys[] = {3000, 6500, 6500};
    int hp[6]{}, seen = 0;
    game.count = game.obstacles = 0;
    std::memset(game.caster, 0, sizeof(game.caster));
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
        if (skills_ && (obj.owner == 0 || obj.owner == 1)) {
          const auto &a = game.controllers.side[obj.owner];
          if (a.count == 1 && obj.id == a.members[0] && obj.gid == a.character) {
            auto *c = game.caster[obj.owner];
            c[0] = obj.x; c[1] = obj.y; c[2] = obj.hp; c[3] = obj.max_hp;
          }
        }
        const auto it = table_.find(obj.card);
        const bool obstacle = it != table_.end() && it->second.width;
        if (!obstacle && obj.owner != 0 && obj.owner != 1) continue;
        // 建筑排在前面。无阵营的障碍仍参与碰撞，但不计入任一方兵力。
        auto unit = [&](int i) -> Unit & {
          return units_data_[((i / 16) * width_ + game.world) * 16 + i % 16];
        };
        unit(game.count) = {obj.x, obj.y, obj.hp, obj.owner, obstacle ? it->second.width : 0,
                            obstacle ? it->second.height : 0};
        if (obstacle) std::swap(unit(game.count), unit(game.obstacles++));
        ++game.count;
      }
    }
    if (!frame.tick) require(seen == 63, "缺少首帧六塔");
    std::copy_n(hp, 6, game.hp);
    int destroyed = 0;
    for (int i = 0; i < 6; ++i) {
      if (i % 3 && !hp[i]) destroyed |= 1 << (2 * (i / 3) + i % 3 - 1);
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
    }
    return hp[0] && hp[3] ? destroyed : -1;
  }

  static int coordinate(int cell, int dimension, int owner) {
    // 偶数边长的固定建筑采用原生整格锚点，其余实体与法术使用格心。
    return cell * 1000 + 500 + (dimension && dimension % 2 == 0 ? (owner ? -500 : 500) : 0);
  }

  void stage(Game &game, int o, int destroyed) {
    auto &side = game.sides[o];
    auto &x = source_[side.lane];
    x = {};
    if (game.ended() || game.tick >= kEnd || destroyed < 0) return;
    const auto &p = game.last.players[o];
    x.length = int(side.history.size());
    x.added = std::max(1, side.added);
    require(x.added <= 2 && x.added <= x.length, "新增事件数量错误");
    for (int i = 0; i < x.added; ++i) x.tokens[i] = side.history[x.length - x.added + i];
    side.added = 0;
    x.elixir = p.elixir;
    x.tick = game.tick;
    x.elapsed = game.tick - side.last_tick;
    x.owner = o;
    x.world = game.world;
    x.sample = game.windows - 1;
    x.destroyed = destroyed;
    x.count = game.count;
    x.obstacles = game.obstacles;
    for (int i = 0; i < 6; ++i) {
      x.hp[i] = game.hp[i];
      x.maximum[i] = game.towers[i].max_hp;
    }
    if (skills_) {
      auto &e = x.skill;
      const auto &a = game.controllers.side[o];
      for (int i = 0; i < 3; ++i)
        if (game.forms[o][i]) e[4+i] = table_.at(p.deck[i].id).vocab;
      e[7] = a.slot < 0 ? -1 : a.state;
      e[8] = a.charges;
      std::copy_n(game.caster[o], 4, e + 9);
      e[13] = a.cost;
      e[14] = a.remaining;
      x.cast = e[15] = a.ready(p.elixir) && e[12] > 0;
    }
    for (int slot = 0; slot < 4; ++slot) {
      int ds = p.hand[slot];
      if (ds == -1) continue;
      const auto &card = p.deck[ds];
      x.hand[slot] = table_.at(card.id).vocab;
      x.costs[slot] = int(card.parameter >> 28) * 10000;
      if (skills_) x.skill[slot] = card.parameter & 15;
    }
  }

  void confirm_actions(Game &game, const Frame &frame) {
    for (int o = 0; o < 2; ++o) {
      auto &p = game.sides[o].pending;
      if (p.vocab == 1) {
        const auto &a = game.controllers.side[o];
        const auto &before = game.last.players[o];
        // 入队与实际发动分开统计。动作始终按采样概率计入 PPO，绝不替玩家补发。
        const bool depleted = a.count == 1 && a.members[0] == unsigned(p.id) && a.charges == 0;
        if (before.elixir - frame.players[o].elixir > 20000 && depleted)
          ++game.casts[o];
        else {
          ++game.unconfirmed[o];
          static std::atomic<int> reported{0};
          if (++reported <= 6)
            std::fprintf(stderr, "技能尚未证实 %d %d %d %d %d %d %u %d %d %d\n", game.seed, game.tick, o, before.elixir, frame.players[o].elixir,
                      p.id, a.members[0], a.state, a.charges, a.slot);
        }
        p = {};
        continue;
      }
      if (p.hand < 0) continue;
      if (skills_ && frame.players[o].hand[p.hand] == p.slot) {
        ++game.missed[o];
        static std::atomic<int> reported{0};
        if (++reported <= 6) std::fprintf(stderr, "普通出牌未轮转 %d %d %d %d %d %d\n",game.seed,game.tick,o,p.id,p.x,p.y);
        p = {};
        continue;
      }
      if ((game.last.players[o].deck[p.slot].parameter & 15) == 1) ++game.evolved[o][p.slot];
      require(frame.players[o].hand[p.hand] != p.slot, "命令已入队但手牌未轮转");
      // 仅传递已经执行且轮转核验通过的公开出牌。另一侧视角旋转 180 度。
      for (int view = 0; view < 2; ++view) {
        const bool reveal = reveal_enemy_cells_ && (!paired_ || reveal_both_ || game.sides[view].lane >= width_);
        game.sides[view].event(game.tick + 1, o == view, p, cuts_, reveal);
      }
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
            (game.tick ? packet.frames == 1 + packet.finalized : packet.frames == 2 && !packet.finalized), "对局配置摘要、拍号或帧数错误");
    for (int o = 0; o < 2; ++o) {
      auto &pending = game.sides[o].pending;
      require(reader.take(packet.bytes[o]) == pending.receipt, "批次出牌回执与槽位、拍号或命令不符");
    }
    const int target = game.tick + game.requested;
    const int frames = packet.frames - packet.finalized;
    for (int j = 0; j < frames; ++j) {
      const char *frame_start = reader.data.data();
      if (skills_) game.controllers = reader.get<Controllers>();
      auto frame = reader.get<Frame>();
      const bool first = packet.observed == 0 && j == 0;
      const bool last = j + 1 == frames;
      require(frame.count >= 1 && frame.count <= 256 && frame.queue == 0 &&
              (frame.ended == 0 || frame.ended == 1) &&
              (first ? frame.tick == 0 && !frame.ended && !frame.crowns[0] && !frame.crowns[1] :
               frame.tick == target &&
               frame.ended == (last && packet.finalized)), "批次推进不连续、命令残留或实体溢出");
      verify_players(game, frame);
      const int destroyed = field(game, frame, reader);
      if (!first) {
        confirm_actions(game, frame);
        if (frame.ended) {
          require(packet.status_tick == frame.tick && packet.result == frame.result &&
                  reader.take(reader.data.data() - frame_start) ==
                      string_view(frame_start, sizeof(Frame) + frame.count * sizeof(Object) + (skills_ ? sizeof(Controllers) : 0)), "原生终局复读不一致");
          game.result = frame.result;
          require(game.sides[0].plays && game.sides[1].plays, "缺少双方已执行动作");
        } else {
          require((!last || packet.status_tick == -1) && frame.tick < 7200, "状态与原生终局不一致");
        }
        double dt = (frame.tick - game.tick) / 5.;
        for (int o = 0; o < 2; ++o) {
          auto &rows = game.sides[o].rows;
          if (!rows.empty()) {
            auto &row = rows.back();
            if (frame.ended) row.terminal_delay = row.duration;
            row.duration += dt;
          }
        }
        ++game.windows;
      }
      game.tick = frame.tick;
      game.last = frame;
      if (!first) for (int o = 0; o < 2; ++o) stage(game, o, destroyed);
    }
    game.packets.append(start, reader.data.data() - start);
  }

  void select(Game &game, int o, const float *pick) {
    auto &side = game.sides[o];
    const auto &x = source_[side.lane];
    if (!x.length) return;
    const auto *data = decision_ + side.lane * decision_words_;
    const auto &view = *reinterpret_cast<const Decision *>(data);
    bool active = x.cast;
    for (int i = 0; i < 4; ++i) {
      const int card = view.slots[i];
      require(!card || (card == x.hand[i] && x.costs[i] <= x.elixir), "设备返回了不可用的手牌");
      active |= card != 0;
    }
    require(view.board.tick == game.tick && view.board.elapsed == x.elapsed, "设备局面与当前拍不一致");
    if (!active) return;
    for (int j = 0; j < 4; ++j) require(std::isfinite(pick[j]), "决策出现非有限值");
    require(pick[0] >= 0 && pick[0] < kCards && pick[0] == int(pick[0]) && pick[1] >= 0 &&
            pick[1] < kCells && pick[1] == int(pick[1]) && pick[3] <= 1e-5, "动作编号或行为概率错误");
    side.rows.emplace_back();
    auto &row = side.rows.back();
    row.board = view.board;
    if (skills_) std::copy_n(data + sizeof(Decision) / 4, 112, row.extra.begin());
    row.length = x.length;
    row.elixir = x.elixir;
    std::copy_n(view.slots, 4, row.slots);
    row.card = int(pick[0]);
    row.cell = int(pick[1]);
    row.value = pick[2];
    row.logp = pick[3];
    if (!row.card) return;
    if (row.card == 1) {
      auto &p = side.pending;
      require(skills_ && row.extra[15] && !row.cell, "没有唯一合法的施法者");
      p.vocab = 1;
      p.id = game.controllers.side[o].members[0];
      row.request = int(side.requests.size());
      side.requests.push_back({-1, p.id, 0, 0});
      write_parts(p.receipt, R"({"ok":true,"async":true,"executeTick":)", game.tick+1,
                  R"(,"queuedTick":)", game.tick, R"(,"generation":)", game.gen, R"(,"owner":)", o, "}");
      return;
    }
    int hand = int(std::find(view.slots, view.slots + 4, row.card) - view.slots);
    require(hand < 4, "采样了非法牌");
    for (int i = 0; i < kCells; ++i)
      row.legal[i] = (view.legal[hand][i / 32] >> (i % 32)) & 1U;
    require(row.legal[row.cell], "采样了非法落点");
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
  Batch(const vector<int> &seeds, const vector<string> &hashes, const vector<int> &owners,
        const Array<int> &decks, const vector<std::array<int, 4>> &specs, const vector<int> &cuts,
        Array<int> sources, Array<int> units, Array<int> decisions, std::uint64_t previous)
      : cuts_(cuts), sources_(sources), units_(units), decisions_(decisions),
        generation_(previous) {
    int count = int(seeds.size());
    skills_ = decks.ndim() == 4 && decks.shape(3) == 3;
    require(count == width_, "原生博弈要求单批 1024 局");
    require(hashes.size() == seeds.size() &&
            owners.size() == seeds.size() && decks.size() == count * (skills_ ? 48 : 32) &&
            sources_.ndim() == 2 && sources_.shape(0) == 2 * width_ && sources_.shape(1) == 60 && sources_.writeable() &&
            units_.ndim() == 4 && units_.shape(0) == 16 && units_.shape(1) == width_ &&
            units_.shape(2) == 16 && units_.shape(3) == 6 && units_.writeable() &&
            decisions_.ndim() == 2 && decisions_.shape(0) == 2 * width_ && decisions_.shape(1) == 158 + (skills_ ? 112 : 0) &&
            decisions_.writeable() && std::is_sorted(cuts.begin(), cuts.end()) &&
            cuts.size() < 32, "采集配置或设备局面缓冲区错误");
    source_ = reinterpret_cast<Source *>(sources_.mutable_data());
    units_data_ = reinterpret_cast<Unit *>(units_.mutable_data());
    decision_ = decisions_.mutable_data();
    decision_words_ = int(decisions_.shape(1));
    for (auto spec : specs) {
      require(spec[1] >= 2 && spec[1] < kCards && spec[2] >= 0 && spec[3] >= 0, "卡牌词表无效");
      table_.emplace(spec[0], Spec{spec[1], spec[2], spec[3]});
    }
    paired_ = owners[0] >= 0;
    games_.resize(count);
    for (int i = 0; i < count; ++i) {
      auto &g = games_[i];
      g.world = i;
      g.seed = seeds[i];
      g.sha = hashes[i];
      require(g.sha.size() == 64 && owners[i] >= -1 && owners[i] <= 1 &&
              (owners[i] == -1) == (owners[0] == -1), "对局摘要或阵营不符");
      g.skills = skills_;
      // 满宽长局预留虚拟空间，减少每个窗口内复制全部历史包的次数。
      if (skills_) g.packets.reserve(2 * 1024 * 1024);
      if (skills_) {
        for (int o = 0; o < 2; ++o) for (int j = 0; j < 8; ++j) {
          const int *src = decks.data() + (16*i + 8*o + j)*3;
          g.decks[o][j][0] = src[0]; g.decks[o][j][1] = src[1];
          g.forms[o][j] = src[2];
          require(!src[2] || ((j == 0 || j == 2) && src[2] == 1) ||
                  (j == 1 && src[2] == 2 && src[0] == 26000014), "不支持的特殊槽");
        }
      } else std::memcpy(g.decks, decks.data() + i * 32, sizeof(g.decks));
      for (int o = 0; o < 2; ++o) {
        auto &side = g.sides[o];
        side.lane = owners[i] < 0 ? 2 * i + o : (owners[i] == o ? width_ : 0) + i;
        side.rows.reserve(kEnd - 130);
        for (auto &c : g.decks[o]) require(table_.count(c[0]), "未登记的卡牌");
      }
    }
  }

  void decode(Reader &reader, int begin, int end) {
    string raw;
    for (int i = begin; i < end; ++i) {
      auto &g = games_[i];
      if (g.ended()) continue;
      // 还原后沿用完整包的所有检查，归档中没有差分依赖。
      Packet packet;
      if (skills_) require(g.changes.header.decode(reader, packet), "批次包头差分校验失败");
      else packet = reader.get<Packet>();
      require(packet.frames > 0 && packet.frames <= 2, "差分包帧数错误");
      raw.assign(reinterpret_cast<const char *>(&packet), sizeof(packet));
      for (int size : packet.bytes) raw.append(reader.take(size));
      for (int i = 0; i < packet.frames; ++i) {
        if (skills_) {
          Controllers controllers;
          require(g.changes.controllers.decode(reader, controllers), "技能差分校验失败");
          raw.append(reinterpret_cast<const char *>(&controllers), sizeof(controllers));
        }
        require(g.previous.decode(reader, raw), "差分帧长度、实体数或校验值错误");
      }
      Reader restored{raw};
      consume_game(g, restored);
      require(restored.data.empty(), "差分帧残留数据");
    }
  }

  bool consume_indexed(py::bytes payload) {
    require(expect_reply_ && !complete_ && games_.size() == kSpanCount * kSpanWidth,
            "没有待确认的满批请求");
    Reader reader{static_cast<string_view>(payload)};
    auto index = reader.get<BatchIndex>();
    std::array<string_view, kSpanCount> spans;
    for (int i = 0; i < kSpanCount; ++i) spans[i] = reader.take(index.bytes[i]);
    require(reader.data.empty(), "分段长度未覆盖整批响应");
    auto unpack = [&](int i) {
      Reader part{spans[i]};
      decode(part, i * kSpanWidth, (i + 1) * kSpanWidth);
      require(part.data.empty(), "分段有多余的原生数据");
    };
    // 首次按原顺序绑定全局递增代号。之后各段只访问各自的历史、输入行和差分缓冲。
    if (!games_.front().gen || static_cast<string_view>(payload).size() <= 32768) {
      for (int i = 0; i < kSpanCount; ++i) unpack(i);
    } else {
      if (!pool_) pool_ = std::make_unique<SpanPool>();
      pool_->run(unpack);
    }
    expect_reply_ = false;
    complete_ = std::all_of(games_.begin(), games_.end(), [](const Game &g) { return g.ended(); });
    return complete_;
  }

  void encode(string &text, const float *scores, int begin, int end) {
    for (int i = begin; i < end; ++i) {
      auto &g = games_[i];
      if (&g != &games_[0]) text += '\t';
      g.requested = g.ended() ? 0 : 1;
      int mask = 0;
      if (!g.ended()) {
        for (int o = 0; o < 2; ++o) {
          auto &side = g.sides[o];
          const float *pick = scores + 6 * side.lane;
          require(std::isfinite(pick[4]) && std::isfinite(pick[5]) && std::isfinite(pick[2]),
                  "门参数或价值异常");
          select(g, o, pick);
          if (side.pending.vocab) mask |= 1 << o;
        }
      }
      auto add = [&](auto value) { text += ' '; append(text, value); };
      add(g.gen); add(g.tick); add(g.requested); add(mask);
      for (auto &side : g.sides) {
        auto &p = side.pending;
        if (p.vocab) { add(p.hand); add(p.id); add(p.x); add(p.y); }
      }
    }
  }

  string command(const Array<float> &picks) {
    require(!expect_reply_ && !complete_ && picks.ndim() == 2 && picks.shape(0) == 2 * width_ &&
            picks.shape(1) == 6, "没有可用的决策或输出形状不符");
    const float *scores = picks.data();
    string text = "roll";
    if (pool_) {
      pool_->run([&](int i) {
        commands_[i].clear();
        encode(commands_[i], scores, i * kSpanWidth, (i + 1) * kSpanWidth);
      });
      for (const auto &span : commands_) text += span;
    } else {
      encode(text, scores, 0, int(games_.size()));
    }
    expect_reply_ = true;
    return text;
  }

  void expose_opponent_cells(bool both = false) {
    require(!skills_ && games_.front().gen == 0 && expect_reply_, "只允许在普通对局开局前开启公开敌方落点");
    reveal_enemy_cells_ = true;
    reveal_both_ = both;
  }

  py::list skill_counts() const {
    require(skills_ && complete_ && !expect_reply_, "技能批次未完成");
    py::list counts;
    for (const auto &g : games_)
      for (int o = 0; o < 2; ++o)
        counts.append(py::make_tuple(g.casts[o], g.evolved[o][0], g.evolved[o][2], g.unconfirmed[o], g.missed[o]));
    return counts;
  }

  py::list summaries() const {
    require(complete_ && !expect_reply_, "尚未完成全部原生对局");
    py::list result;
    for (const auto &g : games_)
      result.append(py::make_tuple(g.gen, g.tick, g.result, g.last.crowns[0], g.last.crowns[1],
                                  g.sides[0].plays, g.sides[1].plays, g.windows));
    return result;
  }

  TraceBuffer trace_buffer(std::size_t index, string header) const {
    require(complete_ && !expect_reply_, "尚未完成全部原生对局");
    const Game &game = games_.at(index);
    py::gil_scoped_release release;
    return {json_lines(game, std::move(header))};
  }

  py::tuple rows(Rows mode) const;
};

#include "batch_rows.inc"
}  // 匿名命名空间

PYBIND11_MODULE(cr_fl16_batch, m) {
  py::class_<TraceBuffer>(m, "TraceBuffer", py::buffer_protocol())
      .def_buffer([](TraceBuffer &trace) {
        return py::buffer_info(trace.bytes.data(), 1, "B", 1,
                               {static_cast<py::ssize_t>(trace.bytes.size())}, {1}, true);
      })
      .def("matches", &TraceBuffer::matches);
  py::class_<Batch>(m, "Batch")
      .def(py::init<const vector<int>&,const vector<string>&,const vector<int>&,const Array<int>&,
                    const vector<std::array<int,4>>&,const vector<int>&,Array<int>,Array<int>,Array<int>,
                    std::uint64_t>())
      .def("consume_indexed", &Batch::consume_indexed)
      .def("command", &Batch::command)
      .def("expose_opponent_cells", &Batch::expose_opponent_cells, py::arg("both") = false)
      .def("skill_counts", &Batch::skill_counts)
      .def("summaries", &Batch::summaries)
      .def("trace_buffer", &Batch::trace_buffer)
      .def("all_rows", [](const Batch &batch) { return batch.rows(Rows::All); })
      .def("learner_rows", [](const Batch &batch) { return batch.rows(Rows::Learner); });
}
