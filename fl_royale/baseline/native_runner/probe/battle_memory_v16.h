#pragma once

constexpr std::int32_t kPlayerCount = 2;
constexpr std::int32_t kMaxDeckCards = 16;
constexpr std::int32_t kMaxHandCards = 8;
constexpr std::int32_t kMaxCycleCards = 16;
constexpr std::int32_t kMaxObjectComponents = 32;
constexpr std::int32_t kMaxObservedObjects = 256;
constexpr std::int32_t kLiveCommandAgeTicks = 20;

struct LibgString {
  std::int32_t cached_unicode_length = -1;
  std::int32_t byte_length = 0;
  union {
    char inline_bytes[8];
    const char *pointer;
  } storage = {};
};
static_assert(sizeof(LibgString) == 16);

struct NativeVectorView {
  void *data = nullptr;
  std::int32_t capacity = 0;
  std::int32_t count = 0;
};

struct NativeCardSelection {
  void *card_data = nullptr;
  void *secondary_data = nullptr;
  std::uint32_t packed = 0;
  std::uint32_t padding = 0;
};
static_assert(sizeof(NativeCardSelection) == 24);

struct ReadableRange {
  std::uintptr_t start = 0;
  std::uintptr_t end = 0;
};

// 一个工作线程独占下标缓存。每个推进窗口重新绑定本次只读映射，未命中仍走加锁刷新。
struct RangeCache {
  const std::vector<ReadableRange> *ranges = nullptr;
  std::size_t hints[64]{};
};
#if defined(FIRSTLIGHT_PPO)
thread_local RangeCache g_training_cache;
#endif
std::mutex g_maps_mutex;
std::vector<ReadableRange> g_readable_ranges;
std::int64_t g_maps_refreshed_ns = 0;

std::int64_t monotonic_now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::int64_t>(ts.tv_sec) * 1000000000LL + static_cast<std::int64_t>(ts.tv_nsec);
}

void refresh_readable_ranges_locked() {
  g_readable_ranges.clear();
  FILE *maps = std::fopen("/proc/self/maps", "r");
  if (!maps) return;
#if defined(FIRSTLIGHT_PPO)
  // 增大映射文件的读取缓冲区，避免重复的小块系统调用。
  char io_buffer[32768];
  std::setvbuf(maps, io_buffer, _IOFBF, sizeof(io_buffer));
#endif
  char line[512]{};
  while (std::fgets(line, sizeof(line), maps)) {
    unsigned long long start = 0, end = 0;
#if defined(FIRSTLIGHT_PPO)
    const char *limit = line + std::strlen(line);
    const auto first = std::from_chars(line, limit, start, 16);
    if (first.ec != std::errc() || first.ptr >= limit || *first.ptr != '-') continue;
    const auto second = std::from_chars(first.ptr + 1, limit, end, 16);
    if (second.ec == std::errc() && limit - second.ptr >= 2 && second.ptr[0] == ' ' && second.ptr[1] == 'r') {
#else
    char perms[8]{};
    if (std::sscanf(line, "%llx-%llx %7s", &start, &end, perms) == 3 && perms[0] == 'r') {
#endif
      const auto s = static_cast<std::uintptr_t>(start);
      const auto e = static_cast<std::uintptr_t>(end);
      if (!g_readable_ranges.empty() && g_readable_ranges.back().end == s) {
        g_readable_ranges.back().end = e;
      } else {
        g_readable_ranges.push_back({s, e});
      }
    }
  }
  std::fclose(maps);
  g_maps_refreshed_ns = monotonic_now_ns();
}

bool range_in_cache(std::uintptr_t begin, std::uintptr_t end, const std::vector<ReadableRange> &ranges) {
  auto it = std::upper_bound(ranges.begin(), ranges.end(), begin,
                             [](std::uintptr_t value, const ReadableRange &r) { return value < r.start; });
  if (it == ranges.begin()) return false;
  --it;
  return begin >= it->start && end <= it->end;
}

struct Readable {
  RangeCache *cache = nullptr;
  bool operator()(const void *address, std::size_t size) const;
};

bool Readable::operator()(const void *address, std::size_t size) const {
  if (!address || size == 0) return false;
  // Android ARM64 堆指针的最高字节可带标签，/proc/self/maps 只记录虚拟地址。
  // 仅在查表时去标签，解引用和释放仍使用引擎给出的原指针。
  constexpr std::uintptr_t kAddressMask = UINTPTR_MAX >> 8;
  const auto begin = reinterpret_cast<std::uintptr_t>(address) & kAddressMask;
  if (begin < 0x10000u || begin > UINTPTR_MAX - size) return false;
  const auto end = begin + size;
#if defined(FIRSTLIGHT_PPO)
  if (cache && cache->ranges) {
    // 仅缓存下标。每次都用本次推进的映射重新核对边界，换批或堆扩容后不会沿用旧地址。
    auto &index = cache->hints[(begin >> 14) & 63];
    const auto &ranges = *cache->ranges;
    if (index < ranges.size() && begin >= ranges[index].start && end <= ranges[index].end) return true;
    auto it = std::upper_bound(ranges.begin(), ranges.end(), begin,
                               [](std::uintptr_t value, const ReadableRange &r) { return value < r.start; });
    if (it != ranges.begin() && end <= (--it)->end) {
      index = static_cast<std::size_t>(it - ranges.begin());
      return true;
    }
  }
#endif
  std::lock_guard<std::mutex> lock(g_maps_mutex);
  const auto now = monotonic_now_ns();
  if (g_maps_refreshed_ns != 0 && now - g_maps_refreshed_ns < 150000000LL) {
    if (range_in_cache(begin, end, g_readable_ranges)) return true;
  }
  // 未命中或超时时立即刷新，避免新堆分配被误判不可读
  refresh_readable_ranges_locked();
  return range_in_cache(begin, end, g_readable_ranges);
}

// 批量内存采集显式传递同一校验器，避免逐字段访问 Android 模拟线程局部存储。
Readable current_readable() {
#if defined(FIRSTLIGHT_PPO)
  return {&g_training_cache};
#else
  return {};
#endif
}

bool process_range_is_readable(const void *address, std::size_t size) {
  return current_readable()(address, size);
}

template <typename T> T read_field(const void *object, std::size_t offset) {
  T value{};
  std::memcpy(&value, static_cast<const std::uint8_t *>(object) + offset, sizeof(T));
  return value;
}

template <typename T> void write_field(void *object, std::size_t offset, const T &value) {
  std::memcpy(static_cast<std::uint8_t *>(object) + offset, &value, sizeof(T));
}

bool read_native_vector(const void *owner, std::size_t offset, std::int32_t max_count, NativeVectorView *out, Readable readable = current_readable()) {
  if (!owner || !out || !readable(static_cast<const std::uint8_t *>(owner) + offset, 16)) {
    return false;
  }
  NativeVectorView view;
  view.data = read_field<void *>(owner, offset);
  view.capacity = read_field<std::int32_t>(owner, offset + 8);
  view.count = read_field<std::int32_t>(owner, offset + 12);
  if (view.count < 0 || view.capacity < view.count || view.capacity > max_count) return false;
  if (view.count > 0 && !view.data) return false;
  *out = view;
  return true;
}

bool initialize_libg_string(const char *text, LibgString *out) {
  if (!text || !out) return false;
  const std::size_t len = std::strlen(text);
  if (len > static_cast<std::size_t>(INT32_MAX)) return false;
  *out = {};
  out->cached_unicode_length = -1;
  out->byte_length = static_cast<std::int32_t>(len);
  if (len < sizeof(out->storage.inline_bytes)) {
    std::memcpy(out->storage.inline_bytes, text, len);
    out->storage.inline_bytes[len] = '\0';
  } else {
    out->storage.pointer = text;
  }
  return true;
}

bool read_bounded_libg_string_utf8(const void *str_obj, char *out, std::size_t out_size, std::size_t *len_out, Readable readable = current_readable()) {
  if (!str_obj || !out || out_size < 2 || !len_out || !readable(str_obj, sizeof(LibgString))) {
    return false;
  }
  const std::int32_t len = read_field<std::int32_t>(str_obj, 4);
  if (len <= 0 || len > 128 || static_cast<std::size_t>(len) >= out_size) return false;
  const char *data = (len < 8) ? (static_cast<const char *>(str_obj) + 8) : read_field<const char *>(str_obj, 8);
  if (!readable(data, static_cast<std::size_t>(len))) return false;
  std::memcpy(out, data, static_cast<std::size_t>(len));
  out[len] = '\0';
  *len_out = static_cast<std::size_t>(len);
  return true;
}

struct LocalCommand {
  std::uint64_t generation = 0;
  int observed = -1;
  int due = -1;
  int hand = -1;
  int owner = 1;
  int expected_card = 0;
  int x = 0;
  int y = 0;
  int object_index = 0;
  int secondary_index = 0;
  bool ability = false;
  bool complete = false;
  std::atomic<bool> cancelled{false};
  std::string result;
};
