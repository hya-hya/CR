// Firstlight 离线对战 16.635.1 ARM64 原生探针（com.firstlight.offline）。
// 仅面向已实锤的 16.635.1 libg.so（Build ID: 179ac4bd38c205bc5041d372a79f1c2f929b1c30）。
// 设计原则：
//   1. 所有游戏状态仅从引擎进程内存读取，绝不触碰任何视觉/帧缓冲通道；
//   2. 主场景只在游戏主线程读写，独立训练世界按同步屏障独占，JNI 与推理线程只经邮箱交互；
//   3. 每条 inline hook 均校验 16 字节入口指令指纹，不匹配即拒绝安装。

#include "battle_picker_bridge.h"
#include "local_card_catalog_v16.inc"
#include "probe_json.h"

#include <android/log.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <elf.h>
#include <jni.h>
#include <link.h>
#include <sys/un.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#if defined(FIRSTLIGHT_PPO)
#include <sys/inotify.h>
#include <thread>
#endif
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <charconv>
#include <string_view>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifndef FIRSTLIGHT_PACKAGE_NAME
#define FIRSTLIGHT_PACKAGE_NAME "com.firstlight.offline"
#endif

// native_call_arm64.S 中的 AArch64 SRET(x8) 调用桥
extern "C" void cr_call_logic_command_parse(void *json_object, void *command_context, void **result, void *target);
extern "C" void cr_call_state_snapshot(void *manager, void **result, void *target);
extern "C" void cr_call_card_selection_build(void *battle_deck_slot, void *player, int alternate, void *result,
                                             void *target);
// 满足 native_call_arm64.S 中 cr_combat_heal_entry 的链接占位（16.635.1 不安装战斗治疗 hook）
extern "C" void cr_combat_heal_bridge(void *, int, int, void *, int, int, int, void *, void *, void *) {}

namespace {

constexpr const char *kLogTag = "FirstlightProbeV16";
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, kLogTag, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, kLogTag, __VA_ARGS__)

// ============================================================================
// 1. 16.635.1 ARM64 libg.so 实锤偏移与指纹表
// ============================================================================

constexpr const char *kExpectedLibgBuildId = "179ac4bd38c205bc5041d372a79f1c2f929b1c30";

// Waydroid libndk_translation 转译环境 SHA256 初始化绕过（bl 0x7e62fc -> nop）
constexpr std::uintptr_t kTranslatedSha256CallOffset = 0x00da35b0;
constexpr std::uint32_t kTranslatedSha256CallOrig = 0x97e90b53u;
constexpr std::uint32_t kAarch64Nop = 0xd503201fu;

// C++ 堆分配（走 libg 自身 PLT，保证内存生命周期与引擎一致）
constexpr std::uintptr_t kOperatorNewOffset = 0x0198db50;
constexpr std::uintptr_t kOperatorDeleteOffset = 0x0198db60;

// GameMode / ReplayManager / GameApp
constexpr std::uintptr_t kGameAppReloadOffset = 0x007c74b0;
constexpr std::uintptr_t kGameAppPendingEventSetterOffset = 0x007c79d8;
constexpr std::uintptr_t kReplayManagerGetterOffset = 0x00da0658;
constexpr std::uintptr_t kGameModeUpdateOffset = 0x00da1a80;
constexpr std::uintptr_t kControllerTransitionOffset = 0x00da1e0c;
constexpr std::uintptr_t kGameModeSetNextOffset = 0x00da20b8;
constexpr std::uintptr_t kBattleSetupOffset = 0x00da21ec;
constexpr std::uintptr_t kGameModeClearPendingOffset = 0x00da2460;
constexpr std::uintptr_t kReplayBattleClientGetterOffset = 0x00d9833c;
constexpr std::uintptr_t kReplayBattleClientProfileOffset = 0x00d9d260;

// Content / Context / LogicData / TileMap
constexpr std::uintptr_t kGameStateContextAOffset = 0x00878c00;
constexpr std::uintptr_t kGameStateContextRootSlotOffset = 0x01b61d00;
constexpr std::size_t kContentPostProcessReadyOffset = 0x720;
constexpr std::uintptr_t kGameStateContextBOffset = 0x00ff253c;
constexpr std::uintptr_t kLogicDataByGlobalIdOffset = 0x00efd690;
constexpr std::uintptr_t kLogicDataGetNameOffset = 0x00eeee9c;
constexpr std::uintptr_t kLocationTileMapEnsureOffset = 0x008ae750;
constexpr std::uintptr_t kLocationTileMapLookupOffset = 0x00f2edec;

// GameStateManager（16.635.1 对象大小 0x240，cmd_ctx 在 +0x210）
constexpr std::size_t kGameStateManagerSize = 0x240;
constexpr std::size_t kManagerCommandContextOffset = 0x210;
constexpr std::uintptr_t kGameStateConstructorOffset = 0x011d1e68;
constexpr std::uintptr_t kGameStateSetupOffset = 0x011d225c;
constexpr std::uintptr_t kGameStateDestroyOffset = 0x011d2388;
constexpr std::uintptr_t kGameStateBaseDestroyOffset = 0x009fe0b0;
constexpr std::uintptr_t kGameStateLoadOffset = 0x011d2dc4;
constexpr std::uintptr_t kGameStateStepOffset = 0x011d3174;
constexpr std::uintptr_t kGameStateTickOffset = 0x011d32f0;
constexpr std::uintptr_t kLocalAuthorityOffset = 0x011d403c;
constexpr std::uintptr_t kChannelDecodeSnapshotOffset = 0x00dec9d0;
constexpr std::uintptr_t kWorldSetStateOffset = 0x00e18fe4;
constexpr std::uintptr_t kStateSnapshotOffset = 0x00bb3ac4;
constexpr std::uintptr_t kStateSnapshotDeleteOffset = 0x011ccee8;

// JSON / ByteStream / Command / CardSelection / Messaging
constexpr std::uintptr_t kJsonParseOffset = 0x0139f838;
constexpr std::uintptr_t kJsonMemberFindOffset = 0x00c40d68;
constexpr std::uintptr_t kByteStreamCtorCapOffset = 0x01397250;
constexpr std::uintptr_t kByteStreamCtorBufOffset = 0x013972b4;
constexpr std::uintptr_t kByteStreamDtorOffset = 0x013973e4;
constexpr std::uintptr_t kByteStreamFlipReadOffset = 0x01397578;
constexpr std::uintptr_t kLogicCommandParseOffset = 0x00e553e4;
constexpr std::uintptr_t kLogicCommandAppendOffset = 0x00e5443c;
constexpr std::uintptr_t kCardDeployExecuteOffset = 0x00e55efc;
constexpr std::uintptr_t kAbilityExecuteOffset = 0x00e57df4;
constexpr std::uintptr_t kCardSelectionBuildOffset = 0x00f671a0;
constexpr std::uintptr_t kMessagingGlobalSlotOffset = 0x01b728b8;
constexpr std::uintptr_t kMessagingSetAccountIdOffset = 0x00bb33ec;

// 离线大厅 Home / Profile / Collection / Deck / DeckStorage / UI
constexpr std::uintptr_t kHomeModeUpdateOffset = 0x00cbaef8;
constexpr std::uintptr_t kMainBattlePageClickOffset = 0x00cd5ed4;
constexpr std::uintptr_t kBadConnectionShowOffset = 0x008e5b28;
constexpr std::size_t kHomeObjectSize = 0x588;
constexpr std::size_t kHomeDeckStorageOffset = 0x4b0;
constexpr std::uintptr_t kHomeCtorOffset = 0x010f1f90;
constexpr std::uintptr_t kHomeSetFlagOffset = 0x010fa5d4;
constexpr std::uintptr_t kRestrictionsDecodeOffset = 0x010125e0;
constexpr std::uintptr_t kCollectionCtorOffset = 0x0112e20c;
constexpr std::uintptr_t kCollectionOwnerSetOffset = 0x010ed848;
constexpr std::uintptr_t kCollectionAddCardOffset = 0x0112e450;
constexpr std::uintptr_t kCollectionAddSupportOffset = 0x0112e5b8;
constexpr std::uintptr_t kDeckProxyResizeOffset = 0x0112e0e4;
constexpr std::uintptr_t kCardFromJsonOffset = 0x01154b50;
constexpr std::uintptr_t kCardCloneOffset = 0x01155544;
constexpr std::uintptr_t kSupportCardCtorOffset = 0x01156f8c;
constexpr std::uintptr_t kSupportCardLoadJsonOffset = 0x011574b8;
constexpr std::uintptr_t kModeGetDeckRuleOffset = 0x01158440;
constexpr std::uintptr_t kDeckCtorOffset = 0x01110720;
constexpr std::uintptr_t kDeckSetCardOffset = 0x01113148;
constexpr std::uintptr_t kDeckSetSupportOffset = 0x011132c0;
constexpr std::uintptr_t kSavedDeckCtorOffset = 0x010ea5ac;
constexpr std::uintptr_t kDeckStorageEncodeOffset = 0x01124238;
constexpr std::uintptr_t kDeckStorageDecodeOffset = 0x01124530;
constexpr std::uintptr_t kDeckMapFindOffset = 0x0112762c;
constexpr std::uintptr_t kDeckMapInsertOffset = 0x0112863c;
constexpr std::uintptr_t kSelectedMapFindOffset = 0x00db5c3c;
constexpr std::uintptr_t kSelectedMapInsertOffset = 0x00db5d94;
constexpr std::uintptr_t kMapInsertDefaultStrOffset = 0x0035f2a2;
constexpr std::uintptr_t kProfileSetAvatarNameOffset = 0x00dffe2c;
constexpr std::uintptr_t kProfileSetNameChosenOffset = 0x00e01bb0;
constexpr std::uintptr_t kProfileGetTutorialMatchesOffset = 0x012e5e10;
constexpr std::uintptr_t kProfileSetTutorialMatchesOffset = 0x00e03fe0;
constexpr std::uintptr_t kProfileRefreshOffset = 0x00e06fd0;
constexpr std::uintptr_t kProfileIsTutorialDoneOffset = 0x00e081a8;

constexpr std::int32_t kPlayerCount = 2;
constexpr std::int32_t kMaxDeckCards = 16;
constexpr std::int32_t kMaxHandCards = 8;
constexpr std::int32_t kMaxCycleCards = 16;
constexpr std::int32_t kMaxObjectComponents = 32;
constexpr std::int32_t kMaxObservedObjects = 256;
constexpr std::int32_t kLiveCommandAgeTicks = 20;
constexpr std::size_t kObservationBufferBytes = 512 * 1024;
constexpr const char *kLocalDeckPath = "/data/data/" FIRSTLIGHT_PACKAGE_NAME "/files/firstlight-decks-v16.bin";
constexpr const char *kLocalDeckTmpPath = "/data/data/" FIRSTLIGHT_PACKAGE_NAME "/files/firstlight-decks-v16.tmp";
constexpr std::uint64_t kLocalDeckMagic = 0x3144434c46313636ULL;

// ============================================================================
// 2. 底层工具：内存安全读、/proc/self/maps 缓存、Inline Hook、Build ID
// ============================================================================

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

#if defined(FIRSTLIGHT_PPO)
// 同步推进期间各槽只读同一版映射，未命中仍走加锁刷新。
thread_local const std::vector<ReadableRange> *g_training_ranges = nullptr;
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

bool process_range_is_readable(const void *address, std::size_t size) {
  if (!address || size == 0) return false;
  const auto begin = reinterpret_cast<std::uintptr_t>(address);
  if (begin < 0x10000u || begin > UINTPTR_MAX - size) return false;
  const auto end = begin + size;
#if defined(FIRSTLIGHT_PPO)
  if (g_training_ranges) {
    // 仅缓存下标。每次都用本次推进的映射重新核对边界，换批或堆扩容后不会沿用旧地址。
    thread_local std::size_t hints[64]{};
    auto &index = hints[(begin >> 14) & 63];
    const auto &ranges = *g_training_ranges;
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

template <typename T> T read_field(const void *object, std::size_t offset) {
  T value{};
  std::memcpy(&value, static_cast<const std::uint8_t *>(object) + offset, sizeof(T));
  return value;
}

template <typename T> void write_field(void *object, std::size_t offset, const T &value) {
  std::memcpy(static_cast<std::uint8_t *>(object) + offset, &value, sizeof(T));
}

bool read_native_vector(const void *owner, std::size_t offset, std::int32_t max_count, NativeVectorView *out) {
  if (!owner || !out || !process_range_is_readable(static_cast<const std::uint8_t *>(owner) + offset, 16)) {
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

bool read_bounded_libg_string_utf8(const void *str_obj, char *out, std::size_t out_size, std::size_t *len_out) {
  if (!str_obj || !out || out_size < 2 || !len_out || !process_range_is_readable(str_obj, sizeof(LibgString))) {
    return false;
  }
  const std::int32_t len = read_field<std::int32_t>(str_obj, 4);
  if (len <= 0 || len > 128 || static_cast<std::size_t>(len) >= out_size) return false;
  const char *data = (len < 8) ? (static_cast<const char *>(str_obj) + 8) : read_field<const char *>(str_obj, 8);
  if (!process_range_is_readable(data, static_cast<std::size_t>(len))) return false;
  std::memcpy(out, data, static_cast<std::size_t>(len));
  out[len] = '\0';
  *len_out = static_cast<std::size_t>(len);
  return true;
}

bool mprotect_range(void *address, std::size_t length, int prot) {
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0) return false;
  const auto mask = ~static_cast<std::uintptr_t>(page_size - 1);
  const auto start = reinterpret_cast<std::uintptr_t>(address) & mask;
  const auto end = (reinterpret_cast<std::uintptr_t>(address) + length + static_cast<std::uintptr_t>(page_size - 1)) & mask;
  return mprotect(reinterpret_cast<void *>(start), end - start, prot) == 0;
}

void emit_absolute_jump(void *destination, const void *target) {
  // ldr x17, #8; br x17; .quad target
  const std::uint32_t code[2] = {0x58000051u, 0xd61f0220u};
  std::memcpy(destination, code, sizeof(code));
  std::memcpy(static_cast<std::uint8_t *>(destination) + 8, &target, sizeof(target));
}

bool install_inline_hook(std::uintptr_t libg_base, std::uintptr_t offset, const std::uint8_t (&expected)[16],
                         const void *replacement, void **original, const char *label) {
#if !defined(__aarch64__)
  (void)libg_base; (void)offset; (void)expected; (void)replacement; (void)original; (void)label;
  LOGE("探针必须编译为 AArch64");
  return false;
#else
  auto *target = reinterpret_cast<std::uint8_t *>(libg_base + offset);
  if (std::memcmp(target, expected, sizeof(expected)) != 0) {
    LOGE("Hook 指纹不匹配 label=%s offset=+0x%zx actual=%02x%02x%02x%02x", label, static_cast<std::size_t>(offset),
         target[0], target[1], target[2], target[3]);
    return false;
  }
  void *trampoline = mmap(nullptr, 32, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (trampoline == MAP_FAILED) {
    LOGE("mmap 跳板分配失败 label=%s", label);
    return false;
  }
  std::memcpy(trampoline, target, sizeof(expected));
  emit_absolute_jump(static_cast<std::uint8_t *>(trampoline) + 16, target + 16);
  __builtin___clear_cache(static_cast<char *>(trampoline), static_cast<char *>(trampoline) + 32);

  if (!mprotect_range(target, 16, PROT_READ | PROT_WRITE | PROT_EXEC)) {
    LOGE("mprotect RWX 失败 label=%s", label);
    return false;
  }
  if (original) *original = trampoline;
  emit_absolute_jump(target, replacement);
  __builtin___clear_cache(reinterpret_cast<char *>(target), reinterpret_cast<char *>(target + 16));
  mprotect_range(target, 16, PROT_READ | PROT_EXEC);
  LOGI("Hook 已安装 label=%s offset=+0x%zx trampoline=%p", label, static_cast<std::size_t>(offset), trampoline);
  return true;
#endif
}

struct LibgInfo {
  std::uintptr_t base = 0;
  const ElfW(Phdr) *phdr = nullptr;
  ElfW(Half) phnum = 0;
  std::string path;
};

int find_libg_cb(dl_phdr_info *info, std::size_t, void *opaque) {
  if (!info || !info->dlpi_name || !std::strstr(info->dlpi_name, "libg.so")) return 0;
  auto *out = static_cast<LibgInfo *>(opaque);
  out->base = static_cast<std::uintptr_t>(info->dlpi_addr);
  out->phdr = info->dlpi_phdr;
  out->phnum = info->dlpi_phnum;
  out->path = info->dlpi_name;
  return 1;
}

bool read_libg_build_id(const LibgInfo &info, char output[41]) {
  output[0] = '\0';
  if (!info.base || !info.phdr) return false;
  auto align4 = [](std::size_t n) { return (n + 3u) & ~std::size_t(3u); };
  for (ElfW(Half) i = 0; i < info.phnum; ++i) {
    const auto &ph = info.phdr[i];
    if (ph.p_type != PT_NOTE || ph.p_memsz < sizeof(ElfW(Nhdr))) continue;
    const auto *cur = reinterpret_cast<const std::uint8_t *>(info.base + ph.p_vaddr);
    const auto *end = cur + ph.p_memsz;
    while (cur + sizeof(ElfW(Nhdr)) <= end) {
      const auto *nh = reinterpret_cast<const ElfW(Nhdr) *>(cur);
      cur += sizeof(ElfW(Nhdr));
      const std::size_t nsz = align4(nh->n_namesz);
      const std::size_t dsz = align4(nh->n_descsz);
      if (cur + nsz + dsz > end) break;
      if (nh->n_type == NT_GNU_BUILD_ID && nh->n_namesz >= 3 && std::memcmp(cur, "GNU", 3) == 0 && nh->n_descsz == 20) {
        static constexpr char kHex[] = "0123456789abcdef";
        const std::uint8_t *desc = cur + nsz;
        for (int b = 0; b < 20; ++b) {
          output[b * 2] = kHex[(desc[b] >> 4) & 0xf];
          output[b * 2 + 1] = kHex[desc[b] & 0xf];
        }
        output[40] = '\0';
        return true;
      }
      cur += nsz + dsz;
    }
  }
  return false;
}

bool process_uses_ndk_translation() {
  FILE *maps = std::fopen("/proc/self/maps", "r");
  if (!maps) return false;
  bool found = false;
  char line[512]{};
  while (std::fgets(line, sizeof(line), maps)) {
    if (std::strstr(line, "libndk_translation.so")) {
      found = true;
      break;
    }
  }
  std::fclose(maps);
  return found;
}

bool install_translated_sha256_shim(std::uintptr_t libg_base) {
  if (!process_uses_ndk_translation()) {
    LOGI("原生 ARM64 环境，无需转译 SHA256 兼容补丁");
    return true;
  }
  auto *target = reinterpret_cast<std::uint32_t *>(libg_base + kTranslatedSha256CallOffset);
  std::uint32_t cur = 0;
  std::memcpy(&cur, target, sizeof(cur));
  if (cur == kAarch64Nop) return true;
  if (cur != kTranslatedSha256CallOrig) {
    LOGE("转译 SHA256 位置指令不匹配 offset=+0x%zx actual=0x%08x",
         static_cast<std::size_t>(kTranslatedSha256CallOffset), cur);
    return false;
  }
  if (!mprotect_range(target, sizeof(cur), PROT_READ | PROT_WRITE | PROT_EXEC)) {
    LOGE("转译 SHA256 补丁 mprotect RWX 失败");
    return false;
  }
  std::memcpy(target, &kAarch64Nop, sizeof(kAarch64Nop));
  __builtin___clear_cache(reinterpret_cast<char *>(target), reinterpret_cast<char *>(target) + sizeof(kAarch64Nop));
  mprotect_range(target, sizeof(cur), PROT_READ | PROT_EXEC);
  LOGI("已安装 Waydroid 转译 SHA256 兼容补丁 libg+0x%zx", static_cast<std::size_t>(kTranslatedSha256CallOffset));
  return true;
}

// ============================================================================
// 3. 全局状态与引擎函数指针
// ============================================================================

JavaVM *g_java_vm = nullptr;
std::atomic<bool> g_bootstrapped{false};
std::uintptr_t g_libg_base = 0;

using FnNew = void *(*)(std::size_t);
using FnDelete = void (*)(void *);
using FnGetSingleton = void *(*)();
using FnGetContext = void *(*)();
using FnLogicDataById = void *(*)(void *, std::int32_t);
using FnTileMapLookup = void *(*)(void *);
using FnTileMapEnsure = void (*)(void *);
using FnGsCtor = void (*)(void *, int, void *, void *, int);
using FnGsSetup = void (*)(void *, int);
using FnGsDestroy = void (*)(void *);
using FnGsLoad = void (*)(void *, void *, void *, void *);
using FnGsStep = void (*)(void *);
using FnGsTick = std::int32_t (*)(void *);
using FnLocalAuthority = std::int32_t (*)(void *);
using FnJsonParse = void *(*)(LibgString *, void *, int);
using FnJsonMemberFind = void *(*)(void *, LibgString *, int);
using FnCmdAppend = void (*)(void *, void **);
using FnSnapDelete = void (*)(void *);
using FnStreamReset = void (*)(void *);
using FnControllerTransition = void (*)(void *);
using FnGameModeUpdate = void (*)(void *, float);
using FnHomeModeUpdate = void (*)(void *, float, float);
using FnMainBattleClick = void (*)(void *, void *);
using FnClientReload = void (*)(void *);
using FnPendingEventSetter = void (*)(void *, std::int32_t, std::int32_t, void *, void *, void *);
using FnCmdExecute = int (*)(void *, void *, int, int);

FnNew g_new = nullptr;
FnDelete g_delete = nullptr;
FnGetSingleton g_get_game_mode = nullptr;
FnGetContext g_get_ctx_a = nullptr;
FnGetContext g_get_ctx_b = nullptr;
FnLogicDataById g_logic_data_by_id = nullptr;
FnTileMapLookup g_tilemap_lookup = nullptr;
FnTileMapEnsure g_tilemap_ensure = nullptr;
FnGsCtor g_gs_ctor = nullptr;
FnGsSetup g_gs_setup = nullptr;
FnGsDestroy g_gs_destroy = nullptr;
FnGsDestroy g_gs_base_destroy = nullptr;
FnGsLoad g_gs_load = nullptr;
FnGsTick g_gs_tick = nullptr;
FnJsonParse g_json_parse = nullptr;
FnJsonMemberFind g_json_member_find = nullptr;
void *g_cmd_parse = nullptr;
FnCmdAppend g_cmd_append = nullptr;
void *g_state_snapshot = nullptr;
FnSnapDelete g_state_snapshot_delete = nullptr;
FnStreamReset g_stream_flip_read = nullptr;
void *g_card_selection_build = nullptr;
FnControllerTransition g_controller_transition = nullptr;

// Hook 原函数跳板
FnGameModeUpdate g_orig_game_mode_update = nullptr;
FnHomeModeUpdate g_orig_home_mode_update = nullptr;
FnMainBattleClick g_orig_main_battle_click = nullptr;
FnClientReload g_orig_client_reload = nullptr;
FnPendingEventSetter g_orig_pending_event_setter = nullptr;
FnGsStep g_orig_gs_step = nullptr;
FnLocalAuthority g_orig_local_authority = nullptr;
FnCmdExecute g_orig_card_execute = nullptr;
FnCmdExecute g_orig_ability_execute = nullptr;

// 离线运行态与跨线程邮箱
struct LocalFrame {
  int tick = -1;
  bool terminal = false;
  std::string json;
};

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

std::mutex g_local_mutex;
std::condition_variable g_local_cv;
std::deque<LocalFrame> g_local_frames;
std::deque<std::shared_ptr<LocalCommand>> g_local_commands;
std::atomic<bool> g_restart_requested{false};
std::atomic<bool> g_boot_ready{false};
std::atomic<bool> g_offline_active{false};
std::atomic<bool> g_battle_running{false};
std::atomic<bool> g_home_requested{false};
std::atomic<bool> g_foreground{true};
std::atomic<int> g_terminal_tick{-1};
#if defined(FIRSTLIGHT_PPO)
// 与离线人机的场景和命令队列完全隔离，只在游戏线程创建、推进和销毁。
thread_local void *g_training_manager = nullptr;
#endif

std::string g_boot_fixture;
std::string g_pending_fixture;
std::string g_pending_name;
std::uint64_t g_expected_request = 0;
std::uint64_t g_generation = 0;

bool g_home_admitted = false;
bool g_home_initializing = false;
bool g_decks_restoring = false;
bool g_result_shown = false;
int g_last_capture_tick = -1;
std::uint64_t g_deck_digest = 0;

void *g_scene_controller = nullptr;
void *g_scene_manager = nullptr;
void *g_deck_storage = nullptr;
void *g_home_object = nullptr;

jclass g_runtime_class = nullptr;
jmethodID g_mid_prepare_match = nullptr;
jmethodID g_mid_battle_created = nullptr;
jmethodID g_mid_show_result = nullptr;
jmethodID g_mid_update_player_deck = nullptr;

struct LocalJavaEnv {
  JNIEnv *env = nullptr;
  bool attached = false;
  LocalJavaEnv() {
    if (g_java_vm && g_java_vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_EDETACHED) {
      attached = g_java_vm->AttachCurrentThread(&env, nullptr) == JNI_OK;
    }
  }
  ~LocalJavaEnv() {
    if (env && env->ExceptionCheck()) {
      env->ExceptionDescribe();
      env->ExceptionClear();
      LOGE("Java 回调抛出异常");
    }
    if (attached) g_java_vm->DetachCurrentThread();
  }
};

// ============================================================================
// 4. 引擎 JSON / 内容就绪 / TileMap / 快照辅助
// ============================================================================

bool inspect_content_runtime() {
  if (!g_libg_base) return false;
  void *root = read_field<void *>(reinterpret_cast<const void *>(g_libg_base + kGameStateContextRootSlotOffset), 0);
  if (!process_range_is_readable(root, 0x28)) return false;
  void *ctx = read_field<void *>(root, 0x20);
  if (!process_range_is_readable(ctx, kContentPostProcessReadyOffset + 1)) return false;
  return read_field<std::uint8_t>(ctx, kContentPostProcessReadyOffset) == 1;
}

void *parse_json_text(const char *text) {
  if (!g_json_parse || !text) return nullptr;
  LibgString s;
  if (!initialize_libg_string(text, &s) || s.byte_length < 2) return nullptr;
  return g_json_parse(&s, nullptr, 100);
}

void release_json_object(void *obj) {
  if (!obj) return;
  auto **vt = read_field<void **>(obj, 0);
  if (vt && vt[1]) reinterpret_cast<void (*)(void *)>(vt[1])(obj);
}

void *lookup_json_member(void *json_obj, const char *key) {
  if (!json_obj || !key || !g_json_member_find) return nullptr;
  LibgString name;
  if (!initialize_libg_string(key, &name)) return nullptr;
  void *entry = g_json_member_find(static_cast<std::uint8_t *>(json_obj) + 0x18, &name, 1);
  if (!entry) return nullptr;
  return read_field<void *>(entry, 0x20);
}

bool validate_empty_match_streams(const char *json_text) {
  void *root = parse_json_text(json_text);
  if (!root) return false;
  void *battle = lookup_json_member(root, "battle");
  void *cmd = lookup_json_member(root, "cmd");
  void *evt = lookup_json_member(root, "evt");
  auto check_empty_array = [](void *arr) -> bool {
    if (!arr || !process_range_is_readable(arr, 0x18)) return false;
    const int cap = read_field<int>(arr, 0x10);
    const int cnt = read_field<int>(arr, 0x14);
    return cnt == 0 && cap >= 0 && cap <= 100000;
  };
  const bool ok = battle != nullptr && check_empty_array(cmd) && check_empty_array(evt);
  release_json_object(root);
  return ok;
}

bool extract_location_id(const char *json_text, std::int32_t *out) {
  if (!json_text || !out) return false;
  const char *p = std::strstr(json_text, "\"location\":");
  if (!p) return false;
  p += 11;
  char *end = nullptr;
  errno = 0;
  const long v = std::strtol(p, &end, 10);
  if (errno != 0 || end == p || v <= 0 || v > INT32_MAX) return false;
  *out = static_cast<std::int32_t>(v);
  return true;
}

bool prewarm_location_tilemap(void *ctx_a, std::int32_t location_id) {
  if (!ctx_a || location_id <= 0 || !g_logic_data_by_id || !g_tilemap_lookup || !g_tilemap_ensure) return false;
  void *loc = g_logic_data_by_id(ctx_a, location_id);
  if (!loc) return false;
  void *tm = g_tilemap_lookup(loc);
  if (!tm && inspect_content_runtime()) {
    g_tilemap_ensure(loc);
    tm = g_tilemap_lookup(loc);
  }
  LOGI("TileMap 预热 locationId=%d location=%p tilemap=%p", location_id, loc, tm);
  return tm != nullptr;
}

bool create_state_snapshot(void *manager, void **wrapper_out, std::uint32_t *bytes_out) {
  if (!manager || !wrapper_out || !bytes_out || !g_state_snapshot || !g_state_snapshot_delete) return false;
  *wrapper_out = nullptr;
  void *snap = nullptr;
  cr_call_state_snapshot(manager, &snap, g_state_snapshot);
  if (!snap || !process_range_is_readable(snap, 0x50)) return false;
  const std::int32_t sz = read_field<std::int32_t>(snap, 0x1c);
  const auto *payload = read_field<const std::uint8_t *>(snap, 0x40);
  if (sz <= 0 || sz > 32 * 1024 * 1024 || !payload) {
    g_state_snapshot_delete(snap);
    return false;
  }
  *wrapper_out = snap;
  *bytes_out = static_cast<std::uint32_t>(sz);
  return true;
}

// ============================================================================
// 5. 本地卡组持久化与大厅场景（Home）构建
// ============================================================================

std::uint64_t fnv1a_digest(const std::uint8_t *data, std::size_t size) {
  std::uint64_t h = 1469598103934665603ULL;
  for (std::size_t i = 0; i < size; ++i) {
    h ^= data[i];
    h *= 1099511628211ULL;
  }
  return h;
}

bool load_local_decks(void *storage) {
  FILE *f = std::fopen(kLocalDeckPath, "rb");
  if (!f) return false;
  std::uint64_t hdr[3]{};
  if (std::fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) || hdr[0] != kLocalDeckMagic ||
      hdr[1] < 16 || hdr[1] > 2097152) {
    std::fclose(f);
    LOGE("本地卡组文件头无效");
    return false;
  }
  std::vector<std::uint8_t> data(hdr[1]);
  const bool valid = std::fread(data.data(), 1, data.size(), f) == data.size() && std::fgetc(f) == EOF &&
                     fnv1a_digest(data.data(), data.size()) == hdr[2];
  std::fclose(f);
  if (!valid) {
    LOGE("本地卡组文件校验失败");
    return false;
  }
  void *stream = g_new(0x80);
  reinterpret_cast<void (*)(void *, const void *, int)>(g_libg_base + kByteStreamCtorBufOffset)(
      stream, data.data(), static_cast<int>(data.size()));
  reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kDeckStorageDecodeOffset)(storage, stream);
  const int consumed = read_field<int>(stream, 0x14);
  reinterpret_cast<void (*)(void *)>(g_libg_base + kByteStreamDtorOffset)(stream);
  g_delete(stream);
  LOGI("本地卡组已恢复 bytes=%zu consumed=%d", data.size(), consumed);
  g_deck_digest = hdr[2];
  g_decks_restoring = (consumed == static_cast<int>(data.size()));
  return g_decks_restoring;
}

void save_local_decks() {
  if (!g_deck_storage) return;
  void *stream = g_new(0x80);
  reinterpret_cast<void (*)(void *, int)>(g_libg_base + kByteStreamCtorCapOffset)(stream, 4096);
  reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kDeckStorageEncodeOffset)(g_deck_storage, stream);
  const int size = read_field<int>(stream, 0x14);
  const auto *data = read_field<const std::uint8_t *>(stream, 0x30);
  if (size >= 16 && size <= 2097152 && process_range_is_readable(data, static_cast<std::size_t>(size))) {
    const auto digest = fnv1a_digest(data, static_cast<std::size_t>(size));
    if (digest != g_deck_digest) {
      FILE *f = std::fopen(kLocalDeckTmpPath, "wb");
      const std::uint64_t hdr[3] = {kLocalDeckMagic, static_cast<std::uint64_t>(size), digest};
      bool ok = f && std::fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr) &&
                std::fwrite(data, 1, static_cast<std::size_t>(size), f) == static_cast<std::size_t>(size) &&
                std::fflush(f) == 0 && fsync(fileno(f)) == 0;
      if (f) ok = (std::fclose(f) == 0) && ok;
      if (ok) ok = (std::rename(kLocalDeckTmpPath, kLocalDeckPath) == 0);
      if (ok) g_deck_digest = digest;
      LOGI("本地卡组已保存 ok=%d bytes=%d", ok ? 1 : 0, size);
    }
  }
  reinterpret_cast<void (*)(void *)>(g_libg_base + kByteStreamDtorOffset)(stream);
  g_delete(stream);
}

void fill_default_home_deck(void *deck, void *collection, void *ctx_a) {
  constexpr int kDefaultCards[8] = {26000000, 26000001, 26000005, 28000001, 28000000, 26000003, 26000014, 26000018};
  const int count = 8;
  write_field<int>(deck, 0x20, count);
  auto **col_vt = read_field<void **>(collection, 0);
  for (int slot = 0; slot < 8; ++slot) {
    void *card = reinterpret_cast<void *(*)(void *, void *)>(col_vt[0x20 / 8])(
        collection, g_logic_data_by_id(ctx_a, kDefaultCards[slot]));
    void *clone = reinterpret_cast<void *(*)(void *)>(g_libg_base + kCardCloneOffset)(card);
    reinterpret_cast<void (*)(void *, int, void *)>(g_libg_base + kDeckSetCardOffset)(deck, slot, clone);
  }
  void *support = g_new(0x30);
  reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kSupportCardCtorOffset)(support, ctx_a);
  void *json = parse_json_text("{\"d\":159000000,\"l\":10,\"t\":0,\"c\":0,\"newu\":false,\"newf\":false}");
  reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kSupportCardLoadJsonOffset)(support, json);
  release_json_object(json);
  reinterpret_cast<void (*)(void *, int, void *)>(g_libg_base + kDeckSetSupportOffset)(deck, 0, support);
}

void fill_home_deck_proxy(void *proxy, int count, void *collection, void *ctx_a) {
  reinterpret_cast<void (*)(void *, int)>(g_libg_base + kDeckProxyResizeOffset)(
      static_cast<std::uint8_t *>(proxy) + 8, count);
  auto **slots = read_field<void **>(proxy, 8);
  for (int i = 0; i < count; ++i) {
    void *deck = g_new(0x1b0);
    reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kDeckCtorOffset)(deck, ctx_a);
    fill_default_home_deck(deck, collection, ctx_a);
    slots[i] = deck;
  }
  write_field<int>(proxy, 0x14, count);
}

void fill_default_saved_decks(void *storage, void *ctx_a) {
  void *modes = read_field<void *>(storage, 0x10);
  if (!process_range_is_readable(modes, 0x10)) return;
  const int count = read_field<int>(modes, 0x0c);
  auto **items = read_field<void **>(modes, 0x00);
  LOGI("离线大厅原生卡组模式数=%d", count);
  constexpr int kDefaultCards[8] = {26000000, 26000001, 26000005, 28000001, 28000000, 26000003, 26000014, 26000018};
  for (int i = 0; i < count && i < 64; ++i) {
    void *rule = reinterpret_cast<void *(*)(void *)>(g_libg_base + kModeGetDeckRuleOffset)(items[i]);
    if (!rule) continue;
    auto **vt = read_field<void **>(rule, 0);
    // 16.635.1 实锤（0x01123820/0x0112383c）：deckKey 在 +0xa0，selectedKey 在 +0xa8
    void *key = reinterpret_cast<void *(*)(void *)>(vt[0xa0 / 8])(rule);
    void *sel_key = reinterpret_cast<void *(*)(void *)>(vt[0xa8 / 8])(rule);
    if (!key || !sel_key) continue;
    void *existing = reinterpret_cast<void *(*)(void *, void *)>(g_libg_base + kDeckMapFindOffset)(
        static_cast<std::uint8_t *>(storage) + 0x28, key);
    if (existing) continue;

    void *deck = g_new(0x1c8);
    reinterpret_cast<void (*)(void *, void *, void *)>(g_libg_base + kSavedDeckCtorOffset)(deck, ctx_a, rule);
    write_field<int>(deck, 0x148, 8);
    for (int slot = 0; slot < 8; ++slot) {
      void *asset = g_logic_data_by_id(ctx_a, kDefaultCards[slot]);
      write_field<void *>(deck, 8 + static_cast<std::size_t>(slot) * 8, asset);
    }
    auto **supports = read_field<void **>(deck, 0x150);
    if (supports && read_field<int>(deck, 0x15c) > 0) {
      supports[0] = g_logic_data_by_id(ctx_a, 159000000);
    }
    void *vec = g_new(0x10);
    void *buf = g_new(8);
    write_field<void *>(buf, 0, deck);
    write_field<void *>(vec, 0, buf);
    write_field<int>(vec, 8, 1);
    write_field<int>(vec, 12, 1);

    void *key_ptr = key;
    std::uint8_t inserted = 0;
    using MapInsert = void *(*)(void *, void *, void *, void **, std::uint8_t *);
    void *node = reinterpret_cast<MapInsert>(g_libg_base + kDeckMapInsertOffset)(
        static_cast<std::uint8_t *>(storage) + 0x28, key,
        reinterpret_cast<void *>(g_libg_base + kMapInsertDefaultStrOffset), &key_ptr, &inserted);
    write_field<void *>(node, 0x20, vec);

    key_ptr = sel_key;
    node = reinterpret_cast<MapInsert>(g_libg_base + kSelectedMapInsertOffset)(
        static_cast<std::uint8_t *>(storage) + 0x50, sel_key,
        reinterpret_cast<void *>(g_libg_base + kMapInsertDefaultStrOffset), &key_ptr, &inserted);
    write_field<int>(node, 0x20, 0);
  }
}

std::string current_local_deck_json() {
  void *storage = g_deck_storage;
  if (!storage || !process_range_is_readable(storage, 0x60)) return {};
  void *modes = read_field<void *>(storage, 0x10);
  if (!process_range_is_readable(modes, 0x10) || read_field<int>(modes, 0x0c) < 1) return {};
  void *mode = read_field<void **>(modes, 0x00)[0];
  void *rule = reinterpret_cast<void *(*)(void *)>(g_libg_base + kModeGetDeckRuleOffset)(mode);
  if (!rule) return {};
  auto **vt = read_field<void **>(rule, 0);
  void *key = reinterpret_cast<void *(*)(void *)>(vt[0xa0 / 8])(rule);
  void *sel_key = reinterpret_cast<void *(*)(void *)>(vt[0xa8 / 8])(rule);
  if (!key || !sel_key) return {};
  void *node = reinterpret_cast<void *(*)(void *, void *)>(g_libg_base + kDeckMapFindOffset)(
      static_cast<std::uint8_t *>(storage) + 0x28, key);
  if (!node) return {};
  void *decks = read_field<void *>(node, 0x20);
  void *selected = reinterpret_cast<void *(*)(void *, void *)>(g_libg_base + kSelectedMapFindOffset)(
      static_cast<std::uint8_t *>(storage) + 0x50, sel_key);
  const int idx = selected ? read_field<int>(selected, 0x20) : 0;
  if (!process_range_is_readable(decks, 0x10) || idx < 0 || idx >= read_field<int>(decks, 0x0c)) return {};
  void *deck = read_field<void **>(decks, 0x00)[idx];
  if (!process_range_is_readable(deck, 0x170) || read_field<int>(deck, 0x148) != 8) return {};

  // 从 SavedDeck+0x160 向量直接读取各槽位的觉醒/英雄形态（0x01156a68 实锤布局）
  const int form_cnt = read_field<int>(deck, 0x16c);
  const int *form_arr = (form_cnt >= 8) ? read_field<const int *>(deck, 0x160) : nullptr;
  if (form_arr && !process_range_is_readable(form_arr, 8 * sizeof(int))) form_arr = nullptr;

  int ids[8]{};
  std::string cards = "[", forms = "[", active = "[", names = "[", choices = "{";
  for (int slot = 0; slot < 8; ++slot) {
    void *asset = read_field<void *>(deck, 8 + static_cast<std::size_t>(slot) * 8);
    if (!process_range_is_readable(asset, 0x44)) return {};
    ids[slot] = read_field<int>(asset, 0x40);
    int availability = -1;
    for (const auto &c : kLocalCards) {
      if (c.id == ids[slot]) {
        availability = c.forms;
        break;
      }
    }
    if (availability < 0) return {};
    for (int prev = 0; prev < slot; ++prev) {
      if (ids[slot] == ids[prev]) return {};
    }
    char name[129]{};
    std::size_t len = 0;
    void *native_name = reinterpret_cast<void *(*)(void *)>(g_libg_base + kLogicDataGetNameOffset)(asset);
    if (!read_bounded_libg_string_utf8(native_name, name, sizeof(name), &len)) return {};
    for (std::size_t k = 0; k < len; ++k) {
      if (name[k] == '"' || name[k] == '\\' || static_cast<unsigned char>(name[k]) < 32) return {};
    }
    int form = form_arr ? form_arr[slot] : 0;
    // 若首帧 form_arr 未就绪，按原生特槽规则兜底（槽0觉醒、槽1英雄、槽2灵活）
    if (!form_arr) {
      if (slot == 0 && (availability & 1)) form = 1;
      else if (slot == 1 && (availability & 2)) form = 2;
      else if (slot == 2) form = (availability & 1) ? 1 : ((availability & 2) ? 2 : 0);
    }
    const int enabled = ((form == 1 && (availability & 1)) || (form == 2 && (availability & 2))) ? form : 0;
    if (slot) {
      cards += ",";
      forms += ",";
      active += ",";
      names += ",";
      choices += ",";
    }
    cards += std::to_string(ids[slot]);
    forms += std::to_string(availability);
    active += std::to_string(enabled);
    names += "\"" + std::string(name) + "\"";
    choices += "\"" + std::string(name) + "\":" + std::to_string(form == 2 ? 2 : 1);
  }
  int tower_id = 159000000;
  if (read_field<int>(deck, 0x15c) >= 1) {
    auto **supports = read_field<void **>(deck, 0x150);
    if (process_range_is_readable(supports, 8) && process_range_is_readable(supports[0], 0x44)) {
      const int tid = read_field<int>(supports[0], 0x40);
      for (const auto &sc : kLocalSupportCards) {
        if (sc.id == tid) {
          tower_id = tid;
          break;
        }
      }
    }
  }
  return "{\"cards\":" + cards + "],\"forms\":" + forms + "],\"active\":" + active + "],\"names\":" + names +
         "],\"choices\":" + choices + "},\"slot\":" + std::to_string(idx + 1) +
         ",\"tower\":" + std::to_string(tower_id) + ",\"cosmetics\":{}}";
}

void log_initial_levels(void *manager);

bool start_cold_home_scene(void *parsed, void *ctx_a, void *ctx_b) {
  void *singleton = g_get_game_mode();
  void *messaging = read_field<void *>(reinterpret_cast<const void *>(g_libg_base + kMessagingGlobalSlotOffset), 0);
  if (!process_range_is_readable(singleton, 0x60) || !process_range_is_readable(messaging, 0x40)) {
    LOGE("冷启大厅失败：singleton=%p messaging=%p", singleton, messaging);
    return false;
  }
  reinterpret_cast<void (*)(void *, int, int)>(g_libg_base + kMessagingSetAccountIdOffset)(messaging, 0, 1);

  void *source = g_new(kGameStateManagerSize);
  g_gs_ctor(source, 1, ctx_a, ctx_b, 0);
  g_gs_setup(source, 1);
  g_gs_load(source, parsed, nullptr, nullptr);
  log_initial_levels(source);
  void *profile = read_field<void *>(source, 0xd8);
  if (!process_range_is_readable(profile, 0x208)) {
    LOGE("冷启大厅失败：profile 不可读");
    g_gs_destroy(source);
    g_gs_base_destroy(source);
    g_delete(source);
    return false;
  }
  reinterpret_cast<void (*)(void *, int)>(g_libg_base + kProfileSetNameChosenOffset)(profile, 1);
  const int tut_matches = reinterpret_cast<int (*)(void *, int)>(g_libg_base + kProfileGetTutorialMatchesOffset)(
      ctx_a, read_field<int>(profile, 0x188));
  reinterpret_cast<void (*)(void *, int)>(g_libg_base + kProfileSetTutorialMatchesOffset)(profile, tut_matches);
  reinterpret_cast<void (*)(void *)>(g_libg_base + kProfileRefreshOffset)(profile);
  void *arena = read_field<void *>(profile, 0x160);
  LOGI("离线档案就绪 arena=%d tutorialDone=%d trophies=%d level=%d",
       arena ? read_field<int>(arena, 0x40) : -1,
       reinterpret_cast<int (*)(void *)>(g_libg_base + kProfileIsTutorialDoneOffset)(profile),
       read_field<int>(profile, 0x88), read_field<int>(profile, 0xe8));

  void *home = g_new(kHomeObjectSize);
  reinterpret_cast<void (*)(void *, void *, void *)>(g_libg_base + kHomeCtorOffset)(home, ctx_a, ctx_b);
  // 屏蔽原版账户绑定推广提示，不发网络包
  reinterpret_cast<void (*)(void *, int, int)>(g_libg_base + kHomeSetFlagOffset)(home, 11, 1);

  // 构建当前底包的满级收藏，保留每张牌的形态掩码。
  void *collection = g_new(0x48);
  reinterpret_cast<void (*)(void *, void *, void *)>(g_libg_base + kCollectionCtorOffset)(collection, ctx_a, nullptr);
  void *collection_owner = read_field<void *>(home, 0x28);
  reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kCollectionOwnerSetOffset)(collection_owner, collection);
  for (const auto &entry : kLocalCards) {
    char text[192]{};
    std::snprintf(text, sizeof(text), "{\"d\":%d,\"t\":0,\"l\":%d,\"el\":%d,\"c\":0}", entry.id, entry.level,
                  entry.forms);
    void *j = parse_json_text(text);
    void *card = reinterpret_cast<void *(*)(void *, void *)>(g_libg_base + kCardFromJsonOffset)(ctx_a, j);
    release_json_object(j);
    if (!card || !reinterpret_cast<int (*)(void *, void *)>(g_libg_base + kCollectionAddCardOffset)(collection, card)) {
      LOGE("离线大厅构建卡牌失败 id=%d", entry.id);
      return false;
    }
  }
  LOGI("离线大厅卡牌收藏已填充 count=%d", read_field<int>(collection, 0x1c));

  // 解码 7 条空限制文档以初始化中性规则数组
  void *stream = g_new(0x80);
  reinterpret_cast<void (*)(void *, int)>(g_libg_base + kByteStreamCtorCapOffset)(stream, 128);
  auto **st_vt = read_field<void **>(stream, 0);
  auto write_bool = reinterpret_cast<void (*)(void *, int)>(st_vt[0x40 / 8]);
  for (int i = 0; i < 7; ++i) write_bool(stream, 0);
  g_stream_flip_read(stream);
  void *restrictions = read_field<void *>(home, 0x1f8);
  reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kRestrictionsDecodeOffset)(restrictions, stream);
  reinterpret_cast<void (*)(void *)>(g_libg_base + kByteStreamDtorOffset)(stream);
  g_delete(stream);

  // 填充 4 种塔楼部队
  for (const auto &sc : kLocalSupportCards) {
    auto **col_vt = read_field<void **>(collection, 0);
    void *support = reinterpret_cast<void *(*)(void *, void *)>(col_vt[0x28 / 8])(
        collection, g_logic_data_by_id(ctx_a, sc.id));
    const bool existing = (support != nullptr);
    if (!existing) {
      support = g_new(0x30);
      reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kSupportCardCtorOffset)(support, ctx_a);
    }
    char text[128]{};
    std::snprintf(text, sizeof(text), "{\"d\":%d,\"l\":%d,\"t\":0,\"c\":0,\"newu\":false,\"newf\":false}", sc.id,
                  sc.level);
    void *j = parse_json_text(text);
    reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kSupportCardLoadJsonOffset)(support, j);
    release_json_object(j);
    if (!existing) {
      reinterpret_cast<int (*)(void *, void *)>(g_libg_base + kCollectionAddSupportOffset)(collection, support);
    }
  }
  LOGI("离线大厅塔楼部队已填充 count=%d", read_field<int>(collection, 0x2c));

  // 16.635.1: deck_storage 位于 home+0x4b0
  void *deck_storage = read_field<void *>(home, kHomeDeckStorageOffset);
  if (!load_local_decks(deck_storage)) {
    fill_default_home_deck(read_field<void *>(deck_storage, 0x20), collection, ctx_a);
    fill_home_deck_proxy(read_field<void *>(deck_storage, 0xa0), 1, collection, ctx_a);
    void *four_decks = read_field<void *>(deck_storage, 0xa8);
    fill_home_deck_proxy(read_field<void *>(four_decks, 0x18), 4, collection, ctx_a);
    fill_default_saved_decks(deck_storage, ctx_a);
  }
  g_deck_storage = deck_storage;
  g_home_object = home;
  g_home_initializing = true;

  if (!read_field<void *>(home, 0x20)) {
    void *identity = g_new(8);
    const std::uint32_t words[2] = {0, 1};
    std::memcpy(identity, words, sizeof(words));
    write_field<void *>(home, 0x20, identity);
  }
  // 将 profile 所有权移交 Home，清空 source+0xd8 再释放 source
  write_field<void *>(source, 0xd8, static_cast<void *>(nullptr));
  g_gs_destroy(source);
  g_gs_base_destroy(source);
  g_delete(source);

  g_offline_active.store(true, std::memory_order_release);
  write_field<std::int32_t>(singleton, 0x08, 3);
  using BattleSetup = void (*)(void *, void **, void **, int, int, int, int, int, int);
  reinterpret_cast<BattleSetup>(g_libg_base + kBattleSetupOffset)(singleton, &home, &profile, 0, 1, 0, 0, 0, 0);
  reinterpret_cast<void (*)(void *, int, int)>(g_libg_base + kGameModeSetNextOffset)(singleton, 3, 0);
  LOGI("冷启原版离线大厅 mode=3");
  g_controller_transition(singleton);
  // 16.635.1: controller 位于 singleton+0x28
  g_scene_controller = read_field<void *>(singleton, 0x28);
  LOGI("原版离线大厅控制器创建完成 controller=%p", g_scene_controller);
  return g_scene_controller != nullptr;
}

// ============================================================================
// 6. 战斗内状态读取、观测 JSON 编码与 AI 动作注入
// ============================================================================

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
                               bool *has_shield, std::int32_t *shield, std::int32_t *max_shield) {
  if (!obj || !hp || !max_hp) return false;
  if (has_shield) *has_shield = false;
  auto **comps = read_field<void **>(obj, 0x18);
  const std::int32_t cap = read_field<std::int32_t>(obj, 0x20);
  const std::int32_t cnt = read_field<std::int32_t>(obj, 0x24);
  if (cnt <= 2 || cap < cnt || cap > kMaxObjectComponents || !process_range_is_readable(comps, 3 * sizeof(void *))) {
    return false;
  }
  void *c2 = comps[2];
  if (!process_range_is_readable(c2, 0x30) || read_field<const void *>(c2, 0x08) != obj) return false;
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

bool read_player_state(void *world, std::int32_t owner, PlayerStateView *out) {
  if (!world || !out || owner < 0 || owner >= kPlayerCount || !process_range_is_readable(world, 0x100)) return false;
  out->player = read_field<void *>(world, 0xe0 + static_cast<std::size_t>(owner) * 8);
  out->identity = read_field<void *>(world, 0x30 + static_cast<std::size_t>(owner) * 8);
  out->deck = read_field<void *>(world, 0x88 + static_cast<std::size_t>(owner) * 8);
  if (!process_range_is_readable(out->player, 0x300) || !process_range_is_readable(out->identity, 8) ||
      !process_range_is_readable(out->deck, 0x30)) {
    return false;
  }
  out->account_id_high = read_field<std::uint32_t>(out->identity, 0x00);
  out->account_id_low = read_field<std::uint32_t>(out->identity, 0x04);
  out->elixir_raw = read_field<std::int32_t>(out->player, 0x2f8);
  out->crowns_raw = 0;
  // 16.635.1 实锤（0x01094d2c / crx_engine/env.py）：hand=+0x210, cycle=+0x220
  return read_native_vector(out->deck, 0x20, kMaxDeckCards, &out->deck_slots) &&
         read_native_vector(out->player, 0x210, kMaxHandCards, &out->hand) &&
         read_native_vector(out->player, 0x220, kMaxCycleCards, &out->cycle);
}

bool read_card_state(const PlayerStateView &player, std::int32_t deck_slot, bool build_selection, CardStateView *out) {
  if (!out || deck_slot < 0 || deck_slot >= player.deck_slots.count || !player.deck_slots.data) return false;
  auto **slots = static_cast<void **>(player.deck_slots.data);
  if (!process_range_is_readable(slots + deck_slot, sizeof(void *))) return false;
  void *slot_obj = slots[deck_slot];
  if (!process_range_is_readable(slot_obj, 0x20)) return false;
  void *card_data = read_field<void *>(slot_obj, 0x10);
  if (!process_range_is_readable(card_data, 0x44)) return false;
  out->deck_slot = deck_slot;
  out->battle_deck_slot = slot_obj;
  out->card_data = card_data;
  out->card_id = read_field<std::int32_t>(card_data, 0x40);
  out->command_card_id = out->card_id;
  out->selection_valid = false;
  if (!build_selection) return true;
  if (!g_card_selection_build) return false;

  NativeCardSelection sel{};
  cr_call_card_selection_build(slot_obj, player.player, 0, &sel, g_card_selection_build);
  const std::int32_t encoded_slot = static_cast<std::int32_t>((sel.packed >> 22) & 0x3fu) - 1;
  if (sel.card_data != card_data || encoded_slot != deck_slot) return false;
  const std::int32_t form_code = static_cast<std::int32_t>(sel.packed & 0x0fu);
  if (form_code == 0 && sel.secondary_data && process_range_is_readable(sel.secondary_data, 0x44)) {
    const std::int32_t sec_id = read_field<std::int32_t>(sel.secondary_data, 0x40);
    if (sec_id > 0) out->command_card_id = sec_id;
  }
  out->card_parameter = sel.packed;
  out->cost = static_cast<std::int32_t>(sel.packed >> 28);
  out->selection_valid = true;
  return true;
}

bool read_battle_result(void *world, BattleResultView *out) {
  if (!world || !out || !process_range_is_readable(world, 0x1f0)) return false;
  void *p0 = read_field<void *>(world, 0xe0);
  void *p1 = read_field<void *>(world, 0xe8);
  if (!process_range_is_readable(p0, 0x18) || !p1) return false;
  void *om = read_field<void *>(p0, 0x10);
  NativeVectorView objs;
  if (!read_native_vector(om, 0x08, 100000, &objs)) return false;

  constexpr std::int32_t kKingX = 9000, kLeftX = 3500, kRightX = 14500;
  constexpr std::int32_t kKingY[2] = {3000, 29000};
  constexpr std::int32_t kPrincY[2] = {6500, 25500};
  bool king_alive[2]{}, left_alive[2]{}, right_alive[2]{};
  int recognized = 0;
  auto **items = static_cast<void **>(objs.data);
  for (int i = 0; i < objs.count; ++i) {
    void *o = items[i];
    if (!process_range_is_readable(o, 0xb0) || read_field<std::int32_t>(o, 0xac) != -1) continue;
    const int owner = read_field<std::int32_t>(o, 0x78);
    if (owner < 0 || owner >= 2) continue;
    const int x = read_field<std::int32_t>(o, 0x7c);
    const int y = read_field<std::int32_t>(o, 0x80);
    std::int32_t hp = 0, max_hp = 0;
    if (!read_hitpoints_and_shield(o, &hp, &max_hp, nullptr, nullptr, nullptr)) continue;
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

// 仅读取引擎加载后的原始等级和塔血，便于核对收藏与对战的等级口径。
void log_initial_levels(void *manager) {
  void *world = read_field<void *>(manager, 0xa8);
  for (int owner = 0; owner < kPlayerCount; ++owner) {
    PlayerStateView player{};
    if (!read_player_state(world, owner, &player)) continue;
    std::string slots;
    for (int i = 0; i < player.deck_slots.count; ++i) {
      CardStateView card{};
      if (!read_card_state(player, i, false, &card)) continue;
      slots += " " + std::to_string(card.card_id) + "=" +
               std::to_string(read_field<int>(card.battle_deck_slot, 0x18));
    }
    LOGI("开局卡牌等级原值 owner=%d%s", owner, slots.c_str());
    if (owner != 0) continue;
    void *om = read_field<void *>(player.player, 0x10);
    NativeVectorView objects{};
    if (!process_range_is_readable(om, 0x18) || !read_native_vector(om, 8, 100000, &objects)) continue;
    for (int i = 0; i < objects.count; ++i) {
      auto *obj = static_cast<void **>(objects.data)[i];
      if (!process_range_is_readable(obj, 0xb0) || read_field<int>(obj, 0xac) != -1) continue;
      int hp = 0, maximum = 0;
      if (read_hitpoints_and_shield(obj, &hp, &maximum, nullptr, nullptr, nullptr)) {
        LOGI("开局塔血 owner=%d x=%d maxHp=%d", read_field<int>(obj, 0x78),
             read_field<int>(obj, 0x7c), maximum);
      }
    }
  }
}

#if defined(FIRSTLIGHT_PPO)
#include "ppo_ability_v16.h"
#endif

bool build_ordinary_frame_json(void *manager, std::uint64_t generation, std::int32_t tick, char *buf, std::size_t cap) {
  if (!manager || !buf || cap < 4096) return false;
  void *world = read_field<void *>(manager, 0xa8);
  void *p0 = process_range_is_readable(world, 0xf0) ? read_field<void *>(world, 0xe0) : nullptr;
  void *om = process_range_is_readable(p0, 0x18) ? read_field<void *>(p0, 0x10) : nullptr;
  NativeVectorView obj_vec;
  if (!read_native_vector(om, 0x08, 100000, &obj_vec)) return false;

  BattleResultView result;
  if (!read_battle_result(world, &result)) return false;

  void *queue = read_field<void *>(manager, 0x38);
  const int queued = process_range_is_readable(queue, 0x18) ? read_field<int>(queue, 0x14) : -1;
  char world_result_json[32] = "null";
  char winner_json[32] = "null";
  if (result.finalized) {
    std::snprintf(world_result_json, sizeof(world_result_json), "%d", result.world_result_raw);
    if (result.world_result_raw == 0 || result.world_result_raw == 1) {
      std::snprintf(winner_json, sizeof(winner_json), "%d", result.world_result_raw);
    }
  }

  std::size_t used = 0;
  JsonWriter json(buf, cap, used);
  // 外层包：不附带 rich，使端上 mobile_fair.py 自动走本仓自训模型一致的 rich_synth 路径
  if (!json.append("{\"ok\":true,\"schema\":\"native-normal-tick-capture.v1\",\"atomic\":true,"
                   "\"source\":\"normal-player-v16\",\"maxObjects\":%d,"
                   "\"generation\":%llu,\"tick\":%d,\"ordinary\":{"
                   "\"ok\":true,\"generation\":%llu,\"stateEpoch\":%llu,"
                   "\"tick\":%d,\"steps\":%d,\"ended\":%s,\"finalized\":%s,"
                   "\"worldResult\":%s,\"worldResultRaw\":%d,\"winner\":%s,"
                   "\"crownsRaw\":[%d,%d],\"snapshotHandles\":0,"
                   "\"count\":%d,\"queuedCommands\":%d,\"players\":[",
                   kMaxObservedObjects, static_cast<unsigned long long>(generation), tick,
                   static_cast<unsigned long long>(generation), static_cast<unsigned long long>(generation), tick, tick,
                   result.finalized ? "true" : "false", result.finalized ? "true" : "false", world_result_json,
                   result.world_result_raw, winner_json, result.crowns_raw[0], result.crowns_raw[1], obj_vec.count,
                   queued)) {
    return false;
  }

  for (int owner = 0; owner < kPlayerCount; ++owner) {
    PlayerStateView ps;
    if (!read_player_state(world, owner, &ps)) return false;
    ps.crowns_raw = result.crowns_raw[owner];
    const std::uint64_t acct = (static_cast<std::uint64_t>(ps.account_id_high) << 32) | ps.account_id_low;
    if (!json.append("%s{\"owner\":%d,\"accountId\":%llu,\"accountIdHigh\":%u,"
                     "\"accountIdLow\":%u,\"elixirRaw\":%d,\"elixir\":%.4f,"
                     "\"crownsRaw\":%d,\"hand\":[",
                     owner == 0 ? "" : ",", owner, static_cast<unsigned long long>(acct), ps.account_id_high,
                     ps.account_id_low, ps.elixir_raw, static_cast<double>(ps.elixir_raw) / 10000.0, ps.crowns_raw)) {
      return false;
    }

    const auto *hand_slots = static_cast<const std::int32_t *>(ps.hand.data);
    int emitted = 0;
    for (int hi = 0; hi < ps.hand.count; ++hi) {
      if (hand_slots[hi] < 0) continue;
      CardStateView card;
      const bool sel_ok = read_card_state(ps, hand_slots[hi], true, &card);
      if (!sel_ok && !read_card_state(ps, hand_slots[hi], false, &card)) return false;
      const bool ok = sel_ok ? json.append("%s{\"handIndex\":%d,\"deckSlot\":%d,\"cardId\":%d,"
                                           "\"commandCardId\":%d,\"cardParameter\":%u,\"cost\":%d}",
                                           emitted == 0 ? "" : ",", hi, card.deck_slot, card.card_id,
                                           card.command_card_id, card.card_parameter, card.cost)
                             : json.append("%s{\"handIndex\":%d,\"deckSlot\":%d,\"cardId\":%d,"
                                           "\"cardParameter\":null,\"cost\":null}",
                                           emitted == 0 ? "" : ",", hi, card.deck_slot, card.card_id);
      if (!ok) return false;
      ++emitted;
    }

    if (!json.append("],\"cycle\":[")) return false;
    const auto *cycle_slots = static_cast<const std::int32_t *>(ps.cycle.data);
    for (int ci = 0; ci < ps.cycle.count; ++ci) {
      CardStateView card;
      if (!read_card_state(ps, cycle_slots[ci], false, &card)) return false;
      if (!json.append("%s{\"cycleIndex\":%d,\"deckSlot\":%d,\"cardId\":%d}", ci == 0 ? "" : ",", ci, card.deck_slot,
                       card.card_id)) {
        return false;
      }
    }

    if (!json.append("],\"nextCard\":")) return false;
    if (ps.cycle.count == 0) {
      if (!json.append("null")) return false;
    } else {
      CardStateView nc;
      if (!read_card_state(ps, cycle_slots[0], false, &nc)) return false;
      if (!json.append("{\"deckSlot\":%d,\"cardId\":%d}", nc.deck_slot, nc.card_id)) return false;
    }

    if (!json.append(",\"deck\":[")) return false;
    for (int ds = 0; ds < ps.deck_slots.count; ++ds) {
      CardStateView card;
      const bool sel_ok = read_card_state(ps, ds, true, &card);
      if (!sel_ok && !read_card_state(ps, ds, false, &card)) return false;
      if (!json.append("%s{\"deckSlot\":%d,\"cardId\":%d,\"commandCardId\":%d,\"cardParameter\":%u,\"cost\":%d,\"levelIndex\":%d}",
                       ds == 0 ? "" : ",", card.deck_slot, card.card_id, card.command_card_id, card.card_parameter,
                       sel_ok ? card.cost : 0, read_field<int>(card.battle_deck_slot, 0x18))) {
        return false;
      }
    }
    if (!json.end_array()) return false;
#if defined(FIRSTLIGHT_PPO)
    if (manager == g_training_manager) {
      char abilities[4096]{};
      std::size_t length = 0;
      JsonWriter writer(abilities, sizeof(abilities), length);
      const bool valid = training_abilities(writer, ps, owner, obj_vec);
      if (!json.raw("abilityRuntime", valid ? abilities : "null")) return false;
    }
#endif
    if (!json.end_object()) return false;
  }

  if (!json.append("],\"objects\":[")) return false;
  auto **objects = static_cast<void **>(obj_vec.data);
  const int limit = std::min(obj_vec.count, kMaxObservedObjects);
  bool truncated = obj_vec.count > kMaxObservedObjects;
  int returned = 0;
  for (int i = 0; i < limit; ++i) {
    void *obj = objects[i];
    if (!obj) {
      if (!json.append("%s{\"slot\":%d,\"null\":true}", returned == 0 ? "" : ",", i)) {
        truncated = true;
        break;
      }
      ++returned;
      continue;
    }
    if (!process_range_is_readable(obj, 0xb0)) return false;
    const std::uint32_t oid = read_field<std::uint32_t>(obj, 0x08);
    if (oid == 0) {
      if (!json.append("%s{\"slot\":%d,\"null\":true}", returned == 0 ? "" : ",", i)) return false;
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
    if (process_range_is_readable(logic_data, 0x44)) {
      data_gid = read_field<std::uint32_t>(logic_data, 0x40);
    }
    std::int32_t hp = 0, max_hp = 0, sh = 0, max_sh = 0;
    bool has_sh = false;
    const bool has_hp = read_hitpoints_and_shield(obj, &hp, &max_hp, &has_sh, &sh, &max_sh);

    char item[512]{};
    int w = 0;
    if (has_hp && has_sh) {
      w = std::snprintf(item, sizeof(item),
                        "%s{\"slot\":%d,\"nativeObjectId\":%u,\"owner\":%d,\"cardId\":%d,\"dataGlobalId\":%u,"
                        "\"x\":%d,\"y\":%d,\"targetX\":%d,\"targetY\":%d,\"objectIndex\":%d,\"secondaryIndex\":%d,"
                        "\"hp\":%d,\"maxHp\":%d,\"shield\":%d,\"maxShield\":%d}",
                        returned == 0 ? "" : ",", i, oid, owner, card_id, data_gid, x, y, tx, ty, obj_idx, sec_idx, hp,
                        max_hp, sh, max_sh);
    } else if (has_hp) {
      w = std::snprintf(item, sizeof(item),
                        "%s{\"slot\":%d,\"nativeObjectId\":%u,\"owner\":%d,\"cardId\":%d,\"dataGlobalId\":%u,"
                        "\"x\":%d,\"y\":%d,\"targetX\":%d,\"targetY\":%d,\"objectIndex\":%d,\"secondaryIndex\":%d,"
                        "\"hp\":%d,\"maxHp\":%d}",
                        returned == 0 ? "" : ",", i, oid, owner, card_id, data_gid, x, y, tx, ty, obj_idx, sec_idx, hp,
                        max_hp);
    } else {
      w = std::snprintf(item, sizeof(item),
                        "%s{\"slot\":%d,\"nativeObjectId\":%u,\"owner\":%d,\"cardId\":%d,\"dataGlobalId\":%u,"
                        "\"x\":%d,\"y\":%d,\"targetX\":%d,\"targetY\":%d,\"objectIndex\":%d,\"secondaryIndex\":%d,"
                        "\"hp\":null,\"maxHp\":null}",
                        returned == 0 ? "" : ",", i, oid, owner, card_id, data_gid, x, y, tx, ty, obj_idx, sec_idx);
    }
    if (w < 0 || static_cast<std::size_t>(w) >= sizeof(item) || used + static_cast<std::size_t>(w) + 128 >= cap) {
      truncated = true;
      break;
    }
    std::memcpy(buf + used, item, static_cast<std::size_t>(w));
    used += static_cast<std::size_t>(w);
    buf[used] = '\0';
    ++returned;
  }
  return json.append("],\"returned\":%d,\"truncated\":%s}}", returned, truncated ? "true" : "false") && !truncated;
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

void process_local_commands(void *manager, int tick) {
  std::deque<std::shared_ptr<LocalCommand>> reqs;
  {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    reqs.swap(g_local_commands);
  }
  for (auto &req : reqs) {
    const bool active = req->generation == g_generation && g_battle_running.load();
    const auto receipt = submit_local_command(manager, tick, *req, active);
    LOGI("AI 命令处理 owner=%d observed=%d tick=%d due=%d card=%d receipt=%s",
         req->owner, req->observed, tick, req->due, req->expected_card, receipt.c_str());
    {
      std::lock_guard<std::mutex> lock(g_local_mutex);
      req->result = receipt;
      req->complete = true;
    }
    g_local_cv.notify_all();
  }
}

bool start_cold_player_scene(void *parsed, void *ctx_a, void *ctx_b) {
  void *singleton = g_get_game_mode();
  void *messaging = read_field<void *>(reinterpret_cast<const void *>(g_libg_base + kMessagingGlobalSlotOffset), 0);
  if (!process_range_is_readable(singleton, 0x60) || !process_range_is_readable(messaging, 0x40)) {
    LOGE("建局失败：singleton=%p messaging=%p", singleton, messaging);
    return false;
  }
  reinterpret_cast<void (*)(void *, int, int)>(g_libg_base + kMessagingSetAccountIdOffset)(messaging, 0, 1);

  void *source = g_new(kGameStateManagerSize);
  g_gs_ctor(source, 1, ctx_a, ctx_b, 0);
  g_gs_setup(source, 1);
  g_gs_load(source, parsed, nullptr, nullptr);
  log_initial_levels(source);
  void *packet = nullptr;
  std::uint32_t bytes = 0;
  if (!create_state_snapshot(source, &packet, &bytes)) {
    LOGE("建局失败：create_state_snapshot 返回空");
    g_gs_destroy(source);
    g_gs_base_destroy(source);
    g_delete(source);
    return false;
  }
  g_stream_flip_read(static_cast<std::uint8_t *>(packet) + 8);
  g_offline_active.store(true, std::memory_order_release);
  LOGI("创建原版对战场景 mode=4 subtype=1 snapshotBytes=%u priorMode=%d", bytes,
       read_field<int>(singleton, 0x38));

  reinterpret_cast<void (*)(void *)>(g_libg_base + kGameModeClearPendingOffset)(singleton);
  write_field<std::int32_t>(singleton, 0x08, 4);
  reinterpret_cast<void (*)(void *, int, int)>(g_libg_base + kGameModeSetNextOffset)(singleton, 4, 0);
  g_controller_transition(singleton);

  void *controller = read_field<void *>(singleton, 0x28);
  if (!process_range_is_readable(controller, 0x100) || read_field<int>(controller, 0x58) != 1) {
    LOGE("建局失败：controller=%p subtype=%d", controller,
         process_range_is_readable(controller, 0x60) ? read_field<int>(controller, 0x58) : -1);
    g_state_snapshot_delete(packet);
    g_gs_destroy(source);
    g_gs_base_destroy(source);
    g_delete(source);
    return false;
  }
  void *manager = read_field<void *>(controller, 0x90);
  void *channel = read_field<void *>(controller, 0x80);
  if (!process_range_is_readable(manager, kGameStateManagerSize) || !process_range_is_readable(channel, 0x30)) {
    LOGE("建局失败：manager=%p channel=%p", manager, channel);
    g_state_snapshot_delete(packet);
    g_gs_destroy(source);
    g_gs_base_destroy(source);
    g_delete(source);
    return false;
  }

  const int accepted = reinterpret_cast<int (*)(void *, void *)>(g_libg_base + kChannelDecodeSnapshotOffset)(channel, packet);
  void *world = read_field<void *>(manager, 0xa8);
  if (accepted && process_range_is_readable(world, 0x300)) {
    // JSON 快照是回放态 3；置为 0 激活玩家 HUD、触控下牌与命令队列，本地权威由 v16_local_authority 提供
    reinterpret_cast<void (*)(void *, int)>(g_libg_base + kWorldSetStateOffset)(world, 0);
  }
  g_scene_manager = manager;
  g_scene_controller = controller;
  reinterpret_cast<void (*)(void *)>(g_libg_base + kGameModeClearPendingOffset)(singleton);
  g_state_snapshot_delete(packet);
  g_gs_destroy(source);
  g_gs_base_destroy(source);
  g_delete(source);
  LOGI("原版对战场景启动完成 accepted=%d tick=%d manager=%p world=%p", accepted, g_gs_tick(manager), manager, world);
  return accepted != 0;
}

// ============================================================================
// 7. 16.635.1 Inline Hooks
// ============================================================================

void settle_local_command_reservation(void *manager, void *command, int id) {
  if (!g_battle_running.load() || manager != g_scene_manager || id <= 0) return;
  PlayerStateView ps;
  if (!read_player_state(read_field<void *>(manager, 0xa8), 0, &ps)) return;
  if (read_field<std::uint32_t>(command, 0x14) != ps.account_id_high ||
      read_field<std::uint32_t>(command, 0x18) != ps.account_id_low) {
    return;
  }
  void *prediction = read_field<void *>(ps.player, 0x248);
  if (!process_range_is_readable(prediction, 0x30)) return;
  for (std::size_t off : {0x10u, 0x20u}) {
    const int cnt = read_field<int>(prediction, off + 0x0c);
    auto **records = read_field<void **>(prediction, off);
    if (cnt < 1 || cnt > 64 || !process_range_is_readable(records, static_cast<std::size_t>(cnt) * 8)) continue;
    for (int i = 0; i < cnt; ++i) {
      void *rec = records[i];
      if (!process_range_is_readable(rec, 0x34) || read_field<int>(rec, 0) != id) continue;
      const int cost = read_field<int>(rec, 0x10);
      if (cost <= 0 || cost > 20) continue;
      write_field<int>(rec, 0x10, 0);
      LOGI("核销人类玩家圣水预扣 tick=%d id=%d cost=%d elixirRaw=%d staged=%d", g_gs_tick(manager), id, cost,
           ps.elixir_raw, off == 0x20 ? 1 : 0);
    }
  }
}

int v16_card_deploy_execute(void *command, void *manager, int phase, int feedback) {
  if (phase & 2) settle_local_command_reservation(manager, command, read_field<int>(command, 0x50));
  return g_orig_card_execute(command, manager, phase, feedback);
}

int v16_ability_execute(void *command, void *manager, int phase, int feedback) {
  if (phase & 2) settle_local_command_reservation(manager, command, read_field<int>(command, 0x34));
  return g_orig_ability_execute(command, manager, phase, feedback);
}

std::int32_t v16_local_authority(void *manager) {
#if defined(FIRSTLIGHT_PPO)
  if (manager && manager == g_training_manager) return 1;
#endif
  if (manager && manager == g_scene_manager) return 1;
  return g_orig_local_authority(manager);
}

void v16_bad_connection_show(void *) {
  // 离线版加载本地资源时没有网络连接，加载错误由启动器单独报告。
}

void v16_client_reload(void *app) {
  if (g_boot_ready.load(std::memory_order_acquire) && g_scene_controller) {
    if (process_range_is_readable(app, 0x250)) {
      static_cast<std::uint8_t *>(app)[0x24b] = 0;
    }
    LOGI("切回前台：保留当前离线大厅/对局状态，拦截重载");
    return;
  }
  g_orig_client_reload(app);
}

void v16_pending_event_setter(void *game_app, std::int32_t event, std::int32_t arg, void *a, void *b, void *c) {
  // 离线客户端无服务器连接，永久拦截网络断线/重连弹窗事件（event=1/2/3），
  // 防止启动阶段或对战中弹出系统 Connection error 遮挡大厅与战场。
  if (event == 1 || event == 2 || event == 3) {
    static std::atomic<std::uint64_t> suppressed{0};
    const auto n = suppressed.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 5) {
      LOGI("已抑制离线连接错误弹窗事件 #%llu event=%d arg=%d", static_cast<unsigned long long>(n), event, arg);
    }
    return;
  }
  g_orig_pending_event_setter(game_app, event, arg, a, b, c);
}

void v16_main_battle_click(void *page, void *clicked) {
#if defined(FIRSTLIGHT_PPO)
  // 训练进程只接收宿主的建局请求。
  return;
#endif
  if (g_boot_ready.load(std::memory_order_acquire) && g_deck_storage && process_range_is_readable(page, 0x150)) {
    // 16.635.1: Battle 按钮 wrapper 位于 page+0x148
    void *wrapper = read_field<void *>(page, 0x148);
    void *btn = process_range_is_readable(wrapper, 0x30) ? read_field<void *>(wrapper, 0x28) : nullptr;
    const bool matched = (btn != nullptr && btn == clicked);
    LOGI("主大厅点击事件 page=%p wrapper=%p btn=%p clicked=%p matched=%d", page, wrapper, btn, clicked,
         matched ? 1 : 0);
    if (matched) {
      LOGI("拦截到主大厅 Battle 按钮点击，弹出模型选择框");
      firstlight::RequestBattlePickerFromGameThread();
      return;
    }
  }
  g_orig_main_battle_click(page, clicked);
}

void v16_home_mode_update(void *scene, float dt1, float dt2) {
  if (g_offline_active.load(std::memory_order_acquire) && process_range_is_readable(scene, 0x4d8)) {
    // 16.635.1: 跳过在线服务条款弹窗（原 15.535 为 0x49a，16.635.1 为 0x4d2）
    static_cast<std::uint8_t *>(scene)[0x4d2] = 1;
  }
  g_orig_home_mode_update(scene, dt1, dt2);
  if (g_home_initializing && g_home_object) {
    void *col_owner = read_field<void *>(g_home_object, 0x28);
    void *collection = process_range_is_readable(col_owner, 8) ? read_field<void *>(col_owner, 0) : nullptr;
    if (process_range_is_readable(collection, 0x30)) {
      auto **supports = read_field<void **>(collection, 0x20);
      const int cnt = read_field<int>(collection, 0x2c);
      for (int i = 0; i < cnt && i < 16; ++i) {
        if (!process_range_is_readable(supports + i, 8)) break;
        void *sp = supports[i];
        void *asset = process_range_is_readable(sp, 0x28) ? read_field<void *>(sp, 0x18) : nullptr;
        if (!process_range_is_readable(asset, 0x44)) continue;
        const int tid = read_field<int>(asset, 0x40);
        for (const auto &sc : kLocalSupportCards) {
          if (sc.id == tid) {
            write_field<int>(sp, 0x20, sc.level);
            LOGI("收藏塔楼 id=%d 等级索引=%d", tid, read_field<int>(sp, 0x20));
          }
        }
      }
    }
    g_home_initializing = false;
  }
  g_decks_restoring = false;
  static unsigned save_frames = 0;
  if (g_offline_active.load(std::memory_order_acquire) && ++save_frames % 60 == 0) {
    save_local_decks();
  }
}

void v16_game_state_step(void *manager) {
  if (g_battle_running.load(std::memory_order_acquire) && manager == g_scene_manager && !g_result_shown) {
    const int tick = g_gs_tick(manager);
    process_local_commands(manager, tick);
    BattleResultView res;
    const bool terminal = read_battle_result(read_field<void *>(manager, 0xa8), &res) && res.finalized;
    if (terminal) g_terminal_tick.store(tick, std::memory_order_release);
    if (tick > 0 && tick != g_last_capture_tick && (terminal || tick % 5 == 0)) {
      if (g_last_capture_tick < 0) {
        LOGI("对局首帧观测 tick=%d generation=%llu", tick, static_cast<unsigned long long>(g_generation));
      }
      g_last_capture_tick = tick;
      static std::unique_ptr<char[]> buffer(new char[kObservationBufferBytes]);
      const bool ok = build_ordinary_frame_json(manager, g_generation, tick, buffer.get(), kObservationBufferBytes);
      if (tick % 100 == 0 || terminal) {
        LOGI("采集观测帧 tick=%d ok=%d bytes=%zu terminal=%d", tick, ok ? 1 : 0, ok ? std::strlen(buffer.get()) : 0,
             terminal ? 1 : 0);
      }
      {
        std::lock_guard<std::mutex> lock(g_local_mutex);
        if (!ok || g_local_frames.size() >= 32) {
          g_battle_running.store(false);
          LOGE("观测帧入队失败 tick=%d ok=%d backlog=%zu", tick, ok ? 1 : 0, g_local_frames.size());
        } else {
          g_local_frames.push_back(LocalFrame{tick, terminal, std::string(buffer.get())});
          if (terminal) {
            g_terminal_tick.store(tick, std::memory_order_release);
            for (auto &req : g_local_commands) {
              req->result = "{\"ok\":true,\"terminalCanceled\":true,\"executeTick\":" + std::to_string(tick) + "}";
              req->complete = true;
            }
            g_local_commands.clear();
          }
        }
      }
      g_local_cv.notify_all();
      if (terminal && !g_result_shown) {
        g_result_shown = true;
        LOGI("对局终局 generation=%llu tick=%d winner=%d crowns=[%d,%d]",
             static_cast<unsigned long long>(g_generation), tick, res.world_result_raw, res.crowns_raw[0],
             res.crowns_raw[1]);
        LocalJavaEnv java;
        if (java.env && g_runtime_class && g_mid_show_result) {
          java.env->CallStaticVoidMethod(g_runtime_class, g_mid_show_result, static_cast<jlong>(g_generation),
                                         static_cast<jint>(res.world_result_raw));
        }
      }
    }
  }
  g_orig_gs_step(manager);
}

#if defined(FIRSTLIGHT_PPO)
void close_training_match();
void close_training_group();
#endif

void process_scene_requests_on_game_thread() {
  static std::string published_deck;
  // 窗口重建后旧场景已销毁。只在游戏线程清理，保留进程级配置和递增的对局编号。
  if (g_restart_requested.exchange(false)) {
#if defined(FIRSTLIGHT_PPO)
    close_training_group();
    close_training_match();
#endif
    g_battle_running.store(false);
    g_offline_active.store(false);
    g_home_requested.store(false);
    g_home_admitted = g_home_initializing = g_decks_restoring = g_result_shown = false;
    g_scene_controller = g_scene_manager = g_deck_storage = g_home_object = nullptr;
    g_terminal_tick.store(-1);
    g_last_capture_tick = -1;
    published_deck.clear();
    {
      std::lock_guard<std::mutex> lock(g_local_mutex);
      g_expected_request = 0;
      g_pending_fixture.clear();
      g_local_commands.clear();
      g_local_frames.clear();
    }
    g_local_cv.notify_all();
    firstlight::ForgetBattlePickerRequest();
    LOGI("游戏窗口重建，重新加载离线大厅");
  }
  // 1. 返回大厅请求
  if (g_home_requested.exchange(false)) {
    g_battle_running.store(false);
    g_scene_manager = nullptr;
    g_deck_storage = nullptr;
    g_home_object = nullptr;
    g_local_cv.notify_all();
    std::string fixture;
    {
      std::lock_guard<std::mutex> lock(g_local_mutex);
      fixture = g_boot_fixture;
    }
    void *parsed = parse_json_text(fixture.c_str());
    const bool ok = parsed && start_cold_home_scene(parsed, g_get_ctx_a(), g_get_ctx_b());
    release_json_object(parsed);
    firstlight::ForgetBattlePickerRequest();
    LOGI("返回离线大厅 result=%d", ok ? 1 : 0);
  }

  // 2. 首次启动进入大厅
  if (!g_home_admitted) {
    if (!g_boot_ready.load(std::memory_order_acquire) || !inspect_content_runtime()) return;
    g_home_admitted = true;
    std::string fixture;
    {
      std::lock_guard<std::mutex> lock(g_local_mutex);
      fixture = g_boot_fixture;
    }
    std::int32_t loc = 0;
    void *ctx_a = g_get_ctx_a();
    void *ctx_b = g_get_ctx_b();
    LOGI("离线内容资源已就绪，开始冷启离线大厅");
    if (!extract_location_id(fixture.c_str(), &loc) || !validate_empty_match_streams(fixture.c_str()) ||
        !prewarm_location_tilemap(ctx_a, loc)) {
      LOGE("初始对局配置校验或 TileMap 预热失败");
      return;
    }
    void *parsed = parse_json_text(fixture.c_str());
    const bool ok = parsed && start_cold_home_scene(parsed, ctx_a, ctx_b);
    release_json_object(parsed);
    LOGI("离线大厅首次冷启结果=%d", ok ? 1 : 0);
    return;
  }

  if (!g_deck_storage) return;

  // 3. 在线改名同步
  std::string pending_name;
  {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    pending_name.swap(g_pending_name);
  }
  if (!pending_name.empty()) {
    void *client = reinterpret_cast<void *(*)()>(g_libg_base + kReplayBattleClientGetterOffset)();
    void *profile = client ? reinterpret_cast<void *(*)(void *)>(g_libg_base + kReplayBattleClientProfileOffset)(client) : nullptr;
    LibgString val;
    if (process_range_is_readable(profile, 0x88) && initialize_libg_string(pending_name.c_str(), &val)) {
      reinterpret_cast<void (*)(void *, void *)>(g_libg_base + kProfileSetAvatarNameOffset)(profile, &val);
      LOGI("玩家昵称已更新 bytes=%zu", pending_name.size());
    }
  }

  // 4. 定期向 Java 同步当前卡组（供 AI 对手和选择框展示）
  static unsigned pub_frames = 0;
  if (++pub_frames % 30 == 0) {
    const std::string deck = current_local_deck_json();
    if (deck != published_deck) {
      LocalJavaEnv java;
      if (java.env && g_runtime_class && g_mid_update_player_deck) {
        jstring val = java.env->NewStringUTF(deck.c_str());
        java.env->CallStaticVoidMethod(g_runtime_class, g_mid_update_player_deck, val);
        java.env->DeleteLocalRef(val);
        published_deck = deck;
        LOGI("已同步当前卡组到 Java，完整=%d", !deck.empty());
      }
    }
  }

  // 5. 消费 Battle 选择框提交的开战请求
  firstlight::ReadyBattleRequest ready;
  if (firstlight::TakeReadyBattleRequest(&ready)) {
    const std::string deck = current_local_deck_json();
    if (deck.empty()) {
      LocalJavaEnv java;
      if (java.env && g_runtime_class && g_mid_show_result) {
        java.env->CallStaticVoidMethod(g_runtime_class, g_mid_show_result, static_cast<jlong>(0), static_cast<jint>(-3));
      }
    } else {
      {
        std::lock_guard<std::mutex> lock(g_local_mutex);
        g_expected_request = ready.request_id;
      }
      LocalJavaEnv java;
      if (java.env && g_runtime_class && g_mid_prepare_match) {
        jstring id = java.env->NewStringUTF(ready.ai_id);
        jstring cards = java.env->NewStringUTF(deck.c_str());
        java.env->CallStaticVoidMethod(g_runtime_class, g_mid_prepare_match, static_cast<jlong>(ready.request_id), id,
                                       cards);
        java.env->DeleteLocalRef(id);
        java.env->DeleteLocalRef(cards);
      }
    }
  }

  // 6. 消费 Java 准备好的对局 fixture 并进入原版战场
  std::string fixture;
  {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    fixture.swap(g_pending_fixture);
  }
  if (fixture.empty()) return;

  std::int32_t loc = 0;
  if (!validate_empty_match_streams(fixture.c_str()) || !extract_location_id(fixture.c_str(), &loc) ||
      !prewarm_location_tilemap(g_get_ctx_a(), loc)) {
    LOGE("对局 fixture 校验失败");
    return;
  }
  save_local_decks();
  g_deck_storage = nullptr;
  g_home_object = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    ++g_generation;
    g_local_frames.clear();
    g_local_commands.clear();
    g_result_shown = false;
    g_last_capture_tick = -1;
    g_terminal_tick.store(-1, std::memory_order_release);
  }
  void *parsed = parse_json_text(fixture.c_str());
  const bool ok = parsed && start_cold_player_scene(parsed, g_get_ctx_a(), g_get_ctx_b());
  release_json_object(parsed);
  if (ok) {
    g_battle_running.store(true, std::memory_order_release);
    LocalJavaEnv java;
    if (java.env && g_runtime_class && g_mid_battle_created) {
      java.env->CallStaticVoidMethod(g_runtime_class, g_mid_battle_created, static_cast<jlong>(g_generation));
    }
  } else {
    g_home_requested.store(true);
  }
  LOGI("本地对战启动结果=%d generation=%llu", ok ? 1 : 0, static_cast<unsigned long long>(g_generation));
}

#if defined(FIRSTLIGHT_PPO)
#include "probe_sha256.h"
#include "ppo_bridge_v16.h"
#endif

void v16_game_mode_update(void *singleton, float seconds) {
  process_scene_requests_on_game_thread();
  if (g_boot_ready.load(std::memory_order_acquire) && !g_foreground.load(std::memory_order_acquire)) {
    seconds = 0.0f;
  }
#if defined(FIRSTLIGHT_PPO)
  process_training_requests();
#endif
  if (g_battle_running.load(std::memory_order_acquire) && g_scene_manager && !g_result_shown) {
    process_local_commands(g_scene_manager, g_gs_tick(g_scene_manager));
    std::lock_guard<std::mutex> lock(g_local_mutex);
    if (g_local_frames.size() >= 2) {
      seconds = 0.0f;
      static unsigned paced = 0;
      if (++paced % 300 == 1) {
        LOGI("对战时钟背压等待 AI 推理 tick=%d backlog=%zu", g_gs_tick(g_scene_manager), g_local_frames.size());
      }
    }
  }
  g_orig_game_mode_update(singleton, seconds);
}

// ============================================================================
// 8. 探针初始化与全部 Hook 安装
// ============================================================================

bool bootstrap_v16_probe() {
  if (g_bootstrapped.load(std::memory_order_acquire)) return true;
  LibgInfo info;
  dl_iterate_phdr(&find_libg_cb, &info);
  if (!info.base) {
    LOGI("libg.so 尚未加载，等待后续引导");
    return false;
  }
  char build_id[41]{};
  if (!read_libg_build_id(info, build_id) || std::strcmp(build_id, kExpectedLibgBuildId) != 0) {
    LOGE("libg.so Build ID 不匹配 expected=%s actual=%s path=%s", kExpectedLibgBuildId, build_id, info.path.c_str());
    return false;
  }
  if (!g_bootstrapped.exchange(true, std::memory_order_acq_rel)) {
    g_libg_base = info.base;
    LOGI("已绑定 16.635.1 libg.so base=%p buildId=%s", reinterpret_cast<void *>(g_libg_base), build_id);

    if (!install_translated_sha256_shim(g_libg_base)) {
      LOGE("转译 SHA256 兼容补丁安装失败，终止探针初始化");
      return false;
    }

    // 绑定引擎函数指针
    g_new = reinterpret_cast<FnNew>(g_libg_base + kOperatorNewOffset);
    g_delete = reinterpret_cast<FnDelete>(g_libg_base + kOperatorDeleteOffset);
    g_get_game_mode = reinterpret_cast<FnGetSingleton>(g_libg_base + kReplayManagerGetterOffset);
    g_get_ctx_a = reinterpret_cast<FnGetContext>(g_libg_base + kGameStateContextAOffset);
    g_get_ctx_b = reinterpret_cast<FnGetContext>(g_libg_base + kGameStateContextBOffset);
    g_logic_data_by_id = reinterpret_cast<FnLogicDataById>(g_libg_base + kLogicDataByGlobalIdOffset);
    g_tilemap_lookup = reinterpret_cast<FnTileMapLookup>(g_libg_base + kLocationTileMapLookupOffset);
    g_tilemap_ensure = reinterpret_cast<FnTileMapEnsure>(g_libg_base + kLocationTileMapEnsureOffset);
    g_gs_ctor = reinterpret_cast<FnGsCtor>(g_libg_base + kGameStateConstructorOffset);
    g_gs_setup = reinterpret_cast<FnGsSetup>(g_libg_base + kGameStateSetupOffset);
    g_gs_destroy = reinterpret_cast<FnGsDestroy>(g_libg_base + kGameStateDestroyOffset);
    g_gs_base_destroy = reinterpret_cast<FnGsDestroy>(g_libg_base + kGameStateBaseDestroyOffset);
    g_gs_load = reinterpret_cast<FnGsLoad>(g_libg_base + kGameStateLoadOffset);
    g_gs_tick = reinterpret_cast<FnGsTick>(g_libg_base + kGameStateTickOffset);
    g_json_parse = reinterpret_cast<FnJsonParse>(g_libg_base + kJsonParseOffset);
    g_json_member_find = reinterpret_cast<FnJsonMemberFind>(g_libg_base + kJsonMemberFindOffset);
    g_cmd_parse = reinterpret_cast<void *>(g_libg_base + kLogicCommandParseOffset);
    g_cmd_append = reinterpret_cast<FnCmdAppend>(g_libg_base + kLogicCommandAppendOffset);
    g_state_snapshot = reinterpret_cast<void *>(g_libg_base + kStateSnapshotOffset);
    g_state_snapshot_delete = reinterpret_cast<FnSnapDelete>(g_libg_base + kStateSnapshotDeleteOffset);
    g_stream_flip_read = reinterpret_cast<FnStreamReset>(g_libg_base + kByteStreamFlipReadOffset);
    g_card_selection_build = reinterpret_cast<void *>(g_libg_base + kCardSelectionBuildOffset);
    g_controller_transition = reinterpret_cast<FnControllerTransition>(g_libg_base + kControllerTransitionOffset);

    // 全部 16.635.1 反汇编实锤入口指令指纹
    static constexpr std::uint8_t kGameModeUpdatePrologue[16] = {
        0xe9, 0x23, 0xbc, 0x6d, 0xfd, 0x7b, 0x01, 0xa9, 0xf5, 0x13, 0x00, 0xf9, 0xf4, 0x4f, 0x03, 0xa9};
    static constexpr std::uint8_t kHomeModeUpdatePrologue[16] = {
        0xff, 0x83, 0x06, 0xd1, 0xec, 0x8b, 0x00, 0xfd, 0xeb, 0x2b, 0x12, 0x6d, 0xe9, 0x23, 0x13, 0x6d};
    static constexpr std::uint8_t kMainBattleClickPrologue[16] = {
        0xff, 0x83, 0x01, 0xd1, 0xfd, 0x7b, 0x02, 0xa9, 0xf8, 0x5f, 0x03, 0xa9, 0xf6, 0x57, 0x04, 0xa9};
    static constexpr std::uint8_t kBadConnPrologue[16] = {
        0x08, 0xc4, 0x40, 0xf9, 0xa8, 0x00, 0x00, 0xb4, 0x29, 0x00, 0x80, 0x52, 0x0a, 0xf0, 0xa7, 0x52};
    static constexpr std::uint8_t kClientReloadPrologue[16] = {
        0xff, 0x83, 0x01, 0xd1, 0xfd, 0x7b, 0x02, 0xa9, 0xf7, 0x1b, 0x00, 0xf9, 0xf6, 0x57, 0x04, 0xa9};
    static constexpr std::uint8_t kPendingEventPrologue[16] = {
        0xff, 0x03, 0x03, 0xd1, 0xfd, 0x7b, 0x08, 0xa9, 0xf8, 0x5f, 0x09, 0xa9, 0xf6, 0x57, 0x0a, 0xa9};
    static constexpr std::uint8_t kGsStepPrologue[16] = {
        0xfd, 0x7b, 0xbd, 0xa9, 0xf5, 0x0b, 0x00, 0xf9, 0xf4, 0x4f, 0x02, 0xa9, 0xfd, 0x03, 0x00, 0x91};
    static constexpr std::uint8_t kLocalAuthPrologue[16] = {
        0xfd, 0x7b, 0xbe, 0xa9, 0xf3, 0x0b, 0x00, 0xf9, 0xfd, 0x03, 0x00, 0x91, 0x08, 0x54, 0x40, 0xf9};
    static constexpr std::uint8_t kCardExecPrologue[16] = {
        0xff, 0x43, 0x02, 0xd1, 0xfd, 0x7b, 0x03, 0xa9, 0xfc, 0x6f, 0x04, 0xa9, 0xfa, 0x67, 0x05, 0xa9};
    static constexpr std::uint8_t kAbilExecPrologue[16] = {
        0xfd, 0x7b, 0xba, 0xa9, 0xfb, 0x0b, 0x00, 0xf9, 0xfa, 0x67, 0x02, 0xa9, 0xf8, 0x5f, 0x03, 0xa9};

    void *unused = nullptr;
    bool all_ok = true;
    all_ok &= install_inline_hook(g_libg_base, kBadConnectionShowOffset, kBadConnPrologue,
                                  reinterpret_cast<const void *>(&v16_bad_connection_show), &unused, "离线断网图标抑制");
    all_ok &= install_inline_hook(g_libg_base, kGameAppReloadOffset, kClientReloadPrologue,
                                  reinterpret_cast<const void *>(&v16_client_reload),
                                  reinterpret_cast<void **>(&g_orig_client_reload), "切后台防重载");
    all_ok &= install_inline_hook(g_libg_base, kGameAppPendingEventSetterOffset, kPendingEventPrologue,
                                  reinterpret_cast<const void *>(&v16_pending_event_setter),
                                  reinterpret_cast<void **>(&g_orig_pending_event_setter), "离线连接错误弹窗抑制");
    all_ok &= install_inline_hook(g_libg_base, kMainBattlePageClickOffset, kMainBattleClickPrologue,
                                  reinterpret_cast<const void *>(&v16_main_battle_click),
                                  reinterpret_cast<void **>(&g_orig_main_battle_click), "主大厅 Battle 按钮拦截");
    all_ok &= install_inline_hook(g_libg_base, kHomeModeUpdateOffset, kHomeModeUpdatePrologue,
                                  reinterpret_cast<const void *>(&v16_home_mode_update),
                                  reinterpret_cast<void **>(&g_orig_home_mode_update), "大厅帧更新");
    all_ok &= install_inline_hook(g_libg_base, kLocalAuthorityOffset, kLocalAuthPrologue,
                                  reinterpret_cast<const void *>(&v16_local_authority),
                                  reinterpret_cast<void **>(&g_orig_local_authority), "本地对战权威判定");
    all_ok &= install_inline_hook(g_libg_base, kGameStateStepOffset, kGsStepPrologue,
                                  reinterpret_cast<const void *>(&v16_game_state_step),
                                  reinterpret_cast<void **>(&g_orig_gs_step), "战斗帧步进与采集");
    all_ok &= install_inline_hook(g_libg_base, kCardDeployExecuteOffset, kCardExecPrologue,
                                  reinterpret_cast<const void *>(&v16_card_deploy_execute),
                                  reinterpret_cast<void **>(&g_orig_card_execute), "出牌预扣圣水核销");
    all_ok &= install_inline_hook(g_libg_base, kAbilityExecuteOffset, kAbilExecPrologue,
                                  reinterpret_cast<const void *>(&v16_ability_execute),
                                  reinterpret_cast<void **>(&g_orig_ability_execute), "技能预扣圣水核销");
    all_ok &= install_inline_hook(g_libg_base, kGameModeUpdateOffset, kGameModeUpdatePrologue,
                                  reinterpret_cast<const void *>(&v16_game_mode_update),
                                  reinterpret_cast<void **>(&g_orig_game_mode_update), "GameMode 主循环驱动");
    LOGI("16.635.1 离线对战探针初始化完成 allHooksOk=%d", all_ok ? 1 : 0);
    if (!all_ok) return false;
#if defined(FIRSTLIGHT_PPO)
    start_training_control_server(info.path);
#endif
  }
  return true;
}

}  // namespace

// ============================================================================
// 9. JNI 导出（与 LocalBattleRuntime / GameApp 签名完全对齐）
// ============================================================================

extern "C" JNIEXPORT void JNICALL Java_com_supercell_titan_GameApp_nativeBootstrapProbe(JNIEnv *, jclass) {
  bootstrap_v16_probe();
}

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *) {
  g_java_vm = vm;
  JNIEnv *env = nullptr;
  if (vm && vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_OK && env) {
    firstlight::InitBattlePickerBridge(vm, env);
  }
  bootstrap_v16_probe();
  return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeAttach(JNIEnv *env,
                                                                                              jclass type) {
  if (g_runtime_class) {
    g_restart_requested.store(true, std::memory_order_release);
    return;
  }
  g_runtime_class = static_cast<jclass>(env->NewGlobalRef(type));
  g_mid_prepare_match = env->GetStaticMethodID(type, "prepareMatch", "(JLjava/lang/String;Ljava/lang/String;)V");
  g_mid_battle_created = env->GetStaticMethodID(type, "onNativeBattleCreated", "(J)V");
  g_mid_show_result = env->GetStaticMethodID(type, "showResult", "(JI)V");
  g_mid_update_player_deck = env->GetStaticMethodID(type, "updatePlayerDeck", "(Ljava/lang/String;)V");
  LOGI("LocalBattleRuntime JNI 回调绑定完成");
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeBootReady(JNIEnv *env, jclass,
                                                                                                 jstring value) {
  const char *text = env->GetStringUTFChars(value, nullptr);
  if (!text) return;
  {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    g_boot_fixture = text;
  }
  env->ReleaseStringUTFChars(value, text);
  g_boot_ready.store(true, std::memory_order_release);
  LOGI("Java 离线运行时就绪信号已收到");
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeSubmitMatch(JNIEnv *env, jclass,
                                                                                                   jlong request,
                                                                                                   jstring value) {
  const char *text = env->GetStringUTFChars(value, nullptr);
  if (!text) return;
  {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    if (static_cast<std::uint64_t>(request) == g_expected_request) {
      g_pending_fixture = text;
    }
  }
  env->ReleaseStringUTFChars(value, text);
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeRenamePlayer(JNIEnv *env, jclass,
                                                                                                    jstring value) {
  const char *text = env->GetStringUTFChars(value, nullptr);
  if (!text) return;
  if (*text && std::strlen(text) <= 128) {
    std::lock_guard<std::mutex> lock(g_local_mutex);
    g_pending_name = text;
  }
  env->ReleaseStringUTFChars(value, text);
}

extern "C" JNIEXPORT jstring JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nextFrame(JNIEnv *env, jclass,
                                                                                              jlong generation,
                                                                                              jint tick) {
  std::unique_lock<std::mutex> lock(g_local_mutex);
  bool ready = false;
  do {
    ready = g_local_cv.wait_for(lock, std::chrono::seconds(8), [&] {
      return !g_battle_running.load() || g_generation != static_cast<std::uint64_t>(generation) ||
             !g_local_frames.empty();
    });
  } while (!ready && !g_foreground.load() && g_battle_running.load());
  if (!ready || !g_battle_running.load() || g_generation != static_cast<std::uint64_t>(generation) ||
      g_local_frames.empty()) {
    return nullptr;
  }
  LocalFrame frame = std::move(g_local_frames.front());
  g_local_frames.pop_front();
  const bool initial = (tick == 0 && frame.tick == 5);
  if (!frame.terminal && !initial && frame.tick != tick) {
    LOGE("观测帧拍号不连续 wanted=%d actual=%d", tick, frame.tick);
    return nullptr;
  }
  lock.unlock();
  return env->NewStringUTF(frame.json.c_str());
}

extern "C" JNIEXPORT jstring JNICALL Java_com_firstlight_offline_LocalBattleRuntime_queueAction(
    JNIEnv *env, jclass, jlong generation, jint observed, jint due, jint hand, jint card, jint x, jint y,
    jboolean ability, jint object, jint secondary) {
  auto req = std::make_shared<LocalCommand>();
  req->generation = static_cast<std::uint64_t>(generation);
  req->observed = observed;
  req->due = due;
  req->hand = hand;
  req->expected_card = card;
  req->x = x;
  req->y = y;
  req->ability = (ability == JNI_TRUE);
  req->object_index = object;
  req->secondary_index = secondary;

  std::unique_lock<std::mutex> lock(g_local_mutex);
  const int term = g_terminal_tick.load(std::memory_order_acquire);
  if (g_generation == static_cast<std::uint64_t>(generation) && term >= 0) {
    const std::string resp = "{\"ok\":true,\"terminalCanceled\":true,\"executeTick\":" + std::to_string(term) + "}";
    return env->NewStringUTF(resp.c_str());
  }
  if (!g_battle_running.load() || g_generation != static_cast<std::uint64_t>(generation) ||
      g_local_commands.size() >= 4) {
    return env->NewStringUTF("{\"ok\":false,\"error\":\"inactive battle\"}");
  }
  g_local_commands.push_back(req);
  bool done = false;
  do {
    done = g_local_cv.wait_for(lock, std::chrono::seconds(2),
                               [&] { return req->complete || !g_battle_running.load(); });
  } while (!done && !g_foreground.load() && g_battle_running.load());
  if (!done || !req->complete) {
    req->cancelled.store(true);
    return env->NewStringUTF("{\"ok\":false,\"error\":\"action mailbox timed out\"}");
  }
  std::string resp = req->result;
  lock.unlock();
  return env->NewStringUTF(resp.c_str());
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeReturnHome(JNIEnv *, jclass) {
  g_home_requested.store(true, std::memory_order_release);
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeAbort(JNIEnv *, jclass,
                                                                                             jlong generation) {
  std::lock_guard<std::mutex> lock(g_local_mutex);
  if (g_generation == static_cast<std::uint64_t>(generation)) {
    g_battle_running.store(false);
    g_local_cv.notify_all();
  }
}

extern "C" JNIEXPORT void JNICALL Java_com_firstlight_offline_LocalBattleRuntime_nativeSetForeground(JNIEnv *, jclass,
                                                                                                     jboolean fg) {
  g_foreground.store(fg == JNI_TRUE, std::memory_order_release);
  LOGI("前后台切换 foreground=%d", fg == JNI_TRUE ? 1 : 0);
  g_local_cv.notify_all();
}
