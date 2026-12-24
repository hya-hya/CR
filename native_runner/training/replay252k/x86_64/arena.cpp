// 独立的 16.635.1 x86_64 离线进程。只接受经过指纹核对的本地训练批次。
// 此处的函数签名、偏移和结构大小只适用于对应的 x86_64 引擎构建。
#include <poll.h>
#define FIRSTLIGHT_PPO 1
#include "probe_json.h"
#include <android/asset_manager_jni.h>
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
#include <sys/uio.h>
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

#include "probe_sha256.h"
#include "battle_memory_v16.h"

using Addr = uintptr_t;
static uintptr_t lib;
static void *logic_context, *battle_context;
static thread_local void *g_training_manager;
static uint64_t g_training_generation;
static char g_training_match_hash[65];
constexpr int kTrainingCapacity = 1024;
constexpr int kManagerCommandContextOffset = 0x210;
static auto g_card_selection_build = (void *)nullptr;
static void cr_call_card_selection_build(void *slot, void *player, int alt, void *out, void *target) {
  reinterpret_cast<void (*)(void *, void *, void *, int)>(target)(out, slot, player, alt);
}
static void *(*g_json_parse)(LibgString *, void *, int);
static void (*g_cmd_append)(void *, void **);
static void *g_cmd_parse;
void cr_call_logic_command_parse(void *root, void *ctx, void **cmd, void *target) {
  reinterpret_cast<void (*)(void **, void *, void *)>(target)(cmd, root, ctx);
}
#define LOGE(...) fprintf(stderr, __VA_ARGS__)

#include "battle_json_v16.h"
#include "battle_actions_v16.h"

#include "ppo_ability_v16.h"
#include "ppo_protocol_v16.h"

int g_gs_tick(void *m) { return read_field<int>(m, 0x60); }
void g_orig_gs_step(void *m) { reinterpret_cast<void (*)(void *)>(lib + 0x1220770)(m); }
void close_training_match() {
  if (!g_training_manager)
    return;
  reinterpret_cast<void (*)(void *)>(lib + 0x121f950)(g_training_manager);
  reinterpret_cast<void (*)(void *)>(lib + 0x9ff0c0)(g_training_manager);
  ::operator delete(g_training_manager);
  g_training_manager = nullptr;
}
void configure_training_match(const std::string &fixture, bool) {
  if (g_training_manager || !sha256_bytes(fixture.data(), fixture.size(), g_training_match_hash))
    return;
  void *root = parse_json_text(fixture.c_str());
  if (!root)
    return;
  auto *mgr = ::operator new(0x240);
  reinterpret_cast<void (*)(void *, int, void *, void *, void *)>(lib + 0x121f390)(mgr, 1, logic_context,
                                                                                   battle_context, nullptr);
  reinterpret_cast<void (*)(void *, int)>(lib + 0x121f840)(mgr, 1);
  reinterpret_cast<void (*)(void *, void *, int, void *)>(lib + 0x1220470)(mgr, root, 0, nullptr);
  release_json_object(root);
  g_training_manager = mgr;
  if (g_gs_tick(mgr) || !process_range_is_readable(read_field<void *>(mgr, 0xa8), 0x1f0)) {
    close_training_match();
    return;
  }
  ++g_training_generation;
}
#define LOGI(...) ((void)0)
#define FL_FULL_OBSERVATIONS
#include "battle_frame_v16.h"
#include "ppo_world_v16.h"
#include "full_request.h"
#include "ppo_batch_v16.h"
using Str = LibgString;
template <class T> struct Array {
  T *data;
  int capacity, count;
};
struct Entry {
  int id, kind;
  Array<Str *> names;
};
static int locate(dl_phdr_info *i, size_t, void *) {
  if (i->dlpi_name && std::string(i->dlpi_name) == std::string(getenv("CR_ARCH")) + "/libg.so")
    lib = i->dlpi_addr;
  return 0;
}
static int serve();
extern "C" JNIEXPORT jint JNICALL Java_Arena_run(JNIEnv *env, jclass, jobject assets) {
  setbuf(stdout, nullptr);
  if (!getenv("CR_ARCH")) return 1;
  if (!dlopen((std::string(getenv("CR_ARCH")) + "/libg.so").c_str(), RTLD_NOW | RTLD_LOCAL)) {
    fprintf(stderr, "%s\n", dlerror());
    return 1;
  }
  dl_iterate_phdr(locate, nullptr);
  if (!lib)
    return 2;
  ((void (*)(AAssetManager *))(lib + 0x1369f00))(AAssetManager_fromJava(env, assets));
  ((void (*)())(lib + 0x14cd230))();
  auto *fs = ((void *(*)())(lib + 0x14cd2f0))();
  ((void (*)(void *))(lib + 0x14ceaf0))(fs);
  std::string res = "";
  ((void (*)(void *, const std::string *))(lib + 0x14cec00))(fs, &res);
  std::string update = "update/";
  ((void (*)(void *, const std::string *))(lib + 0x14cecb0))(fs, &update);
  Addr factory[1]{};
  ((void (*)(Addr *))(lib + 0x1368ce0))(factory);
  int settings = 1;
  ((void (*)(Addr *, const char *, int *))(lib + 0x1365ca0))(factory, "", &settings);
  std::string prefix = "asset:";
  ((void (*)(void *, const std::string *, const std::string *))(lib + 0x14cfb70))(fs, &res, &prefix);

  // 必须先向资源系统注册逻辑配置和数据类型，再打开原包数据库。
  // 颠倒顺序时即使表加载完成，增益目标筛选规则也会缺失。
  ((void (*)())(lib + 0xe4e910))();
  alignas(16) char db[0x420]{};
  ((void (*)(void *))(lib + 0x78f2d0))(db);
  if (!read_field<void *>(db, 0x400))
    return 4;
  ((void (*)())(lib + 0x851d50))();
  void *ctx = ((void *(*)())(lib + 0x851ea0))();
  auto *arr = ((Array<Entry *> * (*)())(lib + 0xf9fe10))();
  if (!ctx || !arr || arr->count != 161 || arr->capacity < arr->count || !arr->data)
    return 5;
  ((void (*)(void *))(lib + 0x851ce0))(arr);

  alignas(16) char listener[0x48]{};
  ((void (*)(void *))(lib + 0x14311a0))(listener);
  auto add = ((void (*)(void *, Str *, int, int, int, int, int))(lib + 0x14314f0));
  for (int i = 0; i < arr->count; i++) {
    Entry *e = arr->data[i];
    if (!e || e->names.count < 0 || e->names.count > e->names.capacity || (e->names.count && !e->names.data))
      return 5;
    for (int j = 0; j < e->names.count; j++)
      add(listener, e->names.data[j], -1, -1, -1, -1, 0);
  }
  ((void (*)(void *))(lib + 0x1431640))(listener);
  for (int i = 0; i < arr->count; i++) {
    bool loaded = ((bool (*)(void *, void *, int, int, int, int, int))(lib + 0xfa49e0))(ctx, arr, 0, 0, 1, i, 1);
    if (loaded != (i + 1 == arr->count))
      return 6;
  }
  if (!((int (*)(void *))(lib + 0xf4ee50))(ctx))
    return 6;
  auto *dbctx = read_field<void *>(ctx, 0x10b0);
  LibgString key{};
  if (!dbctx || !initialize_libg_string("logic/chaos_arena/chaos_config", &key) ||
      !((void *(*)(void *, void *))(lib + 0x13e4c10))(dbctx, &key))
    return 7;
  // Both supported offline fixtures need their map data loaded before creating worlds.
  for (int location : {15000199, 15000000}) {
    void *loc = ((void *(*)(void *, int))(lib + 0xf4b750))(ctx, location);
    if (!loc)
      return 8;
    ((void (*)(void *))(lib + 0x88dd30))(loc);
    if (!((void *(*)(void *))(lib + 0xf7fe30))(loc))
      return 8;
  }
  auto *ctxB = ((void *(*)())(lib + 0x1043a60))();
  logic_context = ctx;
  battle_context = ctxB;
  g_json_parse = reinterpret_cast<decltype(g_json_parse)>(lib + 0x13f6330);
  g_card_selection_build = reinterpret_cast<void *>(lib + 0xfb7ae0);
  g_cmd_parse = reinterpret_cast<void *>(lib + 0xeaaec0);
  g_cmd_append = reinterpret_cast<decltype(g_cmd_append)>(lib + 0xeaa010);
  if (!battle_context)
    return 9;
  return serve();
}

// 直接按建局顺序发送槽位缓冲区。流式套接字短写时从同一帧的剩余字节续传。
static bool send_frames(int fd, const std::vector<std::string_view> &frames) {
  iovec parts[kTrainingCapacity];
  for (size_t i = 0; i < frames.size(); ++i)
    parts[i] = {const_cast<char *>(frames[i].data()), frames[i].size()};
  size_t first = 0;
  while (first < frames.size()) {
    msghdr msg{};
    msg.msg_iov = parts + first;
    msg.msg_iovlen = std::min<size_t>(IOV_MAX, frames.size() - first);
    const ssize_t sent = sendmsg(fd, &msg, MSG_NOSIGNAL);
    if (sent < 0 && errno == EINTR) continue;
    if (sent <= 0) return false;
    size_t consumed = static_cast<size_t>(sent);
    while (consumed >= parts[first].iov_len) {
      consumed -= parts[first++].iov_len;
      if (!consumed) break;
    }
    if (consumed) {
      auto &part = parts[first];
      part.iov_base = static_cast<char *>(part.iov_base) + consumed;
      part.iov_len -= consumed;
    }
  }
  return true;
}

// Waydroid 与宿主共享内核。仅允许本次启动的宿主用户连接一次。
static int serve() {
  int server = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  strcpy(addr.sun_path, "batch.sock");
  if (server < 0 || bind(server, (sockaddr *)&addr, sizeof(addr)) || listen(server, 1) ||
      chmod(addr.sun_path, 0622))
    return 10;
  puts("READY");
  pollfd pending{server, POLLIN, 0};
  if (poll(&pending, 1, 30000) != 1)
    return 11;
  int fd = accept4(server, nullptr, nullptr, SOCK_CLOEXEC);
  close(server);
  unlink(addr.sun_path);
  ucred cred{};
  socklen_t len = sizeof(cred);
  auto *uid = getenv("CR_HOST_UID");
  if (fd < 0 || !uid || getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) || std::to_string(cred.uid) != uid)
    return 12;
  auto &g = fl16_batch::group();
  std::vector<std::string_view> frames;
  frames.reserve(kTrainingCapacity);
  std::string input;
  char block[32768];
  constexpr size_t limit = 4 * 1024 * 1024;
  for (;;) {
    ssize_t n = recv(fd, block, sizeof(block), 0);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0 || input.size() + n > limit)
      break;
    input.append(block, n);
    if (input.back() != '\n')
      continue;
    input.pop_back();
    if (input.find_first_of("\n\r\0", 0, 3) != std::string::npos)
      break;
    std::string_view cmd(input);
    if (cmd == "release") {
      g.clear(false);
      if (!training_send(fd, "{\"ok\":true}\n"))
        break;
    } else {
      const char *err = "无效的满批请求";
      if (!g.count && cmd.substr(0, 8) == "group 5 " &&
          (std::count(cmd.begin(), cmd.end(), '\t') == kTrainingCapacity - 1 ||
           std::count(cmd.begin(), cmd.end(), '\t') == 255)) {
        err = g.create(cmd.substr(5));
        if (!err) {
          for (int i = 0; i < g.count; ++i) {
            auto &slot = g.slots[i];
            slot.steps = 1;
            slot.request = "initial";
          }
        }
      } else if (!g.indexed && cmd.substr(0, 8) == "roll v4 " && (g.count == kTrainingCapacity || g.count == 256)) {
        auto args = cmd.substr(8);
        err = nullptr;
        for (int i = 0; i < g.count; ++i) {
          const auto sep = args.find('\t');
          if ((sep == args.npos) != (i == g.count - 1)) {
            err = "完整观测批次槽数不符";
            break;
          }
          auto &slot = g.slots[i];
          slot.request = args.substr(0, sep);
          slot.steps = !slot.request.empty();
          if (sep != args.npos) args.remove_prefix(sep + 1);
        }
      } else if (!g.count && (cmd.substr(0, 8) == "group 4 " || cmd.substr(0, 8) == "group 2 ") && std::count(cmd.begin(), cmd.end(), '\t') == kTrainingCapacity - 1)
        err = g.create(cmd.substr(5));
      else if (g.indexed && cmd.substr(0, 5) == "roll " && g.count == kTrainingCapacity)
        err = g.prepare(cmd.substr(4));
      frames.clear();
      auto result = err ? training_error(err) : g.execute(&frames);
      if (result.find('\n') == std::string::npos)
        result += '\n';
      if (!training_send(fd, result) || err || !send_frames(fd, frames))
        break;
    }
    input.clear();
  }
  close(fd);
  g.clear(true);
  return 0;
}
