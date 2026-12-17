#pragma once

#include "ppo_files_v16.h"

// 仅在独立的 com.firstlight.ppo 构建中编译。控制线程只处理本地传输和文件摘要。
// 每个连接独占一个单局或一组独立的无界面管理器，没有墙钟驱动或 Java 玩家。
constexpr char kTrainingSocket[] = "firstlight.ppo.v16";
constexpr std::size_t kTrainingLineLimit = 65536;
std::string g_training_lib_path;
std::uint64_t g_training_generation = 0;
char g_training_match_hash[65]{};

void close_training_match() {
  if (!g_training_manager) return;
  g_gs_destroy(g_training_manager);
  g_gs_base_destroy(g_training_manager);
  g_delete(g_training_manager);
  g_training_manager = nullptr;
  g_training_match_hash[0] = '\0';
}

std::string training_error(const char *reason) {
  return std::string("{\"ok\":false,\"error\":\"") + reason + "\"}";
}

std::string training_identity(TrainingFiles &files, const std::string &previous, bool confirm) {
  if (!previous.empty() && !files.unchanged()) return training_error("训练文件在会话内发生变化");
  if (confirm) return previous.empty() ? training_error("尚未核验训练文件") : previous;
  Dl_info probe{};
  if (!dladdr(reinterpret_cast<const void *>(&training_identity), &probe) || !probe.dli_fname) {
    return training_error("无法定位训练桥文件");
  }
  const char *paths[] = {probe.dli_fname, g_training_lib_path.c_str(),
                         "/data/data/" FIRSTLIGHT_PACKAGE_NAME "/update/assets.scdb",
                         "/data/data/" FIRSTLIGHT_PACKAGE_NAME "/update/fingerprint.json"};
  // 不支持文件监视的设备仍逐次计算完整摘要，绝不只凭时间戳复用。
  const bool watching = !previous.empty() || files.bind(paths);
  char engine[65]{}, bridge[65]{}, assets[65]{}, fingerprint[65]{};
  if ((watching && !files.unchanged()) || !sha256_file(paths[0], bridge) || !sha256_file(paths[1], engine) || !sha256_file(paths[2], assets) ||
      !sha256_file(paths[3], fingerprint) || (watching && !files.unchanged())) {
    LOGE("无法核实 PPO 运行时文件，错误号=%d", errno);
    return training_error("无法读取引擎、桥或资源文件");
  }
  char data[1024]{};
  std::snprintf(data, sizeof(data),
                "{\"ok\":true,\"service\":\"fl16-ppo-bridge\",\"version\":2,\"protocol\":\"cr-offline-ppo-v1\","
                "\"engine_version\":\"16.635.1\",\"abi\":\"arm64-v8a\",\"offline_only\":true,"
                "\"synchronous_steps\":true,\"owners\":[0,1],\"engine_sha256\":\"%s\",\"content_sha256\":\"%s\","
                "\"fingerprint_sha256\":\"%s\",\"probe_sha256\":\"%s\",\"package\":\"" FIRSTLIGHT_PACKAGE_NAME "\","
                "\"batch_v\":1,\"delta_v\":1,\"wait_windows\":8,\"file_watch\":%s}",
                engine, assets, fingerprint, bridge, watching ? "true" : "false");
  if (!previous.empty() && previous != data) return training_error("训练文件完整摘要发生变化");
  return data;
}

// 各接口的代号、当前拍及完整建局输入摘要均绑定到同一管理器，绝不借用上一拍。
std::string training_frame() {
  static std::unique_ptr<char[]> buffer(new char[kObservationBufferBytes]);
  const int tick = g_gs_tick(g_training_manager);
  if (!build_ordinary_frame_json(g_training_manager, g_training_generation, tick, buffer.get(),
                                 kObservationBufferBytes)) {
    LOGE("PPO 内存帧不完整 generation=%llu tick=%d", static_cast<unsigned long long>(g_training_generation), tick);
    return training_error("原生观测不完整");
  }
  std::string frame(buffer.get());
  frame.pop_back();
  frame += ",\"matchSha256\":\"" + std::string(g_training_match_hash) + "\",\"rndSeed\":" +
           std::to_string(read_field<std::int32_t>(g_training_manager, 0xa0)) + "}";
  return frame;
}

std::string configure_training_match(const std::string &fixture, bool grouped = false) {
  if (g_training_manager) return training_error("请先关闭上一局");
  if (!g_home_admitted || !g_deck_storage || !g_boot_ready || !g_offline_active || g_battle_running ||
      !inspect_content_runtime()) {
    return training_error("离线运行时尚未就绪");
  }
  std::int32_t location = 0;
  void *ctx_a = g_get_ctx_a(), *ctx_b = g_get_ctx_b();
  if (!ctx_a || !ctx_b || fixture.empty() || fixture.front() != '{' || fixture.back() != '}' ||
      !validate_empty_match_streams(fixture.c_str()) || !extract_location_id(fixture.c_str(), &location) ||
      !prewarm_location_tilemap(ctx_a, location) ||
      !sha256_bytes(fixture.data(), fixture.size(), g_training_match_hash)) {
    return training_error("对局输入或地图无效");
  }
  void *parsed = parse_json_text(fixture.c_str());
  if (!parsed) return training_error("无法解析建局输入");
  void *manager = g_new(kGameStateManagerSize);
  if (!manager) {
    release_json_object(parsed);
    return training_error("无法创建离线管理器");
  }
  g_gs_ctor(manager, 1, ctx_a, ctx_b, 0);
  g_gs_setup(manager, 1);
  g_gs_load(manager, parsed, nullptr, nullptr);
  release_json_object(parsed);
  g_training_manager = manager;
  ++g_training_generation;
  LOGI("PPO 独立建局 generation=%llu tick=%d seed=%d match=%.16s",
       static_cast<unsigned long long>(g_training_generation), g_gs_tick(manager),
       read_field<std::int32_t>(manager, 0xa0), g_training_match_hash);
  if (g_gs_tick(manager) != 0 || !process_range_is_readable(read_field<void *>(manager, 0xa8), 0x1f0)) {
    close_training_match();
    return training_error("离线管理器未从第 0 拍开始");
  }
  if (grouped) return {};
  log_initial_levels(manager);
  std::string first = training_frame();
  if (first.find("\"ok\":true") == std::string::npos) close_training_match();
  return first;
}

// 数值参数只接受一个完整的十进制字段，禁止截断、溢出及多余参数。
template <class T> bool training_number(std::string_view &args, T &value) {
  if (args.empty() || args.front() != ' ') return false;
  args.remove_prefix(1);
  const auto result = std::from_chars(args.data(), args.data() + args.size(), value);
  if (result.ec != std::errc()) return false;
  args.remove_prefix(result.ptr - args.data());
  return true;
}

#include "ppo_batch_v16.h"

std::string training_command(const std::string &line) {
  auto &group = fl16_batch::group();
  if (line == "disconnect") {
    close_training_group();
    close_training_match();
    return "{\"ok\":true}";
  }
  if (line == "ready") {
    return g_home_admitted && g_deck_storage && g_boot_ready && g_offline_active && !g_battle_running
               ? "{\"ok\":true,\"ready\":true}" : "{\"ok\":true,\"ready\":false}";
  }
  if (line == "release" && group.count) {
    group.clear(false);
    return "{\"ok\":true}";
  }
  if (line.compare(0, 6, "group ") == 0 || line.compare(0, 5, "roll ") == 0) {
    const bool opening = line[0] == 'g';
    std::string_view args(line);
    args.remove_prefix(opening ? 5 : 4);
    const char *err = opening ? group.create(args) : group.prepare(args);
    if (err) {
      if (group.count) group.failed = true;
      return training_error(err);
    }
    return group.execute();
  }
  if (group.count) return training_error("请先释放批次");
  if (line.compare(0, 10, "configure ") == 0) return configure_training_match(line.substr(10));
  if (!g_training_manager) return training_error("没有活动训练局");
  const auto sep = line.find(' ');
  if (sep == std::string::npos) return training_error("缺少对局代号");
  const auto op = line.substr(0, sep);
  std::string_view args(line.data() + sep, line.size() - sep);
  std::uint64_t generation = 0;
  if (!training_number(args, generation) || generation != g_training_generation) {
    return training_error("对局代号不匹配");
  }
  if (op == "close" && args.empty()) {
    close_training_match();
    return "{\"ok\":true,\"generation\":" + std::to_string(generation) + "}";
  }
  int observed = -1;
  void *manager = g_training_manager;
  const int tick = g_gs_tick(manager);
  if (!training_number(args, observed) || observed != tick) return training_error("对局拍号不匹配");
  if (op == "observe" && args.empty()) return training_frame();
  void *world = read_field<void *>(manager, 0xa8);
  if (!process_range_is_readable(world, 0x1f0)) return training_error("当前世界不可读");
  auto finalized = [world] { return read_field<std::uint8_t>(world, 0x1e0) != 0; };
  if (op == "status" && args.empty()) {
    char data[384]{};
    std::snprintf(data, sizeof(data),
                  "{\"ok\":true,\"generation\":%llu,\"tick\":%d,\"finalized\":%s,\"worldResultRaw\":%d,"
                  "\"matchSha256\":\"%s\"}", static_cast<unsigned long long>(generation), tick,
                  finalized() ? "true" : "false", read_field<int>(world, 0x1b8), g_training_match_hash);
    return data;
  }
  if (finalized()) return training_error("对局已终结");
  if (op == "step") {
    int steps = 0;
    if (!training_number(args, steps) || !args.empty() || steps < 1 || steps > 7200 - tick) {
      return training_error("推进拍数越界");
    }
    for (int i = 1; i <= steps; ++i) {
      g_orig_gs_step(manager);
      if (read_field<void *>(manager, 0xa8) != world || g_gs_tick(manager) != tick + i) {
        return training_error("原生世界变化或拍号不连续");
      }
      if (finalized()) {
        LOGI("PPO 原生终局 generation=%llu tick=%d result=%d", static_cast<unsigned long long>(generation),
             tick + i, read_field<int>(world, 0x1b8));
        break;
      }
    }
    return training_frame();
  }
  if (op == "action") {
    LocalCommand request;
    request.observed = observed;
    int ability = 0;
    if (!training_number(args, request.owner) || !training_number(args, request.due) ||
        !training_number(args, request.hand) || !training_number(args, request.expected_card) ||
        !training_number(args, request.x) || !training_number(args, request.y) ||
        !training_number(args, ability) || !training_number(args, request.object_index) ||
        !training_number(args, request.secondary_index) || !args.empty() ||
        request.owner < 0 || request.owner >= kPlayerCount || request.due <= tick || request.due > tick + 40 ||
        (ability != 0 && ability != 1) || request.x < 0 || request.x >= 18000 || request.y < 0 || request.y >= 32000) {
      return training_error("出牌请求字段无效");
    }
    request.ability = ability == 1;
    auto receipt = submit_local_command(manager, tick, request, true);
    receipt.pop_back();
    receipt += ",\"generation\":" + std::to_string(generation) + ",\"owner\":" + std::to_string(request.owner) + "}";
    return receipt;
  }
  return training_error("未知训练请求");
}

// 单个连接独占一份邮箱。一条请求最多执行一次，断连后须由游戏线程完成清理才能再次建局。
struct TrainingCall {
  std::string command;
  std::string result;
  bool done = false;
};
std::mutex g_training_mutex;
std::condition_variable g_training_cv;
std::shared_ptr<TrainingCall> g_training_call;

void process_training_requests() {
  std::unique_lock<std::mutex> lock(g_training_mutex);
  // 一局内的等待用条件变量让出 CPU。定期把控制权交还主循环，处理窗口和生命周期事件。
  // 连续批量推进时减少切回主循环的次数。空闲、退到后台或请求重启时及时让出。
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + milliseconds(fl16_batch::group().count ? 480 : 120);
  while (g_training_call) {
    auto call = std::move(g_training_call);
    lock.unlock();
    auto response = training_command(call->command);
    lock.lock();
    call->result = std::move(response);
    call->done = true;
    g_training_cv.notify_one();
    if ((!g_training_manager && !fl16_batch::group().count) || g_restart_requested.load() || std::chrono::steady_clock::now() >= deadline) return;
    if (!g_foreground.load()) return;
    const auto idle = std::min(deadline, steady_clock::now() + milliseconds(25));
    g_training_cv.wait_until(lock, idle, [] { return g_training_call != nullptr; });
  }
}

bool training_dispatch(const std::string &line, std::string &response) {
  auto call = std::make_shared<TrainingCall>();
  call->command = line;
  std::unique_lock<std::mutex> lock(g_training_mutex);
  if (g_training_call) return false;
  g_training_call = call;
  g_training_cv.notify_one();
  if (!g_training_cv.wait_for(lock, std::chrono::seconds(30), [&] { return call->done; })) {
    if (g_training_call == call && line != "disconnect") g_training_call.reset();
    LOGE("PPO 游戏线程未响应");
    return false;
  }
  response = std::move(call->result);
  return true;
}

bool training_send(int fd, const std::string &data) {
  std::size_t offset = 0;
  while (offset < data.size()) {
    const ssize_t n = send(fd, data.data() + offset, data.size() - offset, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    offset += static_cast<std::size_t>(n);
  }
  return true;
}

void training_session(int fd) {
  timeval timeout{1200, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  std::string input, response;
  TrainingFiles files;
  std::string identity;
  bool described = false;
  while (true) {
    char buffer[4096];
    const ssize_t n = recv(fd, buffer, sizeof(buffer), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return;
    input.append(buffer, static_cast<std::size_t>(n));
    if (input.size() > kTrainingLineLimit || input.find('\0') != std::string::npos) return;
    const auto end = input.find('\n');
    if (end == std::string::npos) continue;
    if (end != input.size() - 1) return;
    input.pop_back();
    if (input == "describe" || input == "confirm") {
      response = training_identity(files, identity, input == "confirm");
      described = response.find("\"ok\":true") != std::string::npos;
      if (!described) {
        training_send(fd, response + "\n");
        return;
      }
      if (response.find("\"file_watch\":true") != std::string::npos) identity = response;
    } else if (input == "ready" || (described && input != "disconnect")) {
      if (!training_dispatch(input, response)) return;
    } else {
      response = training_error("请先核实训练引擎身份");
    }
    // 批量回复的首行含精确字节数，后面的二进制帧不再追加换行。
    if (response.find('\n') == std::string::npos) response.push_back('\n');
    if (!training_send(fd, response)) return;
    input.clear();
  }
}

void *training_control_thread(void *) {
  const int server = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path + 1, kTrainingSocket, sizeof(kTrainingSocket) - 1);
  const socklen_t bytes = offsetof(sockaddr_un, sun_path) + sizeof(kTrainingSocket);
  if (server < 0 || bind(server, reinterpret_cast<sockaddr *>(&addr), bytes) != 0 || listen(server, 1) != 0) {
    LOGE("PPO 本地套接字启动失败，错误号=%d", errno);
    if (server >= 0) close(server);
    return nullptr;
  }
  LOGI("PPO 本地控制已就绪 localabstract:%s", kTrainingSocket);
  while (true) {
    const int fd = accept4(server, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR) continue;
      LOGE("PPO 接收本地连接失败，错误号=%d", errno);
      break;
    }
    ucred peer{};
    socklen_t size = sizeof(peer);
    // 仅接受设备本地 adbd 的 shell 或系统身份，禁止其他应用接入。
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) == 0 && (peer.uid == 2000 || peer.uid == 0)) {
      training_session(fd);
      std::string ignored;
      training_dispatch("disconnect", ignored);
    } else {
      LOGE("拒绝非 ADB 训练连接 uid=%d", peer.uid);
    }
    close(fd);
  }
  close(server);
  return nullptr;
}

void start_training_control_server(const std::string &engine_path) {
  g_training_lib_path = engine_path;
  pthread_t thread;
  if (pthread_create(&thread, nullptr, training_control_thread, nullptr) == 0) pthread_detach(thread);
  else LOGE("无法创建 PPO 控制线程");
}
