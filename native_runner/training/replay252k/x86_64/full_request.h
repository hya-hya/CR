#pragma once

// 复用单局的动作、时序和终局复核协议。空槽由调度器跳过，不推进也不发回旧帧。
static const char *full_request(std::string_view command, std::uint64_t generation,
                                int seed, const char *sha, std::string &out, int &entity_count) {
  auto *manager = g_training_manager;
  if (!manager || read_field<int>(manager, 0xa0) != seed) return "世界种子不符";
  char hash[65]{};
  std::memcpy(hash, sha, 64);
  auto capture = [&]() -> std::string {
    constexpr size_t size = 512 * 1024;
    static thread_local std::unique_ptr<char[]> buffer(new char[size]);
    size_t length = 0;
    if (read_field<int>(manager, 0xa0) != seed ||
        !build_ordinary_frame_json(manager, generation, g_gs_tick(manager), buffer.get(), size, &length, &entity_count))
      return training_error("完整内存观测不可读");
    // 复用本槽上次的容量，一次写入原帧、对局摘要、种子和预留的行尾。
    std::string frame;
    frame.swap(out);
    frame.clear();
    frame.reserve(length + 112);
    frame.append(buffer.get(), length - 1);
    frame.append(",\"matchSha256\":\"").append(hash, 64).append("\",\"rndSeed\":");
    frame.append(std::to_string(seed)).push_back('}');
    return frame;
  };
  if (command == "initial" && !g_gs_tick(manager)) {
    out = capture();
  } else {
    auto sep = command.find(' ');
    if (sep == command.npos) return "缺少世界代号";
    auto args = command.substr(sep);
    std::uint64_t id;
    if (!training_number(args, id) || id != generation) return "世界代号不符";
    out = training_world_request(command.substr(0, sep), args, id, hash, capture);
  }
  out += '\n';
  return nullptr;
}
