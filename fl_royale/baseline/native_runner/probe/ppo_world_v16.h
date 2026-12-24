#pragma once

// 调用者先验证世界代号，帧、回执和终局复读始终取自当前线程绑定的管理器。
template<class Capture>
std::string training_world_request(std::string_view op, std::string_view args, std::uint64_t generation,
                                   const char *match_hash, Capture frame) {
  int observed = -1;
  void *manager = g_training_manager;
  const int tick = g_gs_tick(manager);
  if (!training_number(args, observed) || observed != tick) return training_error("对局拍号不匹配");
  if (op == "observe" && args.empty()) return frame();
  void *world = read_field<void *>(manager, 0xa8);
  if (!process_range_is_readable(world, 0x1f0)) return training_error("当前世界不可读");
  auto finalized = [world] { return read_field<std::uint8_t>(world, 0x1e0) != 0; };
  if (op == "status" && args.empty()) {
    char data[384]{};
    std::snprintf(data, sizeof(data),
                  "{\"ok\":true,\"generation\":%llu,\"tick\":%d,\"finalized\":%s,\"worldResultRaw\":%d,"
                  "\"matchSha256\":\"%s\"}", static_cast<unsigned long long>(generation), tick,
                  finalized() ? "true" : "false", read_field<int>(world, 0x1b8), match_hash);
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
    return frame();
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
