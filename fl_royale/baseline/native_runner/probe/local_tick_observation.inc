// 打包 JNI 对战循环在同一原生拍读取的普通观测和事件。
bool build_normal_tick_atomic_json_locked(void *manager, std::uint64_t generation,
                                          std::int32_t expected_tick,
                                          char *response, std::size_t response_size) {
  constexpr const char *kSchema = "native-normal-tick-capture.v1";
  if (manager == nullptr || response == nullptr ||
      response_size < kFullObservationResponseBytes || g_game_state_tick == nullptr ||
      g_game_state_tick(manager) != expected_tick) {
    return false;
  }
  response[0] = '\0';
  std::size_t used = 0;
  JsonWriter json(response, response_size, used);
  if (!json.append("{\"ok\":true,\"schema\":\"%s\",\"atomic\":true,"
                   "\"source\":\"normal-player\",\"maxObjects\":%d,"
                   "\"generation\":%llu,\"tick\":%d,\"ordinary\":",
                   kSchema, kMaxObservedObjects,
                   static_cast<unsigned long long>(generation), expected_tick)) {
    return false;
  }
  bool ordinary_complete = false;
  if (!build_observation_json(manager, generation, response + used,
                              response_size - used, &ordinary_complete) ||
      !ordinary_complete) {
    return false;
  }
  used += std::strlen(response + used);
  if (g_game_state_tick(manager) != expected_tick ||
      !json.append(",\"rich\":")) {
    return false;
  }
  bool rich_complete = false;
  if (!build_rich_observation_json(manager, generation, response + used,
                                   response_size - used, &rich_complete) ||
      !rich_complete) {
    return false;
  }
  used += std::strlen(response + used);
  return g_game_state_tick(manager) == expected_tick && json.append("}");
}
