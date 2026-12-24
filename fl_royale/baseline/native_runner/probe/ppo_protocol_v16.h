#pragma once

std::string training_error(const char *reason) {
  return std::string("{\"ok\":false,\"error\":\"") + reason + "\"}";
}

template <class T> bool training_number(std::string_view &args, T &value) {
  if (args.empty() || args.front() != ' ') return false;
  args.remove_prefix(1);
  const auto result = std::from_chars(args.data(), args.data() + args.size(), value);
  if (result.ec != std::errc()) return false;
  args.remove_prefix(result.ptr - args.data());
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
