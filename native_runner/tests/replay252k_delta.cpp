// 独立检查差分编码的尾部清理、槽位隔离、长度与校验值。这里只生成整数缓冲区。
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <stdexcept>
#include "../../fl_royale/baseline/native_runner/probe/ppo_packets_v16.h"

using namespace fl16_batch;

struct Source {
  std::string_view bytes;
  template<class T> T get() {
    if (bytes.size() < sizeof(T)) throw std::out_of_range("缺少原始字");
    T value;
    std::memcpy(&value, bytes.data(), sizeof(value));
    bytes.remove_prefix(sizeof(value));
    return value;
  }
};

int main() {
  DeltaFrame writer, reader;
  for (int count : {256, 256, 1, 2, 32, 256}) {
    std::string raw(sizeof(Frame) + count * sizeof(Object), char(0xff));
    std::memcpy(raw.data() + offsetof(Frame, count), &count, sizeof(count));
    std::string packet = "abc" + raw;
    writer.encode(packet, 3);
    Source src{std::string_view(packet).substr(3)};
    std::string out;
    auto before = reader;
    assert(reader.decode(src, out) && src.bytes.empty() && out == raw);
    packet.back() ^= 1;
    Source damaged{std::string_view(packet).substr(3)};
    assert(!before.decode(damaged, out));
    assert(out == raw);
  }
  writer.finish(0);
  assert(std::all_of(writer.words, writer.words + writer.limit, [](auto word) { return !word; }));
  std::string invalid(4, char(0xff)), out;
  Source src{invalid};
  assert(!reader.decode(src, out));
  Source truncated{""};
  try {
    reader.decode(truncated, out);
    assert(false);
  } catch (const std::out_of_range &) {}
}
