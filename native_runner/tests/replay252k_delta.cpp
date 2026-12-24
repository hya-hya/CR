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
#include "../../fl_royale/baseline/native_runner/probe/probe_json.h"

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

void check_skill_delta() {
  SkillDelta encoder{}, decoder{};
  Packet header{};
  Controllers control{};
  // 先覆盖全部字，再核对未变字段、清零、跨槽误用和终局复读。
  std::memset(&header, 1, sizeof(header));
  std::memset(&control, 2, sizeof(control));
  for (int i = 0; i < 4; ++i) {
    if (i == 2) {
      header.observed = 125;
      control.side[0] = {};
      control.side[1].slot = -1;
    }
    std::string wire(sizeof(Packet), '\0');
    wire += "receipt";
    encoder.controllers.encode(control, wire, wire.size(), 0);
    encoder.header.encode(header, wire, 0, sizeof(Packet));
    Source src{wire};
    Packet decoded{};
    Controllers result{};
    if (i == 1 || i == 3) {
      assert(wire.size() == 12 + 7 + 12);
      SkillDelta other{};
      Source wrong{wire};
      assert(!other.header.decode(wrong, decoded));
    }
    assert(decoder.header.decode(src, decoded));
    assert(std::memcmp(&decoded, &header, sizeof(header)) == 0);
    assert(src.bytes.substr(0, 7) == "receipt");
    src.bytes.remove_prefix(7);
    auto before = decoder.controllers;
    Source damaged = src;
    assert(decoder.controllers.decode(src, result) && src.bytes.empty());
    assert(std::memcmp(&control, &result, sizeof(control)) == 0);
    wire.back() ^= 1;
    assert(!before.decode(damaged, result));
  }
  std::string invalid(4, char(0xff));
  Source mask{invalid};
  assert(!decoder.header.decode(mask, header));
  Source truncated{""};
  try {
    decoder.controllers.decode(truncated, control);
    assert(false);
  } catch (const std::out_of_range &) {}
}

void check_frame_numbers() {
  // 字段顺序、空槽、无符号原生编号和负坐标须与原格式逐字节相同。
  char expected[128]{};
  const auto length = std::snprintf(expected, sizeof(expected),
      "[{\"slot\":0,\"null\":true},{\"slot\":1,\"nativeObjectId\":%u,\"x\":%d,\"hp\":null}]",
      UINT32_MAX, INT32_MIN);
  assert(length > 0 && static_cast<std::size_t>(length) < sizeof(expected));
  for (std::size_t cap = 1; cap <= static_cast<std::size_t>(length) + 1; ++cap) {
    char data[129]{};
    data[cap] = '#';
    std::size_t used = 0;
    JsonWriter writer(data, cap, used);
    const bool ok = writer.append_parts("[") && writer.object_element() &&
                    writer.append_parts("\"slot\":", 0, ",\"null\":true}") && writer.object_element() &&
                    writer.append_parts("\"slot\":", 1, ",\"nativeObjectId\":", UINT32_MAX,
                                        ",\"x\":", INT32_MIN, ",\"hp\":null}]");
    assert(ok == (cap > static_cast<std::size_t>(length)));
    assert(used < cap && data[used] == '\0' && data[cap] == '#');
    if (ok) assert(std::strcmp(data, expected) == 0);
    else assert(!writer.good() && !writer.append_parts(0));
  }
}

int main() {
  check_frame_numbers();
  check_skill_delta();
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
