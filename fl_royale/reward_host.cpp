// 师生观测打包与单局策略梯度。每个采集协程独占一条决策轨迹。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace py = pybind11;
using Size = py::ssize_t;
constexpr std::array<int, 7> kFields = {82, 112, 1, 16, 124, 4, 18};
constexpr int kEventCapacity = 9, kTokenFields = 6;
constexpr int kHeader = 3 + kEventCapacity * kTokenFields;
constexpr int kRowSize = [] {
  int sum = 0;
  for (const int width : kFields) sum += width;
  return sum;
}();

template<class T> using Array = py::array_t<T, py::array::c_style>;

void require(bool valid, const char *message) {
  if (!valid) throw std::invalid_argument(message);
}

template<class T>
void copy_field(float *&dest, py::handle value, int width) {
  auto source = py::cast<Array<T>>(value);
  require(source.ndim() == 1 && source.size() == width, "学生特征维度不符");
  std::copy_n(source.data(), width, dest);
  dest += width;
}

Array<float> student_packet(int tick, const py::list &events, const py::tuple &features) {
  const Size added = py::len(events);
  require(added <= kEventCapacity && (features.empty() || features.size() == kFields.size()),
          "学生输入或事件数量不符");
  Array<float> packet(kHeader + kRowSize);
  auto *data = packet.mutable_data();
  data[0] = tick;
  data[1] = added;
  data[2] = !features.empty();
  auto *token = data + 3;
  for (auto item : events) {
    auto fields = py::cast<py::tuple>(item);
    require(fields.size() == kTokenFields, "学生增量事件形状不符");
    for (auto field : fields) *token++ = py::cast<int>(field);
  }
  std::fill(token, data + kHeader, 0.0f);
  auto *dest = data + kHeader;
  if (features.empty()) {
    std::fill_n(dest, kRowSize, 0.0f);
    return packet;
  }
  copy_field<std::int32_t>(dest, features[0], kFields[0]);
  copy_field<std::int32_t>(dest, features[1], kFields[1]);
  *dest++ = py::cast<float>(features[2]);
  int index = 0;
  for (auto event : py::reinterpret_borrow<py::iterable>(features[3])) {
    const auto pair = py::cast<py::tuple>(event);
    require(index < kFields[3] / 2 && pair.size() == 2, "学生公开事件形状不符");
    dest[index] = py::cast<int>(pair[0]);
    dest[index + kFields[3] / 2] = py::cast<int>(pair[1]);
    ++index;
  }
  require(index == kFields[3] / 2, "学生公开事件形状不符");
  dest += kFields[3];
  copy_field<std::int32_t>(dest, features[4], kFields[4]);
  // 落点记忆由本局在选牌后使用，批量选牌只需要至多四个合法牌号。
  std::fill_n(dest, kFields[5], 0.0f);
  int slot = 0;
  for (auto item : py::reinterpret_borrow<py::iterable>(features[5])) {
    const auto card = py::cast<int>(item);
    require(card >= 2 && card < 124 && slot < kFields[5] &&
                std::find(dest, dest + slot, card) == dest + slot, "学生合法牌重复或越界");
    dest[slot++] = card;
  }
  dest += kFields[5];
  copy_field<std::int32_t>(dest, features[6], kFields[6]);
  return packet;
}

// 每个决策只保留两个门、至多四张合法普通牌和本拍的局面向量。
// 先按普通牌内部的最大值归一化，极低出牌概率下也能得到正确的条件分布。
class DecisionTrace {
  static constexpr int kContext = 64, kActions = 124, kRows = 127;
  struct Sample {
    int tick, chosen;
    std::array<int, 4> cards{};
    std::array<double, 4> normal{};
    double play, cast;
    std::array<float, kContext> scene;
  };
  std::vector<Sample> samples;

public:
  explicit DecisionTrace(Size capacity) {
    require(capacity > 0, "决策容量必须为正");
    samples.reserve(capacity);
  }

  void append(int tick, Array<float> scores, int chosen, Array<float> scene) {
    require(samples.empty() || tick > samples.back().tick, "学生决策拍号不连续或重复");
    require(scores.ndim() == 1 && scores.size() == kActions && scene.ndim() == 1 && scene.size() == kContext,
            "学生决策分数或局面形状不符");
    const auto *s = scores.data();
    require(chosen >= 0 && chosen < kActions && std::isfinite(s[chosen]) && std::isfinite(s[0]),
            "非法动作不可生成训练梯度");
    Sample sample{};
    sample.tick = tick;
    sample.chosen = chosen;
    require(std::all_of(scene.data(), scene.data() + kContext, [](float x) { return std::isfinite(x); }),
            "学生局面向量无效");
    std::copy_n(scene.data(), kContext, sample.scene.data());
    int n = 0;
    double high = -INFINITY;
    for (int i = 1; i < kActions; ++i) {
      if (s[i] == -INFINITY) continue;
      require(std::isfinite(s[i]), "学生决策分数无效");
      if (i == 1) continue;
      require(n < 4, "合法牌数量超过四槽手牌");
      sample.cards[n++] = i;
      high = std::max(high, static_cast<double>(s[i]));
    }
    double sum = 0.;
    for (int i = 0; i < n; ++i) {
      sample.normal[i] = std::exp(s[sample.cards[i]] - high);
      sum += sample.normal[i];
    }
    const double peak = std::max(high, static_cast<double>(std::max(s[0], s[1])));
    const double play = sum * std::exp(high - peak), cast = std::exp(s[1] - peak);
    const double total = play + cast + std::exp(s[0] - peak);
    sample.play = (chosen >= 2) - play / total;
    sample.cast = (chosen == 1) - cast / total;
    if (chosen >= 2) {
      for (int i = 0; i < n; ++i)
        sample.normal[i] = (chosen == sample.cards[i]) - sample.normal[i] / sum;
    }
    samples.push_back(sample);
  }

  Size size() const { return samples.size(); }

  Array<int> actions() const {
    Array<int> result({size(), Size(2)});
    auto *out = result.mutable_data();
    for (const auto &s : samples) {
      *out++ = s.tick;
      *out++ = s.chosen;
    }
    return result;
  }

  // 输出对基础层和残差层共用分数的导数。此处不再采样或重新解码。
  py::tuple derivatives() const {
    Array<float> scenes({size(), Size(kContext)});
    Array<double> scores({size(), Size(kRows)});
    std::fill_n(scores.mutable_data(), scores.size(), 0.);
    for (Size i = 0; i < size(); ++i) {
      const auto &s = samples[i];
      std::copy_n(s.scene.data(), kContext, scenes.mutable_data() + i * kContext);
      auto *out = scores.mutable_data() + i * kRows;
      out[0] = s.play;
      out[1] = s.cast;
      if (s.chosen >= 2)
        for (int j = 0; j < 4 && s.cards[j]; ++j) out[3 + s.cards[j]] = s.normal[j];
    }
    return py::make_tuple(scenes, scores);
  }

  Array<double> reduce(Array<double> weights) const {
    require(weights.ndim() == 2 && weights.shape(0) == size() && weights.shape(1) >= 2 && weights.shape(1) <= 11,
            "决策拍与回报权重不符");
    const Size count = weights.shape(1);
    constexpr int stride = kContext + 1, plane = kRows * stride;
    Array<double> result({count, Size(kRows), Size(stride)});
    auto *out = result.mutable_data();
    std::fill_n(out, result.size(), 0.);
    for (Size i = 0; i < size(); ++i) {
      const auto &s = samples[i];
      const auto *row = weights.data() + count * i;
      // 每拍至多四个插值系数和一项塔血回报。未核验动作的整行权重均为零。
      for (Size k = 0; k < count; ++k) {
        const double w = row[k];
        if (!w) continue;
        require(std::isfinite(w), "回报或基线系数无效");
        auto add = [&](int action, double score) {
          if (!score) return;
          auto *dest = out + k * plane + action * stride;
          const double scaled = w * score;
          for (int j = 0; j < kContext; ++j) dest[j] += scaled * s.scene[j];
          dest[kContext] += scaled;
        };
        add(0, s.play);
        add(1, s.cast);
        if (s.chosen >= 2)
          for (int j = 0; j < 4 && s.cards[j]; ++j) add(3 + s.cards[j], s.normal[j]);
      }
    }
    return result;
  }
};

struct Copy {
  const char *data;
  std::array<Size, 6> shape;
  Size bytes;
};

struct Field {
  Size offset, bytes;
  py::dtype dtype;
  std::vector<Size> shape;
  std::vector<Size> stride;
  std::vector<Copy> parts;
  std::array<char, 8> fill{};
  bool can_pad;
};

Size byte_strides(const std::vector<Size> &shape, Size width, std::vector<Size> &stride) {
  stride.resize(shape.size());
  for (Size dim = static_cast<Size>(shape.size()) - 1; dim >= 0; --dim) {
    stride[dim] = width;
    require(!width || shape[dim] <= std::numeric_limits<Size>::max() / width, "教师观测字段超长");
    width *= shape[dim];
  }
  return width;
}

void copy_padded(char *dest, const char *source, const Field &field, const Size *shape, Size dim, Size bytes) {
  const Size width = bytes / shape[dim];
  if (width == field.stride[dim]) {
    std::memcpy(dest, source, bytes);
    return;
  }
  for (Size row = 0; row < shape[dim]; ++row)
    copy_padded(dest + row * field.stride[dim], source + row * width, field, shape, dim + 1, width);
}

// 共享区和当前进程的扩展使用同一 ABI。每列一行定长头，紧随其后为连续数据。
// 管道只发送有效字节数，主进程不为每个分片重建 Python 张量或观测对象。
struct Header {
  Size type, rank;
  std::array<Size, 6> shape;
};

static_assert(sizeof(Header) == 64);
constexpr Size kMaxViews = 2 * 1024;
constexpr Size kMaxAxis = 65536;
// 单分片的零长轴不会占空间。跨分片补齐后也要限制总容量，避免异常形状导致巨量分配。
constexpr Size kMaxBatchBytes = Size(1) << 30;
constexpr Size aligned(Size n) { return (n + 63) & ~Size{63}; }

Size write_teacher(Array<std::uint8_t> memory, const py::list &arrays) {
  require(memory.ndim() == 1 && !arrays.empty(), "教师观测共享区或字段无效");
  auto *dest = memory.mutable_data();
  Size pos = 0;
  for (auto item : arrays) {
    auto data = py::cast<py::array>(item);
    Header header{};
    if (data.dtype().is(py::dtype::of<float>())) header.type = 0;
    else if (data.dtype().is(py::dtype::of<std::int64_t>())) header.type = 1;
    else if (data.dtype().is(py::dtype::of<bool>())) header.type = 2;
    else throw std::invalid_argument("教师观测数据类型无效");
    header.rank = data.ndim();
    require(header.rank > 0 && header.rank <= Size(header.shape.size()) && (data.flags() & py::array::c_style),
            "教师观测维度或连续性异常");
    std::copy_n(data.shape(), header.rank, header.shape.begin());
    require(memory.size() - pos >= Size(sizeof(header)) && data.nbytes() <= memory.size() - pos - Size(sizeof(header)),
            "观测张量超过共享区容量");
    std::memcpy(dest + pos, &header, sizeof(header));
    pos += sizeof(header);
    if (data.nbytes()) std::memcpy(dest + pos, data.data(), data.nbytes());
    pos = aligned(pos + data.nbytes());
    require(pos <= memory.size(), "观测张量超过共享区容量");
  }
  return pos;
}

py::tuple pack_teacher(const std::vector<Array<std::uint8_t>> &blocks, const std::vector<Size> &counts,
                       const py::tuple &padding, const py::function &reserve) {
  require(!blocks.empty() && blocks.size() == counts.size() && !padding.empty(), "教师观测批次缺行");
  const std::array<py::dtype, 3> types = {
      py::dtype::of<float>(), py::dtype::of<std::int64_t>(), py::dtype::of<bool>()};
  std::vector<Field> fields;
  fields.reserve(padding.size());
  std::vector<Size> pos(blocks.size());
  auto layout = py::list();
  Size used = 0;
  for (auto pad : padding) {
    Field field{0, 0, types[0], {}, {}, {}, {}, !pad.is_none()};
    field.parts.reserve(blocks.size());
    Size total = 0;
    for (size_t j = 0; j < blocks.size(); ++j) {
      auto &offset = pos[j];
      const auto &block = blocks[j];
      Header header;
      require(block.ndim() == 1 && block.size() - offset >= Size(sizeof(header)), "教师观测字段头不完整");
      std::memcpy(&header, block.data() + offset, sizeof(header));
      offset += sizeof(header);
      const Size rank = header.rank;
      const auto &shape = header.shape;
      require(header.type >= 0 && header.type < Size(types.size()) && rank > 0 && rank <= Size(shape.size()) &&
                  counts[j] > 0 && shape[0] == counts[j] && counts[j] <= kMaxViews - total,
              "教师观测字段类型、维度或分片行数异常");
      total += counts[j];
      const auto &dtype = types[header.type];
      if (j == 0) {
        field.dtype = dtype;
        field.shape.assign(shape.begin(), shape.begin() + rank);
      }
      require(rank == Size(field.shape.size()) && field.dtype.is(dtype), "教师观测分片类型或维度不一致");
      Size bytes = dtype.itemsize();
      for (Size dim = 0; dim < rank; ++dim) {
        // 空轴可能在首维之后。先防乘积溢出，所有维度读完后才检查实际字节数。
        require(shape[dim] >= 0 && shape[dim] <= kMaxAxis &&
                    (!bytes || shape[dim] <= std::numeric_limits<Size>::max() / bytes), "教师观测字段长度无效");
        bytes *= shape[dim];
        if (!dim) continue;
        if (field.can_pad) field.shape[dim] = std::max(field.shape[dim], shape[dim]);
        else require(field.shape[dim] == shape[dim], "教师固定观测字段形状不符");
      }
      require(bytes <= block.size() - offset, "教师观测数据不完整");
      field.parts.push_back({reinterpret_cast<const char *>(block.data() + offset), shape, bytes});
      offset = aligned(offset + bytes);
    }
    if (field.can_pad && py::cast<int>(pad)) {
      require(field.dtype.is(types[1]), "非整数观测不支持非零填充");
      const auto value = py::cast<std::int64_t>(pad);
      std::memcpy(field.fill.data(), &value, sizeof(value));
    }
    field.shape[0] = total;
    field.bytes = byte_strides(field.shape, field.dtype.itemsize(), field.stride);
    field.offset = aligned(used);
    require(field.bytes <= kMaxBatchBytes - field.offset, "教师观测缓冲超限");
    used = field.offset + field.bytes;
    layout.append(py::make_tuple(field.offset, field.bytes, py::tuple(py::cast(field.shape)), field.dtype));
    fields.push_back(std::move(field));
  }
  for (size_t i = 0; i < pos.size(); ++i)
    require(pos[i] == blocks[i].size(), "教师观测分片多余或缺少字节");
  auto storage = py::cast<Array<std::uint8_t>>(reserve(used));
  require(storage.ndim() == 1 && storage.size() >= used, "教师锁页缓冲区不足");
  auto *buffer = reinterpret_cast<char *>(storage.mutable_data());
  {
    py::gil_scoped_release release;
    for (const auto &field : fields) {
      if (!field.bytes) continue;
      auto *dest = buffer + field.offset;
      for (const auto &part : field.parts) {
        const Size extent = part.shape[0] * field.stride[0];
        if (!extent) continue;
        if (part.bytes != extent) {
          const auto width = field.stride.back();
          const bool zero = std::all_of(field.fill.begin(), field.fill.end(), [](char value) { return !value; });
          if (zero) std::memset(dest, 0, extent);
          else for (Size i = 0; i < extent; i += width) std::memcpy(dest + i, field.fill.data(), width);
        }
        if (part.bytes) copy_padded(dest, part.data, field, part.shape.data(), 0, part.bytes);
        dest += extent;
      }
    }
  }
  return py::make_tuple(used, layout);
}
}  // namespace

PYBIND11_MODULE(cr_fl_reward_host, module) {
  py::class_<DecisionTrace>(module, "DecisionTrace")
      .def(py::init<Size>())
      .def("__len__", &DecisionTrace::size)
      .def("append", &DecisionTrace::append)
      .def("actions", &DecisionTrace::actions)
      .def("derivatives", &DecisionTrace::derivatives)
      .def("reduce", &DecisionTrace::reduce);
  module.attr("student_fields") = py::cast(kFields);
  module.attr("event_capacity") = kEventCapacity;
  module.def("student_packet", &student_packet, py::arg("tick"), py::arg("events"), py::arg("features") = py::tuple());
  module.def("write_teacher", &write_teacher);
  module.def("pack_teacher", &pack_teacher);
}
