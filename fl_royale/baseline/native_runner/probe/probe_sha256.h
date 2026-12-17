#pragma once

// 由两版离线桥共享，在各自的匿名命名空间中引入。
struct Sha256Context {
  std::uint8_t block[64] = {};
  std::uint32_t state[8] = {};
  std::uint64_t bit_count = 0;
  std::size_t block_size = 0;
};

constexpr std::uint32_t kSha256Constants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

std::uint32_t rotate_right(std::uint32_t value, std::uint32_t count) {
  return (value >> count) | (value << (32u - count));
}

void sha256_transform(Sha256Context *context, const std::uint8_t *block) {
  std::uint32_t words[64] = {};
  for (std::size_t index = 0; index < 16; ++index) {
    words[index] = (static_cast<std::uint32_t>(block[index * 4]) << 24u) |
                   (static_cast<std::uint32_t>(block[index * 4 + 1]) << 16u) |
                   (static_cast<std::uint32_t>(block[index * 4 + 2]) << 8u) |
                   static_cast<std::uint32_t>(block[index * 4 + 3]);
  }
  for (std::size_t index = 16; index < 64; ++index) {
    const std::uint32_t s0 =
        rotate_right(words[index - 15], 7) ^ rotate_right(words[index - 15], 18) ^ (words[index - 15] >> 3u);
    const std::uint32_t s1 =
        rotate_right(words[index - 2], 17) ^ rotate_right(words[index - 2], 19) ^ (words[index - 2] >> 10u);
    words[index] = words[index - 16] + s0 + words[index - 7] + s1;
  }

  std::uint32_t a = context->state[0];
  std::uint32_t b = context->state[1];
  std::uint32_t c = context->state[2];
  std::uint32_t d = context->state[3];
  std::uint32_t e = context->state[4];
  std::uint32_t f = context->state[5];
  std::uint32_t g = context->state[6];
  std::uint32_t h = context->state[7];
  for (std::size_t index = 0; index < 64; ++index) {
    const std::uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
    const std::uint32_t choice = (e & f) ^ ((~e) & g);
    const std::uint32_t temporary1 = h + sum1 + choice + kSha256Constants[index] + words[index];
    const std::uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
    const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temporary2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }
  context->state[0] += a;
  context->state[1] += b;
  context->state[2] += c;
  context->state[3] += d;
  context->state[4] += e;
  context->state[5] += f;
  context->state[6] += g;
  context->state[7] += h;
}

void sha256_init(Sha256Context *context) {
  context->state[0] = 0x6a09e667u;
  context->state[1] = 0xbb67ae85u;
  context->state[2] = 0x3c6ef372u;
  context->state[3] = 0xa54ff53au;
  context->state[4] = 0x510e527fu;
  context->state[5] = 0x9b05688cu;
  context->state[6] = 0x1f83d9abu;
  context->state[7] = 0x5be0cd19u;
  context->bit_count = 0;
  context->block_size = 0;
}

void sha256_update(Sha256Context *context, const std::uint8_t *data, std::size_t size) {
  for (std::size_t index = 0; index < size; ++index) {
    context->block[context->block_size++] = data[index];
    if (context->block_size == sizeof(context->block)) {
      sha256_transform(context, context->block);
      context->bit_count += 512;
      context->block_size = 0;
    }
  }
}

void sha256_finish(Sha256Context *context, std::uint8_t digest[32]) {
  std::size_t index = context->block_size;
  context->block[index++] = 0x80u;
  if (index > 56) {
    while (index < 64) {
      context->block[index++] = 0;
    }
    sha256_transform(context, context->block);
    index = 0;
  }
  while (index < 56) {
    context->block[index++] = 0;
  }
  context->bit_count += context->block_size * 8u;
  for (std::size_t byte = 0; byte < 8; ++byte) {
    context->block[63 - byte] = static_cast<std::uint8_t>(context->bit_count >> (byte * 8u));
  }
  sha256_transform(context, context->block);
  for (std::size_t word = 0; word < 8; ++word) {
    digest[word * 4] = static_cast<std::uint8_t>(context->state[word] >> 24u);
    digest[word * 4 + 1] = static_cast<std::uint8_t>(context->state[word] >> 16u);
    digest[word * 4 + 2] = static_cast<std::uint8_t>(context->state[word] >> 8u);
    digest[word * 4 + 3] = static_cast<std::uint8_t>(context->state[word]);
  }
}

void bytes_to_hex(const std::uint8_t *bytes, std::size_t size, char *output, std::size_t output_size) {
  constexpr char kHex[] = "0123456789abcdef";
  if (output == nullptr || output_size < size * 2 + 1) {
    return;
  }
  for (std::size_t index = 0; index < size; ++index) {
    output[index * 2] = kHex[bytes[index] >> 4u];
    output[index * 2 + 1] = kHex[bytes[index] & 0x0fu];
  }
  output[size * 2] = '\0';
}

bool sha256_bytes(const void *data, std::size_t size, char output[65]) {
  if ((data == nullptr && size != 0) || output == nullptr) {
    return false;
  }
  Sha256Context context;
  sha256_init(&context);
  sha256_update(&context, static_cast<const std::uint8_t *>(data), size);
  std::uint8_t digest[32] = {};
  sha256_finish(&context, digest);
  bytes_to_hex(digest, sizeof(digest), output, 65);
  return output[0] != '\0';
}

bool sha256_file(const char *path, char output[65]) {
  if (path == nullptr || path[0] == '\0' || output == nullptr) {
    return false;
  }
  output[0] = '\0';
  const int descriptor = open(path, O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) {
    return false;
  }
  Sha256Context context;
  sha256_init(&context);
  std::uint8_t buffer[64 * 1024] = {};
  bool succeeded = true;
  while (true) {
    const ssize_t count = read(descriptor, buffer, sizeof(buffer));
    if (count > 0) {
      sha256_update(&context, buffer, static_cast<std::size_t>(count));
      continue;
    }
    if (count == 0) {
      break;
    }
    if (errno == EINTR) {
      continue;
    }
    succeeded = false;
    break;
  }
  close(descriptor);
  if (!succeeded) {
    return false;
  }
  std::uint8_t digest[32] = {};
  sha256_finish(&context, digest);
  bytes_to_hex(digest, sizeof(digest), output, 65);
  return true;
}
