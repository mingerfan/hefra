#pragma once

#include "llvm/ADT/ArrayRef.h"
#include <array>
#include <cstdint>

namespace hefra::compiler {
// Internal, byte-oriented SHA-256. final() consumes the stream; init() reuses it.
class Sha256Simd {
public:
  using Digest = std::array<uint8_t, 32>;
  Sha256Simd() { init(); }
  void init();
  void update(llvm::ArrayRef<uint8_t> data);
  Digest final();
  static Digest hash(llvm::ArrayRef<uint8_t> data);

private:
  void blocks(const uint8_t *data, size_t count);
  std::array<uint32_t, 8> state;
  uint8_t tail[64];
  uint64_t bytes;
};
} // namespace hefra::compiler
