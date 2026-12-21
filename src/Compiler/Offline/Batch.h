#pragma once

#include "hefra/Compiler/Offline.h"
#include "hefra_rt/rns_kernels.h"
#include <array>
#include <vector>

namespace hefra::compiler::offline {
using Buffer = HefraCompilerBufferV1;
using Digest = std::array<uint8_t, 32>;

enum Kind : uint32_t { Wide = 1, Coeff = 2, Scalar = 3 };
enum Flags : uint32_t { Complex = 1, Replay = 2 };

struct Task {
  uint32_t kind, n, width, qCount, flags;
  uint64_t scaleBits;
  std::vector<uint64_t> primes;
  uint64_t size, offset = 0;
  uint32_t first, next = UINT32_MAX;
  Digest digest{};
  bool zero = false;
  const char *error = nullptr;
  HefraCompilerStatus status = HEFRA_COMPILER_DIAGNOSTIC;
};

// Each worker owns one plan. Evict before create (including on failed create),
// so a ladder of different bases never needs more than one plan's budget.
class Encoder {
public:
  const char *encode(const Task &task, llvm::ArrayRef<uint8_t> input, HefraCompilerStatus &status);
  llvm::ArrayRef<uint8_t> bytes() const { return {payload.get(), size}; }

private:
  std::unique_ptr<HefraRnsContext, decltype(&hefra_rns_destroy)> plan{nullptr, hefra_rns_destroy};
  std::unique_ptr<uint8_t[]> payload;
  size_t size = 0;
};

BatchResult run(const BatchInput &input);
} // namespace hefra::compiler::offline
