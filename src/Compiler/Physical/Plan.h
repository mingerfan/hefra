#pragma once

#include "hefra/Compiler/Physical.h"
#include "llvm/Support/Endian.h"
#include <vector>

namespace hefra::compiler::physical {
using llvm::StringRef;

inline BatchResult invalid(StringRef why) {
  return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT, why);
}
inline BatchResult exhausted() {
  return BatchResult::failure(HEFRA_COMPILER_MEMORY_LIMIT,
                              "physical plan exceeds compiler memory budget");
}

// Private C2 tables use little-endian scalars, never C++ object layouts. A
// short read poisons the cursor; check before using an index or allocating.
struct Reader {
  StringRef data;
  bool ok = true;
  StringRef take(size_t n) {
    if (!ok || n > data.size()) {
      ok = false;
      return {};
    }
    auto part = data.take_front(n);
    data = data.drop_front(n);
    return part;
  }
  uint32_t u32() {
    auto b = take(4);
    return ok ? llvm::support::endian::read32le(b.data()) : 0;
  }
  uint64_t u64() {
    auto b = take(8);
    return ok ? llvm::support::endian::read64le(b.data()) : 0;
  }
  StringRef text() { return take(u32()); }
  bool done() const { return ok && data.empty(); }
};
struct Writer {
  std::string &data;
  void u32(uint32_t x) {
    char b[4];
    llvm::support::endian::write32le(b, x);
    data.append(b, sizeof(b));
  }
  void u64(uint64_t x) {
    char b[8];
    llvm::support::endian::write64le(b, x);
    data.append(b, sizeof(b));
  }
};

struct Interval {
  int64_t begin, end;
  uint64_t size, offset = 0;
};
llvm::Expected<uint64_t> pack(std::vector<Interval> &values);
BatchResult arena(Reader in, uint64_t budget);
BatchResult logical(const BatchInput &input, Reader in);
BatchResult lowerHal(const BatchInput &input);
BatchResult resolve(const BatchInput &input, Reader in);
BatchResult scheduled(const BatchInput &input, Reader in);
BatchResult validateCommands(const BatchInput &input);
BatchResult expandCuda(StringRef recipes, StringRef sites, uint64_t budget);
BatchResult emitHds(StringRef schema, StringRef records, uint64_t budget);
} // namespace hefra::compiler::physical
