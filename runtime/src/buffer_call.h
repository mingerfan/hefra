#ifndef HEFRA_RT_BUFFER_CALL_H
#define HEFRA_RT_BUFFER_CALL_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace hefra::rt {
constexpr uint32_t kMaxBufferPorts = 256;
constexpr uint32_t kMaxBufferBasis = 4096;
constexpr uint32_t kMaxBufferParams = 65536;

// One rank in one call. A read may overlap other reads, never a write.
// Callers check end arithmetic before submitting byte offsets or addresses.
struct BufferAccess {
  uint64_t begin, end;
  bool write;
};
inline bool disjoint_buffer_writes(BufferAccess *spans, size_t count) {
  std::sort(spans, spans + count, [](auto a, auto b) { return a.begin < b.begin; });
  uint64_t last_end = 0, last_write = 0;
  for (size_t i = 0; i < count; ++i) {
    auto span = spans[i];
    if (span.begin < (span.write ? last_end : last_write)) return false;
    last_end = std::max(last_end, span.end);
    if (span.write) last_write = span.end;
  }
  return true;
}

// Used after the caller checks the ASCII identifier alphabet and length.
inline bool buffer_symbol(std::string_view name) {
  return name.find_first_of(".-") == name.npos &&
         ((name.size() > 4 && name.substr(0, 4) == "ext_") ||
          (name.size() > 6 && name.substr(0, 6) == "bench_") ||
          (name.size() > 8 && name.substr(0, 8) == "example_"));
}
} // namespace hefra::rt
#endif
