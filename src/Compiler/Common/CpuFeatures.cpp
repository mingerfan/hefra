#include "CpuFeatures.h"
#include <cstdlib>
#include <cstring>
#if HEFRA_X86_SIMD
#include <cpuid.h>
#endif

namespace hefra::compiler {
namespace {
struct Features {
  bool sha = false, avx2 = false;

  Features() {
#if HEFRA_X86_SIMD
    const char *mode = std::getenv("HEFRA_CPU_SIMD");
    if (mode && (!std::strcmp(mode, "off") || !std::strcmp(mode, "0")))
      return;
    // The compiler's AVX2 predicate checks OSXSAVE and XCR0 as well as CPUID.
    avx2 = __builtin_cpu_supports("avx2");
    unsigned a, b, c, d;
    sha = __builtin_cpu_supports("ssse3") && __builtin_cpu_supports("sse4.1") &&
          __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 29));
#endif
  }
};

const Features &features() {
  static const Features detected;
  return detected;
}
} // namespace

bool CpuFeatures::hasShaNi() { return features().sha; }
bool CpuFeatures::hasAvx2() { return features().avx2; }
} // namespace hefra::compiler
