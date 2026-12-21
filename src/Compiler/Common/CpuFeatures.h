#pragma once

// Keep unsupported targets (including ARM until a Crypto backend is available)
// entirely free of x86 headers, intrinsics and target attributes.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define HEFRA_X86_SIMD 1
#else
#define HEFRA_X86_SIMD 0
#endif

namespace hefra::compiler {
class CpuFeatures {
public:
  static bool hasShaNi();
  static bool hasAvx2();
};
} // namespace hefra::compiler
