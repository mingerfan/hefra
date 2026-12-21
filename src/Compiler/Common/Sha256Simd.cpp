#include "Sha256Simd.h"
#include "CpuFeatures.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <cstring>
#if HEFRA_X86_SIMD
#include <immintrin.h>
#endif

namespace hefra::compiler {
namespace {
using namespace llvm::support::endian;
// FIPS 180-4, section 4.2.2.
alignas(16) constexpr uint32_t K[] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#if HEFRA_X86_SIMD
#define SHA_TARGET __attribute__((target("sha,sse4.1,ssse3")))
// Four rounds consume the oldest vector of the sixteen-word schedule. Replace
// it with W[t+16..t+19] while the independent state dependency chain runs.
template <unsigned T>
SHA_TARGET inline __attribute__((always_inline)) void rounds(__m128i &abef, __m128i &cdgh,
                                                            __m128i &a, __m128i b, __m128i c, __m128i d) {
  __m128i wk = _mm_add_epi32(a, _mm_load_si128(reinterpret_cast<const __m128i *>(K + T)));
  cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
  abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0e));
  if constexpr (T < 48) {
    a = _mm_sha256msg1_epu32(a, b);
    a = _mm_sha256msg2_epu32(_mm_add_epi32(a, _mm_alignr_epi8(d, c, 4)), d);
  }
}

template <unsigned T>
SHA_TARGET inline __attribute__((always_inline)) void schedule(__m128i &x, __m128i &y,
                                                              __m128i a, __m128i b, __m128i c, __m128i d) {
  rounds<T>(x, y, a, b, c, d);
  rounds<T + 4>(x, y, b, c, d, a);
  rounds<T + 8>(x, y, c, d, a, b);
  rounds<T + 12>(x, y, d, a, b, c);
  if constexpr (T < 48)
    schedule<T + 16>(x, y, a, b, c, d);
}

SHA_TARGET void shaBlocks(uint32_t *s, const uint8_t *data, size_t count) {
  const __m128i swap = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
  __m128i x = _mm_set_epi32(s[0], s[1], s[4], s[5]);
  __m128i y = _mm_set_epi32(s[2], s[3], s[6], s[7]);
  for (; count; --count, data += 64) {
    const auto *p = reinterpret_cast<const __m128i *>(data);
    __m128i oldX = x, oldY = y;
    schedule<0>(x, y, _mm_shuffle_epi8(_mm_loadu_si128(p), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(p + 1), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(p + 2), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(p + 3), swap));
    x = _mm_add_epi32(x, oldX);
    y = _mm_add_epi32(y, oldY);
  }
  _mm_storeu_si128(reinterpret_cast<__m128i *>(s), _mm_shuffle_epi32(_mm_unpackhi_epi64(x, y), 0xb1));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(s + 4), _mm_shuffle_epi32(_mm_unpacklo_epi64(x, y), 0xb1));
}
#undef SHA_TARGET
#endif

// LLVM 23 shifts a uint32_t byte count before widening to the SHA bit
// length. For unbounded streams and >=512 MiB messages, keep our own 64-bit
// count and use the same padding as SHA-NI even on scalar-only hosts.
uint32_t ror(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
void scalarBlock(std::array<uint32_t, 8> &s, const uint8_t *p) {
  auto [a, b, c, d, e, f, g, h] = s;
  uint32_t w[64];
  for (unsigned i = 0; i < 16; ++i)
    w[i] = read32be(p + i * 4);
  for (unsigned i = 16; i < 64; ++i) {
    uint32_t x = w[i - 15], y = w[i - 2];
    w[i] = w[i - 16] + (ror(x, 7) ^ ror(x, 18) ^ (x >> 3)) + w[i - 7] +
           (ror(y, 17) ^ ror(y, 19) ^ (y >> 10));
  }
  for (unsigned i = 0; i < 64; ++i) {
    uint32_t t = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
    uint32_t u = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    h = g;
    g = f;
    f = e;
    e = d + t;
    d = c;
    c = b;
    b = a;
    a = t + u;
  }
  s = {s[0] + a, s[1] + b, s[2] + c, s[3] + d, s[4] + e, s[5] + f, s[6] + g, s[7] + h};
}
} // namespace

void Sha256Simd::init() {
  state = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  bytes = 0;
}

void Sha256Simd::blocks(const uint8_t *data, size_t count) {
#if HEFRA_X86_SIMD
  if (CpuFeatures::hasShaNi())
    return shaBlocks(state.data(), data, count);
#endif
  for (; count; --count, data += 64)
    scalarBlock(state, data);
}

void Sha256Simd::update(llvm::ArrayRef<uint8_t> data) {
  if (data.empty())
    return;
  size_t used = bytes % 64;
  bytes += data.size();
  if (used) {
    size_t n = std::min(64 - used, data.size());
    std::memcpy(tail + used, data.data(), n);
    if (used + n < 64)
      return;
    blocks(tail, 1);
    data = data.drop_front(n);
  }
  if (data.size() >= 64) {
    blocks(data.data(), data.size() / 64);
    data = data.take_back(data.size() % 64);
  }
  if (!data.empty())
    std::memcpy(tail, data.data(), data.size());
}

Sha256Simd::Digest Sha256Simd::final() {
  size_t n = bytes % 64;
  tail[n++] = 0x80;
  if (n > 56) {
    std::memset(tail + n, 0, 64 - n);
    blocks(tail, 1);
    n = 0;
  }
  std::memset(tail + n, 0, 56 - n);
  write64be(tail + 56, bytes * 8);
  blocks(tail, 1);
  Digest result;
  for (size_t i = 0; i < state.size(); ++i)
    write32be(result.data() + 4 * i, state[i]);
  return result;
}

Sha256Simd::Digest Sha256Simd::hash(llvm::ArrayRef<uint8_t> data) {
  if (!CpuFeatures::hasShaNi() && data.size() < (1u << 29))
    return llvm::SHA256::hash(data);
  Sha256Simd stream;
  stream.update(data);
  return stream.final();
}
} // namespace hefra::compiler
