// Private CUDA word arithmetic shared by the standalone and AOT kernels.
#pragma once
#include <stdint.h>

namespace hefra_u32 {
// R = 2^32, k = -ab/q (mod R). The low half of ab+kq vanishes.
// For q < R/4, a < 4q and b < q imply ab < Rq, so the sum fits u64
// and the quotient is below 2q. Only NTT tiles may keep it unreduced.
__device__ __forceinline__ uint32_t mont_lazy(uint32_t a, uint32_t b, uint32_t q, uint32_t neg_inv) {
  uint64_t ab = uint64_t(a) * b;
  uint32_t k = uint32_t(ab) * neg_inv;
  return uint32_t((ab + uint64_t(k) * q) >> 32);
}

// Canonical operands. Below R/2 the same numerator fits even for 31-bit
// primes. Otherwise preserve bit 64: a carry means the true quotient is
// R+r >= q. Subtraction in u32 then gives exactly R+r-q (which is < q).
template <unsigned Bits>
__device__ __forceinline__ uint32_t mont(uint32_t a, uint32_t b, uint32_t q, uint32_t neg_inv) {
  uint64_t ab = uint64_t(a) * b;
  uint32_t k = uint32_t(ab) * neg_inv;
  uint64_t sum = ab + uint64_t(k) * q;
  uint32_t r = uint32_t(sum >> 32);
  return ((Bits == 32 && sum < ab) || r >= q) ? r - q : r;
}
} // namespace hefra_u32
