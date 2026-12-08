#include <stdint.h>

namespace {
// Both summands are canonical and q < 2^60, so the sum fits in uint64_t.
__device__ __forceinline__ uint64_t add_mod_u64(uint64_t x, uint64_t y, uint64_t q) {
  uint64_t sum = x + y;
  return sum >= q ? sum - q : sum;
}

__device__ uint64_t mul_mod_u64(uint64_t x, uint64_t scale, uint64_t q) {
  uint64_t product = 0;
  while (scale) {
    if (scale & 1) product = add_mod_u64(product, x, q);
    x = add_mod_u64(x, x, q);
    scale >>= 1;
  }
  return product;
}
} // namespace

extern "C" __global__ void hefra_ext_poly_scale_add_u64(
    const uint64_t *a, const uint64_t *b, uint64_t *out,
    uint64_t count, uint64_t scale, uint64_t modulus) {
  uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count)
    out[idx] = add_mod_u64(mul_mod_u64(a[idx], scale, modulus), b[idx], modulus);
}
