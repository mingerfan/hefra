// Same launch ABI as hefra_poly_madd_u64. Built separately with nvcc --cubin.
using Word = unsigned long long;

namespace {
// One row per limb, populated by the static init_mod_u64 kernel.
struct Mod {
  Word q, negInv, r2, invN;
};
static_assert(sizeof(Mod) == 32);

// Return x*y/R mod q without the final subtraction, R = 2^64. The low
// halves of x*y and k*q sum to R (or zero when both halves are zero).
__device__ Word reduce(Word x, Word y, const Mod &m) {
  const Word lo = x * y;
  const Word k = lo * m.negInv;
  return __umul64hi(x, y) + __umul64hi(k, m.q) + (lo != 0);
}
} // namespace

extern "C" __global__ void demo_madd_u64(const Word *a, const Word *b,
                                         const Word *c, const void *mods,
                                         Word *out, Word n) {
  const Word j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  const Mod m = static_cast<const Mod *>(mods)[blockIdx.y];
  const Word i = blockIdx.y * n + j;
  // All three input/output aliases are legal. Load before storing.
  const Word x = a[i], y = b[i], z = c[i];
  if (x >= m.q || y >= m.q || z >= m.q)
    asm volatile("trap;");
  // Reduce the product first, then restore canonical representation with
  // R^2. For q < 2^60 both products are < q*R, so each result is < 2q.
  Word sum = reduce(reduce(x, y, m), m.r2, m) + z;
  if (sum >= m.q)
    sum -= m.q;
  out[i] = sum >= m.q ? sum - m.q : sum;
}
