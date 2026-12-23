// One DOT2 per ciphertext component. Built separately with nvcc --cubin.
using Word = unsigned long long;

namespace {
// One row per limb, populated by the static init_mod_u64 kernel.
struct Mod {
  Word q, negInv, r2, invN;
};
static_assert(sizeof(Mod) == 32);

// Lazy Montgomery reduction: x*y/R mod q in [0,2q) for x*y < q*R, R=2^64.
__device__ Word reduce(Word x, Word y, const Mod &m) {
  const Word lo = x * y;
  const Word k = lo * m.negInv;
  return __umul64hi(x, y) + __umul64hi(k, m.q) + (lo != 0);
}
} // namespace

extern "C" __global__ void demo_dot2_u64(const Word *x, const Word *a,
                                         const Word *y, const Word *b,
                                         const void *mods, Word *out, Word n) {
  const Word j = Word(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  const Mod m = static_cast<const Mod *>(mods)[blockIdx.y];
  const Word i = blockIdx.y * n + j;
  const Word xi = x[i], ai = a[i], yi = y[i], bi = b[i];
  if (xi >= m.q || ai >= m.q || yi >= m.q || bi >= m.q)
    asm volatile("trap;");
  // Restore both products together. The lazy sum is < 4q < R (q < 2^60),
  // so sum*r2 < q*R and just one final subtraction suffices.
  const Word sum = reduce(xi, ai, m) + reduce(yi, bi, m);
  const Word value = reduce(sum, m.r2, m);
  out[i] = value >= m.q ? value - m.q : value;
}
