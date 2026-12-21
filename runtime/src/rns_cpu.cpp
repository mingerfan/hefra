#define HEFRA_RNS_IMPLEMENTATION
#define HEFRA_RNS_CERTIFY
#include "hefra_rt/rns_kernels.h"
#include "rns_profile.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define HEFRA_RNS_AVX2 1
#define AVX2 __attribute__((target("avx2")))
#define AVX2_INLINE AVX2 inline __attribute__((always_inline))
#else
#define HEFRA_RNS_AVX2 0
#endif

namespace {
using u64 = uint64_t;
using u32 = uint32_t;
using u128 = __uint128_t;

template <typename T> using Array = std::unique_ptr<T[]>;
template <typename T> Array<T> allocate(size_t count) {
  if (count > PTRDIFF_MAX / sizeof(T))
    return nullptr;
  return Array<T>(new (std::nothrow) T[count]);
}

// Canonical sums and a+q can need 33 bits for u32, at most 61 for u64.
u64 add(u64 a, u64 b, u64 q) { return a + b >= q ? a + b - q : a + b; }
u64 sub(u64 a, u64 b, u64 q) { return a >= b ? a - b : a + q - b; }
// Context/table setup can see either profile. Only widen beyond uint64
// when a factor actually needs more than one 32-bit word.
u64 mul(u64 a, u64 b, u64 q) {
  return (a | b) <= UINT32_MAX ? (a * b) % q : (u128(a) * b) % q;
}
// Online operations know the physical profile at dispatch time. This also
// applies to mixed-radix projections between *different* physical primes.
template <class T> using Product = std::conditional_t<sizeof(T) == 4, u64, u128>;
template <class T> u64 residueMul(u64 a, u64 b, u64 q) { return (Product<T>(a) * b) % q; }
u64 power(u64 a, u64 e, u64 q) {
  u64 x = 1;
  while (e) {
    if (e & 1)
      x = mul(x, a, q);
    e >>= 1;
    a = mul(a, a, q);
  }
  return x;
}

// These seven strong Miller-Rabin witnesses are deterministic below 2^64.
// Called only after checking q = 1 mod 2N, q > 2.
bool isPrime(u64 q) {
  u64 d = q - 1;
  unsigned s = 0;
  while (!(d & 1)) {
    ++s;
    d >>= 1;
  }
  for (u64 witness : {2u, 325u, 9375u, 28178u, 450775u, 9780504u, 1795265022u}) {
    if (witness % q == 0)
      continue;
    u64 x = power(witness, d, q);
    if (x == 1 || x == q - 1)
      continue;
    unsigned r = 1;
    for (; r < s; ++r) {
      x = mul(x, x, q);
      if (x == q - 1)
        break;
    }
    if (r == s)
      return false;
  }
  return true;
}

namespace fft = hefra_cert::fft;
using fft::Complex;
} // namespace

namespace rns = hefra_rns_detail;

struct HefraRnsContext {
  mutable rns::Counters counters;
  u32 n, limbs, format;
  Array<u64> primes, forward, inverse, invN;
  Array<u32> bitrev;
  Array<Complex> roots; // exp(-i*pi*k/N), shared by FFT and untwist
};

int hefra_rns_create(u32 n, u32 limbs, const u64 *primes, u32 format, HefraRnsContext **out) {
  if (!rns::valid_host_object(out))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  *out = nullptr;
  if (n < 2 || (n & (n - 1)) || !rns::valid_range(primes, limbs, sizeof(u64), alignof(u64)) ||
      (format != HEFRA_FORMAT_CANONICAL_U32_LE && format != HEFRA_FORMAT_CANONICAL_U64_LE))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  const size_t span = size_t(limbs) * n;
  if (span > PTRDIFF_MAX / sizeof(u64))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  for (u32 i = 0; i < limbs; ++i) {
    const u64 q = primes[i];
    if (!hefra::rt::fits_rns_profile(q, format) || q % (2ULL * n) != 1 ||
        std::find(primes, primes + i, q) != primes + i || !isPrime(q))
      return HEFRA_STATUS_INVALID_ARGUMENT;
  }
  std::unique_ptr<HefraRnsContext> ctx(new (std::nothrow) HefraRnsContext);
  if (!ctx)
    return HEFRA_STATUS_OUT_OF_MEMORY;
  ctx->n = n;
  ctx->limbs = limbs;
  ctx->format = format;
  ctx->primes = allocate<u64>(limbs);
  ctx->invN = allocate<u64>(limbs);
  ctx->forward = allocate<u64>(span);
  ctx->inverse = allocate<u64>(span);
  ctx->bitrev = allocate<u32>(n);
  ctx->roots = allocate<Complex>(n);
  if (!ctx->primes || !ctx->invN || !ctx->forward || !ctx->inverse || !ctx->bitrev || !ctx->roots)
    return HEFRA_STATUS_OUT_OF_MEMORY;

  ctx->bitrev[0] = 0;
  for (u32 k = 1; k < n; ++k)
    ctx->bitrev[k] = (ctx->bitrev[k / 2] >> 1) | ((k & 1) * (n / 2));
  fft::build_roots(ctx->roots.get(), n);
  for (u32 l = 0; l < limbs; ++l) {
    const u64 q = ctx->primes[l] = primes[l];
    u64 g = 2;
    while (power(g, (q - 1) / 2, q) != q - 1)
      ++g;
    const u64 psi = power(g, (q - 1) / (2ULL * n), q);
    const u64 invPsi = power(psi, q - 2, q);
    ctx->invN[l] = power(n, q - 2, q);
    u64 w = 1, iw = 1;
    for (u32 k = 0; k < n; ++k) {
      const size_t pos = size_t(l) * n + ctx->bitrev[k];
      ctx->forward[pos] = w;
      ctx->inverse[pos] = iw;
      w = mul(w, psi, q);
      iw = mul(iw, invPsi, q);
    }
  }
  *out = ctx.release();
  return HEFRA_STATUS_OK;
}

void hefra_rns_destroy(HefraRnsContext *ctx) { delete ctx; }
u32 hefra_rns_degree(const HefraRnsContext *ctx) { return ctx ? ctx->n : 0; }
u32 hefra_rns_limbs(const HefraRnsContext *ctx) { return ctx ? ctx->limbs : 0; }
u32 hefra_rns_format(const HefraRnsContext *ctx) { return ctx ? ctx->format : 0; }
const u64 *hefra_rns_primes(const HefraRnsContext *ctx) {
  return ctx ? ctx->primes.get() : nullptr;
}
const u64 *hefra_rns_twiddles(const HefraRnsContext *ctx, int inverse) {
  return ctx ? (inverse ? ctx->inverse : ctx->forward).get() : nullptr;
}

namespace {
#if HEFRA_RNS_AVX2
// This DSO also builds standalone. Keep its process-local switch independent
// of the compiler (and LLVM); the builtin includes OS support for YMM state.
bool useAvx2() {
  static const bool enabled = [] {
    const char *mode = std::getenv("HEFRA_CPU_SIMD");
    return (!mode || (std::strcmp(mode, "off") && std::strcmp(mode, "0"))) &&
           __builtin_cpu_supports("avx2");
  }();
  return enabled;
}

namespace simd {
using V = __m256i;
AVX2_INLINE V splat(u64 x) { return _mm256_set1_epi64x(x); }
AVX2_INLINE V plus(V x, V y) { return _mm256_add_epi64(x, y); }
AVX2_INLINE V minus(V x, V y) { return _mm256_sub_epi64(x, y); }
AVX2_INLINE V mul32(V x, V y) { return _mm256_mul_epu32(x, y); }
AVX2_INLINE V high(V x) { return _mm256_srli_epi64(x, 32); }
AVX2_INLINE V mulLow(V x, V y) {
  V cross = plus(mul32(x, high(y)), mul32(high(x), y));
  return plus(mul32(x, y), _mm256_slli_epi64(cross, 32));
}
// Unsigned high half, including both carries. In radix B=2^32 neither
// middle sum exceeds (B-1)^2 + (B-1), even for full-width operands.
AVX2_INLINE V mulHigh(V x, V y) {
  V t = plus(mul32(high(x), y), high(mul32(x, y)));
  V u = plus(mul32(x, high(y)), _mm256_and_si256(t, splat(UINT32_MAX)));
  return plus(mul32(high(x), high(y)), plus(high(t), high(u)));
}
// All corrected differences are in (-q, 3q), safely inside signed i64.
AVX2_INLINE V fixNegative(V x, V q) {
  return plus(x, _mm256_and_si256(q, _mm256_cmpgt_epi64(_mm256_setzero_si256(), x)));
}
AVX2_INLINE V reduce(V x, V q) { return fixNegative(minus(x, q), q); }

template <class T> AVX2_INLINE V load4(const T *p) {
  if constexpr (sizeof(T) == 4)
    return _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
  else
    return _mm256_loadu_si256(reinterpret_cast<const V *>(p));
}
template <class T> AVX2_INLINE void store4(T *p, V x) {
  if constexpr (sizeof(T) == 4) {
    V packed = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(packed));
  } else {
    _mm256_storeu_si256(reinterpret_cast<V *>(p), x);
  }
}

// A rounded-down Shoup preconditioner without extra per-twiddle storage.
// Narrow: f=floor(w*floor(2^64/q)/2^32), so 0 <= w*2^32/q-f < 2.
// Wide: s=floor(log2 q); mu=floor(2^(64+s)/q). Then f=floor(w*mu/2^s)
// underestimates w*2^64/q by < 3. Since b/2^64 < 1/16 in the wide
// case and b/2^32 < 1 in the narrow case, the integer quotient is at most
// one or two too small, respectively.
template <bool Narrow> struct Modulus {
  u64 mu;
  unsigned shift;
  V q;
  AVX2 explicit Modulus(u64 prime) : q(splat(prime)) {
    if constexpr (Narrow) {
      mu = UINT64_MAX / prime; // odd prime never divides 2^64
      shift = 32;
    } else {
      shift = 63 - __builtin_clzll(prime);
      mu = (u128(1) << (64 + shift)) / prime;
    }
  }
  u64 factor(u64 w) const {
    if constexpr (Narrow)
      return (w * mu) >> 32; // w < q
    else
      return (u128(w) * mu) >> shift;
  }
  AVX2_INLINE V multiply(V b, V w, V f) const {
    if constexpr (Narrow) {
      V estimate = high(mul32(b, f));
      V r = minus(mul32(b, w), mul32(estimate, q));
      return reduce(reduce(r, q), q);
    } else {
      V estimate = mulHigh(b, f);
      // Only the low words are needed since the true difference is < 2q.
      return reduce(minus(mulLow(b, w), mulLow(estimate, q)), q);
    }
  }
};

template <bool Narrow>
AVX2_INLINE void butterfly(V &a, V &b, V w, V f, const Modulus<Narrow> &m, bool inverse) {
  V v = inverse ? b : m.multiply(b, w, f);
  V diff = fixNegative(minus(a, v), m.q);
  a = reduce(plus(a, v), m.q);
  b = inverse ? m.multiply(diff, w, f) : diff;
}

template <class T, bool Narrow>
AVX2 void transform4(T *row, size_t n, const u64 *tw, u64 prime, u64 invN, bool inverse) {
  Modulus<Narrow> m(prime);
  for (size_t groups = inverse ? n / 2 : 1; groups && groups < n;
       groups = inverse ? groups / 2 : groups * 2) {
    const size_t stride = n / (2 * groups);
    if (stride >= 4) {
      for (size_t i = 0; i < groups; ++i) {
        u64 root = tw[groups + i];
        V w = splat(root), f = splat(m.factor(root));
        T *lo = row + 2 * i * stride, *hi = lo + stride;
        for (size_t j = 0; j < stride; j += 4) {
          V a = load4(lo + j), b = load4(hi + j);
          butterfly(a, b, w, f, m, inverse);
          store4(lo + j, a);
          store4(hi + j, b);
        }
      }
      continue;
    }
    // Across groups, transpose two adjacent vectors instead. Unpack orders
    // stride-one roots as 0,2,1,3; the same permutation undoes the transpose.
    for (size_t j = 0; j < n; j += 8) {
      const u64 *r = tw + groups + j / (2 * stride);
      V x = load4(row + j), y = load4(row + j + 4);
      V a, b, w, f;
      if (stride == 1) {
        a = _mm256_unpacklo_epi64(x, y);
        b = _mm256_unpackhi_epi64(x, y);
        w = _mm256_permute4x64_epi64(load4(r), 0xd8);
        f = _mm256_setr_epi64x(m.factor(r[0]), m.factor(r[2]), m.factor(r[1]), m.factor(r[3]));
      } else {
        a = _mm256_permute2x128_si256(x, y, 0x20);
        b = _mm256_permute2x128_si256(x, y, 0x31);
        w = _mm256_setr_epi64x(r[0], r[0], r[1], r[1]);
        u64 f0 = m.factor(r[0]), f1 = m.factor(r[1]);
        f = _mm256_setr_epi64x(f0, f0, f1, f1);
      }
      butterfly(a, b, w, f, m, inverse);
      if (stride == 1) {
        x = _mm256_unpacklo_epi64(a, b);
        y = _mm256_unpackhi_epi64(a, b);
      } else {
        x = _mm256_permute2x128_si256(a, b, 0x20);
        y = _mm256_permute2x128_si256(a, b, 0x31);
      }
      store4(row + j, x);
      store4(row + j + 4, y);
    }
  }
  if (inverse) {
    V w = splat(invN), f = splat(m.factor(invN));
    for (size_t j = 0; j < n; j += 4)
      store4(row + j, m.multiply(load4(row + j), w, f));
  }
}

template <class T> AVX2 void coefficients(const int64_t *coeff, T *row, size_t n, u64 prime) {
  V q = splat(prime), reciprocal = splat(UINT64_MAX / prime);
  for (size_t j = 0; j < n; j += 4) {
    V x = load4(coeff + j);
    V sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x);
    V mag = minus(_mm256_xor_si256(x, sign), sign); // unsigned, including |INT64_MIN|
    V quotient = mulHigh(mag, reciprocal); // at most one below floor(mag/q)
    V rem = reduce(minus(mag, mulLow(quotient, q)), q);
    store4(row + j, fixNegative(minus(_mm256_xor_si256(rem, sign), sign), q));
  }
}

// Four parallel signed Q112 products for one complex rotation. Keep the
// existing fixed-point certificate: even the discarded bits must agree with
// fft::mul, not just land close to the same binary64 FFT result.
static_assert(fft::frac == 112 && sizeof(Complex) == sizeof(V));
struct Wide {
  V lo, hi;
};
AVX2_INLINE Wide changeSign(Wide a, V sign) {
  V carry = _mm256_and_si256(sign, _mm256_cmpeq_epi64(a.lo, _mm256_setzero_si256()));
  return {minus(_mm256_xor_si256(a.lo, sign), sign), minus(_mm256_xor_si256(a.hi, sign), carry)};
}
struct Digits {
  V a, b, c, d;
};
AVX2_INLINE Digits split(Wide v) {
  // Radix 2^28 divides 2^112 exactly. Only the top digit can be 29 bits.
  V mask = splat((1u << 28) - 1);
  V mid = _mm256_or_si256(_mm256_srli_epi64(v.lo, 56), _mm256_slli_epi64(v.hi, 8));
  return {_mm256_and_si256(v.lo, mask), _mm256_and_si256(_mm256_srli_epi64(v.lo, 28), mask),
          _mm256_and_si256(mid, mask), _mm256_srli_epi64(v.hi, 20)};
}
AVX2_INLINE V carry28(V x) { return _mm256_srli_epi64(x, 28); }
AVX2_INLINE Wide fixedProduct(Digits x, Digits y) {
  // Each convolution column including carry is < 2^60. Propagate carries
  // from all four discarded columns before packing the upper four digits.
  V c0 = mul32(x.a, y.a);
  V c1 = plus(mul32(x.a, y.b), mul32(x.b, y.a));
  V c2 = plus(plus(mul32(x.a, y.c), mul32(x.c, y.a)), mul32(x.b, y.b));
  V c3 = plus(plus(mul32(x.a, y.d), mul32(x.d, y.a)), plus(mul32(x.b, y.c), mul32(x.c, y.b)));
  V c4 = plus(plus(mul32(x.b, y.d), mul32(x.d, y.b)), mul32(x.c, y.c));
  V c5 = plus(mul32(x.c, y.d), mul32(x.d, y.c));
  V c6 = mul32(x.d, y.d);
  c1 = plus(c1, carry28(c0));
  c2 = plus(c2, carry28(c1));
  c3 = plus(c3, carry28(c2));
  c4 = plus(c4, carry28(c3));
  c5 = plus(c5, carry28(c4));
  c6 = plus(c6, carry28(c5));
  V mask = splat((1u << 28) - 1);
  V lo = _mm256_or_si256(_mm256_and_si256(c4, mask), _mm256_slli_epi64(_mm256_and_si256(c5, mask), 28));
  return {_mm256_or_si256(lo, _mm256_slli_epi64(c6, 56)), _mm256_srli_epi64(c6, 8)};
}
AVX2_INLINE Complex rotate(const Complex &v, const Complex &w) {
  // Little-endian x86 lanes: [vx,vy,vx,vy] * [wx,wy,wy,wx].
  V a = _mm256_loadu_si256(reinterpret_cast<const V *>(&v));
  V b = _mm256_loadu_si256(reinterpret_cast<const V *>(&w));
  Wide x{_mm256_permute4x64_epi64(a, 0x88), _mm256_permute4x64_epi64(a, 0xdd)};
  Wide y{_mm256_permute4x64_epi64(b, 0x28), _mm256_permute4x64_epi64(b, 0x7d)};
  V sx = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x.hi);
  V sy = _mm256_cmpgt_epi64(_mm256_setzero_si256(), y.hi);
  Wide mag = fixedProduct(split(changeSign(x, sx)), split(changeSign(y, sy)));
  Wide z = changeSign(mag, _mm256_xor_si256(sx, sy));
  alignas(32) fft::I128 p[4];
  _mm256_store_si256(reinterpret_cast<V *>(p), _mm256_unpacklo_epi64(z.lo, z.hi));
  _mm256_store_si256(reinterpret_cast<V *>(p + 2), _mm256_unpackhi_epi64(z.lo, z.hi));
  return {p[0] - p[2], p[1] + p[3]};
}

AVX2 void encodeFft(Complex *work, const Complex *roots, size_t n) {
  for (size_t half = 1; half < n; half *= 2) {
    const size_t step = n / half;
    for (size_t base = 0; base < n; base += 2 * half) {
      for (size_t j = 0; j < half; ++j) {
        Complex &lo = work[base + j], &hi = work[base + j + half];
        // The two axes have exact roots 1 and -i.
        Complex v = j == 0 ? hi : 2 * j == half ? Complex{hi.y, -hi.x} : rotate(hi, roots[j * step]);
        Complex u = lo;
        lo = {(u.x + v.x) / 2, (u.y + v.y) / 2};
        hi = {(u.x - v.x) / 2, (u.y - v.y) / 2};
      }
    }
  }
}
} // namespace simd
#undef AVX2_INLINE
#undef AVX2
#endif

template <typename T> void transform(const HefraRnsContext &ctx, size_t l, T *row, bool inverse) {
  const u64 q = ctx.primes[l];
  const size_t n = ctx.n;
  const u64 *tw = (inverse ? ctx.inverse : ctx.forward).get() + l * n;
#if HEFRA_RNS_AVX2
  if (n >= 8 && useAvx2()) {
    if constexpr (sizeof(T) == 8) {
      if (q > UINT32_MAX)
        return simd::transform4<T, false>(row, n, tw, q, ctx.invN[l], inverse);
    }
    return simd::transform4<T, true>(row, n, tw, q, ctx.invN[l], inverse);
  }
#endif
  for (size_t groups = inverse ? n / 2 : 1; groups && groups < n;
       groups = inverse ? groups / 2 : groups * 2) {
    const size_t stride = n / (2 * groups);
    for (size_t i = 0; i < groups; ++i) {
      const u64 w = tw[groups + i];
      T *lo = row + 2 * i * stride, *hi = lo + stride;
      for (size_t j = 0; j < stride; ++j) {
        const u64 a = lo[j], b = hi[j];
        if (inverse) {
          lo[j] = add(a, b, q);
          hi[j] = residueMul<T>(sub(a, b, q), w, q);
        } else {
          const u64 v = residueMul<T>(b, w, q);
          lo[j] = add(a, v, q);
          hi[j] = sub(a, v, q);
        }
      }
    }
  }
  if (inverse)
    for (size_t j = 0; j < n; ++j)
      row[j] = residueMul<T>(row[j], ctx.invN[l], q);
}

template <typename T> void coeffToNtt(const HefraRnsContext &ctx, const int64_t *coeff, T *out) {
  for (size_t l = 0; l < ctx.limbs; ++l) {
    const int64_t q = static_cast<int64_t>(ctx.primes[l]);
    T *row = out + l * ctx.n;
#if HEFRA_RNS_AVX2
    if (ctx.n >= 4 && useAvx2())
      simd::coefficients(coeff, row, ctx.n, q);
    else
#endif
      for (size_t j = 0; j < ctx.n; ++j) {
        const int64_t rem = coeff[j] % q; // also defined for INT64_MIN
        row[j] = rem < 0 ? rem + q : rem;
      }
    transform(ctx, l, row, false);
  }
}

template <typename T> int encode(const HefraRnsContext &ctx, const HefraRnsCall &call, T *out) {
  const u64 scale = hefra_cert::bits(call.scale);
  if (!hefra_cert::valid_scale(scale))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  const size_t n = ctx.n;
  auto work = allocate<Complex>(n);
  auto coeff = allocate<int64_t>(n);
  if (!work || !coeff)
    return HEFRA_STATUS_OUT_OF_MEMORY;
  const auto *re = static_cast<const double *>(call.a);
  const auto *im = static_cast<const double *>(call.b);
  unsigned maxExp = 0;
  for (size_t i = 0; i < n / 2; ++i) {
    maxExp = std::max(maxExp, hefra_cert::exponent(hefra_cert::bits(re[i])));
    if (im)
      maxExp = std::max(maxExp, hefra_cert::exponent(hefra_cert::bits(im[i])));
  }
  if (maxExp == 2047)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  const int top = int(maxExp) - 1022;
  for (size_t i = 0, e = 1; i < n / 2; ++i, e = (5 * e) & (2 * n - 1)) {
    Complex z{fft::to_fixed(re[i], top), im ? fft::to_fixed(im[i], top) : 0};
    const size_t k = ctx.bitrev[e / 2];
    work[k] = z;
    work[n - 1 - k] = {z.x, -z.y};
  }
#if HEFRA_RNS_AVX2
  if (n >= 8 && useAvx2())
    simd::encodeFft(work.get(), ctx.roots.get(), n);
  else
#endif
    for (size_t half = 1; half < n; half *= 2)
      for (size_t base = 0; base < n; base += 2 * half)
        for (size_t j = 0; j < half; ++j)
          fft::butterfly(work[base + j], work[base + j + half], ctx.roots[j * (n / half)]);
  // Check for proven overflows before investing in any ambiguous cells.
  // Save their indices in consumed FFT scratch (pending <= j at each step).
  size_t pending = 0;
  for (size_t j = 0; j < n; ++j) {
    int rc = fft::certify(work[j], ctx.roots[j], top, scale, &coeff[j]);
    if (rc == HEFRA_STATUS_UNSUPPORTED)
      work[pending++].x = j;
    else if (rc != HEFRA_STATUS_OK)
      return rc;
  }
  for (size_t k = 0; k < pending; ++k) {
    u32 j = u32(work[k].x);
    int rc = hefra_cert::slow(ctx.n, j, re, im, call.scale, &coeff[j]);
    if (rc != HEFRA_STATUS_OK)
      return rc;
  }
  coeffToNtt(ctx, coeff.get(), out);
  if (call.out1)
    std::copy_n(coeff.get(), n, static_cast<int64_t *>(call.out1));
  return HEFRA_STATUS_OK;
}

struct Digit {
  size_t limb;
  u64 radix, invPrefix, value;
};

// Evaluate a mixed-radix expansion modulo q. Starting Horner at -1 rather
// than 0 subtracts the product of the radices without ever materializing it.
template <class T> u64 project(const Digit *digits, size_t count, u64 q, bool negative) {
  u64 x = negative ? q - 1 : 0;
  while (count) {
    const Digit &d = digits[--count];
    // x < q and value < radix, so the whole numerator is < q*radix
    // (below 2^64 for u32 and 2^120 for u64), even for different primes.
    x = (Product<T>(x) * d.radix + d.value) % q;
  }
  return x;
}

template <typename T>
int basisChange(const HefraRnsContext &ctx, const HefraRnsCall &call, const T *a, T *out) {
  const bool lift = call.op == HEFRA_RNS_MOD_UP;
  const size_t count = lift ? call.count : (call.op == HEFRA_RNS_RESCALE_LAST ? 1 : call.arg);
  const size_t limbs = ctx.limbs, n = ctx.n;
  if (!count || count > limbs || (lift ? !call.indices : count == limbs))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  const size_t outL = lift ? limbs : limbs - count;
  auto digits = allocate<Digit>(count);
  auto invDivisor = lift ? nullptr : allocate<u64>(outL);
  if (!digits || (!lift && !invDivisor))
    return HEFRA_STATUS_OUT_OF_MEMORY;
  for (size_t i = 0; i < count; ++i) {
    const size_t l = lift ? call.indices[i] : outL + i;
    if (l >= limbs)
      return HEFRA_STATUS_INVALID_ARGUMENT;
    const u64 q = ctx.primes[l];
    u64 prefix = 1;
    for (size_t h = 0; h < i; ++h) {
      if (digits[h].limb == l)
        return HEFRA_STATUS_INVALID_ARGUMENT;
      prefix = residueMul<T>(prefix, digits[h].radix, q);
    }
    digits[i] = {l, q, power(prefix, q - 2, q), 0};
  }
  if (!lift) {
    for (size_t l = 0; l < outL; ++l) {
      const u64 q = ctx.primes[l];
      u64 product = 1;
      for (size_t h = 0; h < count; ++h)
        product = residueMul<T>(product, digits[h].radix, q);
      invDivisor[l] = power(product, q - 2, q);
    }
  }
  for (size_t j = 0; j < n; ++j) {
    // Garner: the next digit corrects the previous partial lift at radix q.
    // For odd radices the digits of floor(product/2) are all floor(radix/2).
    // The most significant differing digit therefore decides the sign exactly.
    bool negative = false;
    for (size_t i = 0; i < count; ++i) {
      Digit &d = digits[i];
      const u64 q = d.radix, partial = project<T>(digits.get(), i, q, false);
      d.value = residueMul<T>(sub(a[d.limb * n + j], partial, q), d.invPrefix, q);
      if (d.value != q / 2)
        negative = d.value > q / 2;
    }
    for (size_t l = 0; l < outL; ++l) {
      const u64 q = ctx.primes[l], t = project<T>(digits.get(), count, q, negative);
      const size_t pos = l * n + j;
      out[pos] = lift ? t : residueMul<T>(sub(a[pos], t, q), invDivisor[l], q);
    }
  }
  return HEFRA_STATUS_OK;
}

template <typename T> int run(const HefraRnsContext &ctx, const HefraRnsCall &call) {
  const size_t n = ctx.n, limbs = ctx.limbs, span = limbs * n;
  const auto *a = static_cast<const T *>(call.a), *b = static_cast<const T *>(call.b),
             *c = static_cast<const T *>(call.c);
  auto *out = static_cast<T *>(call.out);
  switch (call.op) {
  case HEFRA_RNS_ADD:
  case HEFRA_RNS_SUB:
  case HEFRA_RNS_NEG:
  case HEFRA_RNS_MUL:
  case HEFRA_RNS_MADD:
    if ((!b && call.op != HEFRA_RNS_NEG) || (!c && call.op == HEFRA_RNS_MADD))
      return HEFRA_STATUS_INVALID_ARGUMENT;
    for (size_t l = 0; l < limbs; ++l) {
      const u64 q = ctx.primes[l];
      for (size_t k = l * n; k < (l + 1) * n; ++k) {
        switch (call.op) {
        case HEFRA_RNS_ADD:
          out[k] = add(a[k], b[k], q);
          break;
        case HEFRA_RNS_SUB:
          out[k] = sub(a[k], b[k], q);
          break;
        case HEFRA_RNS_NEG:
          out[k] = sub(0, a[k], q);
          break;
        case HEFRA_RNS_MUL:
          out[k] = residueMul<T>(a[k], b[k], q);
          break;
        default:
          out[k] = add(residueMul<T>(a[k], b[k], q), c[k], q);
          break;
        }
      }
    }
    break;
  case HEFRA_RNS_NTT:
  case HEFRA_RNS_INTT:
    std::copy_n(a, span, out);
    for (size_t l = 0; l < limbs; ++l)
      transform(ctx, l, out + l * n, call.op == HEFRA_RNS_INTT);
    break;
  case HEFRA_RNS_EMBED_P: {
    const size_t cut = limbs - call.arg;
    for (size_t i = 0; i < cut; ++i) {
      const u64 q = ctx.primes[i];
      u64 factor = 1;
      for (size_t j = cut; j < limbs; ++j)
        factor = residueMul<T>(factor, ctx.primes[j], q);
      for (size_t k = i * n; k < (i + 1) * n; ++k)
        out[k] = residueMul<T>(a[k], factor, q);
    }
    std::fill(out + cut * n, out + span, T(0));
    break;
  }
  case HEFRA_RNS_MOD_UP:
  case HEFRA_RNS_MOD_DOWN:
  case HEFRA_RNS_RESCALE_LAST:
    return basisChange(ctx, call, a, out);
  case HEFRA_RNS_KEY_SWITCH_INNER: {
    if (!call.count || !b || !c || !call.out1 || call.count > PTRDIFF_MAX / sizeof(T) / span)
      return HEFRA_STATUS_INVALID_ARGUMENT;
    auto *out1 = static_cast<T *>(call.out1);
    for (size_t l = 0; l < limbs; ++l) {
      const u64 q = ctx.primes[l];
      for (size_t k = l * n; k < (l + 1) * n; ++k) {
        u64 u0 = 0, u1 = 0;
        for (size_t d = 0; d < call.count; ++d) {
          const size_t i = d * span + k;
          u0 = add(u0, residueMul<T>(a[i], b[i], q), q);
          u1 = add(u1, residueMul<T>(a[i], c[i], q), q);
        }
        out[k] = u0;
        out1[k] = u1;
      }
    }
    break;
  }
  case HEFRA_RNS_AUTOMORPHISM_COEFF:
  case HEFRA_RNS_AUTOMORPHISM_NTT: {
    if (!(call.arg & 1))
      return HEFRA_STATUS_INVALID_ARGUMENT;
    const u64 mask = 2 * n - 1;
    for (size_t l = 0; l < limbs; ++l) {
      const size_t base = l * n;
      const u64 q = ctx.primes[l];
      for (size_t j = 0; j < n; ++j) {
        if (call.op == HEFRA_RNS_AUTOMORPHISM_COEFF) {
          const size_t e = (j * call.arg) & mask;
          out[base + (e % n)] = e < n ? a[base + j] : sub(0, a[base + j], q);
        } else {
          const size_t e = ((2ULL * ctx.bitrev[j] + 1) * call.arg) & mask;
          out[base + j] = a[base + ctx.bitrev[e / 2]];
        }
      }
    }
    break;
  }
  case HEFRA_RNS_MOD_REDUCE: {
    const auto *wide = static_cast<const u64 *>(call.a);
    for (size_t l = 0; l < limbs; ++l)
      for (size_t k = l * n; k < (l + 1) * n; ++k)
        out[k] = wide[k] % ctx.primes[l];
    break;
  }
  case HEFRA_RNS_COEFF_TO_NTT:
    coeffToNtt(ctx, static_cast<const int64_t *>(call.a), out);
    break;
  case HEFRA_RNS_ONLINE_ENCODE:
    return encode(ctx, call, out);
  default:
    return HEFRA_STATUS_INVALID_ARGUMENT;
  }
  return HEFRA_STATUS_OK;
}
} // namespace

int hefra_rns_cpu_metrics(const HefraRnsContext *ctx, HefraRnsMetrics *out) {
  if (!ctx || !rns::valid_host_object(out))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  ctx->counters.snapshot(out);
  return HEFRA_STATUS_OK;
}

int hefra_rns_cpu(const HefraRnsContext *ctx, const HefraRnsCall *call) {
  const auto start = rns::Clock::now();
  if (!ctx || !rns::valid_host_object(call) || call->abi_version != HEFRA_DISPATCH_ABI_VERSION ||
      call->struct_size < sizeof(*call) ||
      !rns::valid_operands(*call, ctx->n, ctx->limbs, ctx->format,
                           [](const void *, size_t, bool) { return true; }))
    return HEFRA_STATUS_INVALID_ARGUMENT;
  const int rc = ctx->format == HEFRA_FORMAT_CANONICAL_U32_LE ? run<u32>(*ctx, *call) : run<u64>(*ctx, *call);
  if (rc == HEFRA_STATUS_OK)
    ctx->counters.success(start);
  return rc;
}
