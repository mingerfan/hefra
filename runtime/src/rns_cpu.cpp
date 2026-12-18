#define HEFRA_RNS_IMPLEMENTATION
#define HEFRA_RNS_CERTIFY
#include "hefra_rt/rns_kernels.h"
#include "rns_profile.h"

#include <algorithm>
#include <memory>
#include <new>
#include <type_traits>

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
template <typename T> void transform(const HefraRnsContext &ctx, size_t l, T *row, bool inverse) {
  const u64 q = ctx.primes[l];
  const size_t n = ctx.n;
  const u64 *tw = (inverse ? ctx.inverse : ctx.forward).get() + l * n;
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
