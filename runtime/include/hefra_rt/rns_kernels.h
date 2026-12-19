#ifndef HEFRA_RT_RNS_KERNELS_H
#define HEFRA_RT_RNS_KERNELS_H
#include "runtime.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable ordered CKKS basis. Distinct primes are 1 mod 2N and below
 * 2^32 for canonical u32, below 2^60 for canonical u64. */
typedef struct HefraRnsContext HefraRnsContext;
typedef struct HefraCudaRnsContext HefraCudaRnsContext;
typedef enum HefraRnsOp {
 HEFRA_RNS_ADD=1, HEFRA_RNS_SUB, HEFRA_RNS_NEG, HEFRA_RNS_MUL, HEFRA_RNS_MADD,
 HEFRA_RNS_NTT, HEFRA_RNS_INTT, HEFRA_RNS_RESCALE_LAST, HEFRA_RNS_MOD_UP,
 HEFRA_RNS_KEY_SWITCH_INNER, HEFRA_RNS_MOD_DOWN, HEFRA_RNS_AUTOMORPHISM_COEFF,
 HEFRA_RNS_AUTOMORPHISM_NTT, HEFRA_RNS_MOD_REDUCE, HEFRA_RNS_COEFF_TO_NTT,
 HEFRA_RNS_ONLINE_ENCODE, HEFRA_RNS_EMBED_P = 17
} HefraRnsOp;
/* Native kernel interface, not an untrusted bytecode format. Supply live
 * contiguous arrays of at least the documented lengths, naturally aligned
 * for their element type. Writes (out and any used out1) must be disjoint
 * from each other and all reads, even partially; read-only operands may alias.
 * Unless noted otherwise, operands are limb-major [L][N] in the context's
 * canonical u32/u64 LE format with residues in [0,q_l). Raw pointers do not
 * carry dtype or subview length: callers guarantee those and canonical values.
 * Unless noted, unused operands are ignored. MADD = a*b+c.
 * EMBED_P: NTT basis B||P, 0<arg=|P|<L. Read a[L-arg][N], multiply
 * each B row by product(P) modulo its prime, zero the remaining output
 * rows. count=0; indices/b/c/out1 must be null. No scale change.
 * RESCALE_LAST: L>=2, out[L-1][N]. MOD_DOWN: 0<arg<L trailing P limbs,
 * out[L-arg][N]. MOD_UP: indices[count] selects distinct source limbs of a
 * (0<count<=L, a extends through the largest selected limb); out contains
 * all L limbs. KEY_SWITCH_INNER: count>0, a=digits,b=key_b,
 * c=key_a each [count][L][N]; out=u0, out1=u1. AUTOMORPHISM: arg=g (odd).
 * MOD_REDUCE: a=u64[L][N]. COEFF_TO_NTT: a=i64[N]. ONLINE_ENCODE: a and b
 * real and optional imaginary double[N/2]; out1 optionally receives i64[N].
 * ONLINE_ENCODE rounds the exact inverse embedding times the exact binary64
 * scale once, nearest-even. Nonfinite input, nonpositive scale or a proven
 * i64 overflow is INVALID_ARGUMENT. If 4096 fractional bits of cosine bounds
 * do not certify a coefficient, returns UNSUPPORTED, never an approximation.
 * CUDA contexts support N <= 65536 and L <= 65535. CPU N is a power of two
 * in [2,2^31]; both implementations are subject to available memory.
 * The descriptor and indices[count] are immutable host memory. No raw host
 * pointer's allocation length can be checked; this includes CPU operands,
 * the prime array at create, and indices even for CUDA calls. All writable
 * buffers must be caller-owned, never context storage. CUDA a/b/c/out/out1
 * must be in ordinary device allocations on the context's device and CUDA
 * context (cudaMalloc or equivalent with a queryable allocation range; not
 * managed, host-mapped, or peer memory). Each device operand's entire range
 * starting at the supplied address must fit within its allocation. Supply
 * a valid stream of the same CUDA context (NULL selects the default stream).
 * All calls complete synchronously, including CUDA stream error detection. */
typedef struct HefraRnsCall {
 uint32_t abi_version,struct_size,op,arg,count;
 const uint32_t *indices;
 const void *a,*b,*c; void *out,*out1; double scale;
} HefraRnsCall;
/* Cumulative per-context snapshot; no input fields and no reset. op_count and
 * elapsed_ns cover successful top-level RNS ops only, timed on a monotonic
 * host clock through final synchronization (not GPU-only kernel time).
 * h2d_bytes/d2h_bytes count accepted runtime-initiated copies, including
 * table setup and copies during ops that subsequently fail. live/peak count
 * exact requested cudaMalloc bytes owned by this RNS context (resident
 * tables plus overlapping temporary lifetimes); exclude caller buffers and
 * transfers, allocator rounding, driver reserve and host memory. All four
 * CUDA byte counters are zero for CPU contexts. Destroy must not race a call. */
typedef struct HefraRnsMetrics {
 uint64_t op_count, elapsed_ns, h2d_bytes, d2h_bytes, live_device_bytes, peak_device_bytes;
} HefraRnsMetrics;
int hefra_rns_cpu_metrics(const HefraRnsContext*,HefraRnsMetrics*);
int hefra_rns_cuda_metrics(const HefraCudaRnsContext*,HefraRnsMetrics*);
int hefra_rns_create(uint32_t n,uint32_t limbs,const uint64_t *primes,uint32_t format,HefraRnsContext **out);
void hefra_rns_destroy(HefraRnsContext*);
uint32_t hefra_rns_degree(const HefraRnsContext*);
uint32_t hefra_rns_limbs(const HefraRnsContext*);
uint32_t hefra_rns_format(const HefraRnsContext*);
const uint64_t* hefra_rns_primes(const HefraRnsContext*);
const uint64_t* hefra_rns_twiddles(const HefraRnsContext*,int inverse);
int hefra_rns_cpu(const HefraRnsContext*,const HefraRnsCall*);
int hefra_rns_cuda_create(const HefraRnsContext*,int device,HefraCudaRnsContext**);
void hefra_rns_cuda_destroy(HefraCudaRnsContext*);
int hefra_rns_cuda(HefraCudaRnsContext*,const HefraRnsCall*,void *stream);
#ifdef __cplusplus
}
#endif
HEFRA_STATIC_ASSERT(sizeof(HefraRnsCall)==80 && offsetof(HefraRnsCall,indices)==24,"RNS call ABI");

HEFRA_STATIC_ASSERT(sizeof(HefraRnsMetrics)==48 && offsetof(HefraRnsMetrics,op_count)==0 &&
 offsetof(HefraRnsMetrics,elapsed_ns)==8 && offsetof(HefraRnsMetrics,h2d_bytes)==16 &&
 offsetof(HefraRnsMetrics,d2h_bytes)==24 && offsetof(HefraRnsMetrics,live_device_bytes)==32 &&
 offsetof(HefraRnsMetrics,peak_device_bytes)==40,"RNS metrics ABI");

#ifdef HEFRA_RNS_IMPLEMENTATION
#include <chrono>
#include <mutex>
namespace hefra_rns_detail {
using Clock = std::chrono::steady_clock;
struct Counters {
  std::mutex mutex;
  HefraRnsMetrics value{};

  void success(Clock::time_point start) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    std::lock_guard<std::mutex> lock(mutex);
    ++value.op_count;
    value.elapsed_ns += ns;
  }
  void copy_bytes(size_t bytes, bool to_device) {
    std::lock_guard<std::mutex> lock(mutex);
    (to_device ? value.h2d_bytes : value.d2h_bytes) += bytes;
  }
  void snapshot(HefraRnsMetrics *out) {
    std::lock_guard<std::mutex> lock(mutex);
    *out = value;
  }
};

// Never form an unchecked pointer end or product (including count * L * N).
inline bool valid_range(const void *p, size_t elements, size_t width, size_t align) {
  const auto addr = reinterpret_cast<uintptr_t>(p);
  return addr && addr % align == 0 && elements && elements <= PTRDIFF_MAX / width &&
         addr <= UINTPTR_MAX - elements * width;
}
template <typename T> bool valid_host_object(const T *p) {
  return valid_range(p, 1, sizeof(T), alignof(T));
}

// CPU and CUDA use identical extents and alias rules. `accessible` optionally
// verifies allocation/address space; validate indices before reading ANY entry.
// n and limbs are from a verified context; their uint32_t product fits size_t.
template <class Accessible>
bool valid_operands(const HefraRnsCall &s, uint32_t n, uint32_t limbs, uint32_t format, Accessible accessible) {
  const size_t word = format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  if (format != HEFRA_FORMAT_CANONICAL_U32_LE && format != HEFRA_FORMAT_CANONICAL_U64_LE)
    return false;
  const size_t span = size_t(n) * limbs;
  struct Range {
    uintptr_t begin, end;
    bool write;
  };
  // The descriptor was checked by the caller and must remain immutable.
  const auto desc = reinterpret_cast<uintptr_t>(&s);
  Range ranges[7] = {{desc, desc + sizeof(s), false}};
  size_t used = 1;
  auto add = [&](const void *ptr, size_t elements, size_t width, bool write = false, bool host = false) {
    if (!valid_range(ptr, elements, width, width))
      return false;
    const auto begin = reinterpret_cast<uintptr_t>(ptr), end = begin + elements * width;
    for (size_t i = 0; i < used; ++i) {
      const auto &r = ranges[i];
      if ((write || r.write) && begin < r.end && r.begin < end)
        return false;
    }
    ranges[used++] = {begin, end, write};
    return accessible(ptr, elements * width, host);
  };
  size_t a = span, b = 0, c = 0, out = span, out1 = 0;
  size_t aw = word, bw = word, out1w = word;
  switch (s.op) {
  case HEFRA_RNS_MADD:
    c = span;
    [[fallthrough]];
  case HEFRA_RNS_ADD:
  case HEFRA_RNS_SUB:
  case HEFRA_RNS_MUL:
    b = span;
    break;
  case HEFRA_RNS_NTT:
  case HEFRA_RNS_INTT:
  case HEFRA_RNS_NEG:
    break;
  case HEFRA_RNS_AUTOMORPHISM_COEFF:
  case HEFRA_RNS_AUTOMORPHISM_NTT:
    if (!(s.arg & 1))
      return false;
    break;
  case HEFRA_RNS_MOD_UP: {
    if (!s.count || s.count > limbs || !add(s.indices, s.count, sizeof(uint32_t), false, true))
      return false;
    uint32_t last = 0;
    for (uint32_t i = 0; i < s.count; ++i) {
      const uint32_t idx = s.indices[i];
      if (idx >= limbs)
        return false;
      if (idx > last)
        last = idx;
    }
    a = (size_t(last) + 1) * n; // not necessarily the full destination basis
    break;
  }
  case HEFRA_RNS_EMBED_P:
    if (s.struct_size != sizeof(s) || !s.arg || s.arg >= limbs || s.count || s.indices || s.b || s.c || s.out1)
      return false;
    a = size_t(limbs - s.arg) * n;
    break;
  case HEFRA_RNS_RESCALE_LAST:
  case HEFRA_RNS_MOD_DOWN: {
    const uint32_t drop = s.op == HEFRA_RNS_RESCALE_LAST ? 1 : s.arg;
    if (!drop || drop >= limbs)
      return false;
    out = size_t(limbs - drop) * n;
    break;
  }
  case HEFRA_RNS_KEY_SWITCH_INNER:
    if (!s.count || s.count > PTRDIFF_MAX / word / span)
      return false;
    a = b = c = size_t(s.count) * span;
    out1 = span;
    break;
  case HEFRA_RNS_MOD_REDUCE:
    aw = sizeof(uint64_t);
    break;
  case HEFRA_RNS_COEFF_TO_NTT:
    a = n;
    aw = sizeof(int64_t);
    break;
  case HEFRA_RNS_ONLINE_ENCODE:
    a = n / 2;
    b = s.b ? a : 0;
    out1 = s.out1 ? n : 0;
    aw = bw = sizeof(double);
    out1w = sizeof(int64_t);
    break;
  default:
    return false;
  }
  return add(s.a, a, aw) && (!b || add(s.b, b, bw)) && (!c || add(s.c, c, word)) &&
         add(s.out, out, word, true) && (!out1 || add(s.out1, out1, out1w, true));
}
} // namespace hefra_rns_detail
#endif // HEFRA_RNS_IMPLEMENTATION

#ifdef HEFRA_RNS_CERTIFY
#ifdef __cplusplus
#include <limits>
#include <string.h>
#ifdef __CUDACC__
#define HEFRA_CERT_INLINE static __host__ __device__ inline
#else
#define HEFRA_CERT_INLINE static inline
#endif
namespace hefra_cert {
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "CKKS slots and scale must be IEEE 754 binary64");
HEFRA_CERT_INLINE uint64_t bits(double x) {
#ifdef __CUDA_ARCH__
  return static_cast<uint64_t>(__double_as_longlong(x));
#else
  uint64_t u;
  memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

HEFRA_CERT_INLINE unsigned exponent(uint64_t bits) { return unsigned(bits >> 52) & 2047u; }
HEFRA_CERT_INLINE bool valid_scale(uint64_t bits) { return bits && bits < (uint64_t(2047) << 52); }
HEFRA_CERT_INLINE uint64_t mantissa(uint64_t bits) {
  constexpr uint64_t hidden = uint64_t(1) << 52;
  return (bits & (hidden - 1)) | (exponent(bits) ? hidden : 0);
}
HEFRA_CERT_INLINE int unit_exp(uint64_t bits) {
  int e = int(exponent(bits));
  return (e ? e : 1) - 1075; // exact value = signed mantissa * 2^unit_exp
}

namespace detail {
using Word = uint32_t;
using Wide = uint64_t;

// In units of 2^-1074 every finite slot component has magnitude < 2^2098.
// There are at most n <= 2^31 contributions, so 67 words suffice even for
// the sum of absolute weights. Apply the common positive scale *after* folding.
constexpr int weight_words = 67;
constexpr int max_precision = 4096;
constexpr int trig_words = max_precision / 32 + 1; // includes the unit bit
constexpr int sum_words = weight_words + trig_words;

// All arrays are little-endian base 2^32. Signed sums use modular unsigned
// operations (the magnitude bound above guarantees their sign bit is valid).
HEFRA_CERT_INLINE void accumulate(Word *dst, int nd, const Word *src, int ns, bool subtract) {
  Word carry = 0;
  for (int i = 0; i < nd && (i < ns || carry); ++i) {
    const Wide x = Wide(i < ns ? src[i] : 0) + carry;
    const Wide d = dst[i];
    dst[i] = subtract ? Word(d - x) : Word(d + x);
    carry = subtract ? Word(d < x) : Word((d + x) >> 32);
  }
}

HEFRA_CERT_INLINE void add_slot(Word *w, double x, bool subtract) {
  const Wide u = bits(x);
  const int shift = unit_exp(u) + 1074;
  const Wide mant = mantissa(u);
  if (!mant)
    return;
  const int r = shift % 32, i = shift / 32;
  const Wide low = mant << r;
  const Word part[] = {Word(low), Word(low >> 32), r ? Word(mant >> (64 - r)) : 0};
  accumulate(w + i, weight_words - i, part, 3, subtract != bool(u >> 63));
}

HEFRA_CERT_INLINE bool take_abs(Word *a, int len) {
  if (!(a[len - 1] >> 31))
    return false;
  Wide carry = 1;
  for (int i = 0; i < len; ++i) {
    carry += Word(~a[i]);
    a[i] = Word(carry);
    carry >>= 32;
  }
  return true;
}

HEFRA_CERT_INLINE int used(const Word *a, int len) {
  while (len && !a[len - 1])
    --len;
  return len;
}

HEFRA_CERT_INLINE void product(Word *p, const Word *a, int na, const Word *b, int nb) {
  for (int i = 0; i < na + nb; ++i)
    p[i] = 0;
  for (int i = 0; i < na; ++i) {
    if (!a[i])
      continue;
    Wide carry = 0;
    for (int j = 0; j < nb; ++j) {
      carry += Wide(a[i]) * b[j] + p[i + j]; // at most 2^64-1 including carry
      p[i + j] = Word(carry);
      carry >>= 32;
    }
    p[i + nb] = Word(carry);
  }
}

HEFRA_CERT_INLINE Word bit(const Word *a, int len, int pos) {
  return pos >= 0 && pos / 32 < len ? (a[pos / 32] >> (pos % 32)) & 1 : 0;
}

HEFRA_CERT_INLINE bool any_below(const Word *a, int len, int pos) {
  for (int i = 0; i < len && i < pos / 32; ++i)
    if (a[i])
      return true;
  return pos / 32 < len && (a[pos / 32] & ((Word(1) << (pos % 32)) - 1));
}

// Round signed a * mant / 2^shift to nearest, ties to even. Return -1 or
// +1 for a rounded value outside int64, 0 for success. Consumes a; shift>0.
HEFRA_CERT_INLINE int round_scaled(Word *a, int len, Wide mant, int shift, int64_t &out) {
  const bool neg = take_abs(a, len);
  const Word m[] = {Word(mant), Word(mant >> 32)};
  Word p[sum_words + 2];
  const int na = used(a, len);
  product(p, a, na, m, 2);
  const int np = used(p, na + 2);
  int top = np * 32 - 1;
  while (top >= 0 && !bit(p, np, top))
    --top;
  if (top >= shift + 64)
    return neg ? -1 : 1;
  Wide q = 0;
  for (int i = top; i >= shift; --i)
    q = (q << 1) | bit(p, np, i);
  const bool up = bit(p, np, shift - 1) && ((q & 1) || any_below(p, np, shift - 1));
  const Wide limit = Wide(INT64_MAX) + neg;
  if (q > limit || (q == limit && up))
    return neg ? -1 : 1;
  q += up;
  out = q == (Wide(1) << 63) ? INT64_MIN : neg ? -int64_t(q) : int64_t(q);
  return 0;
}

HEFRA_CERT_INLINE int compare(const Word *a, const Word *b, int len) {
  for (int i = len - 1; i >= 0; --i)
    if (a[i] != b[i])
      return a[i] > b[i] ? 1 : -1;
  return 0;
}

// dst = src * 2^k + low, k=1 or 2, low < 2^k; can shift in place.
HEFRA_CERT_INLINE void shift_in(Word *dst, const Word *src, int len, int k, Word low) {
  for (int i = 0; i < len; ++i) {
    const Word x = src[i];
    dst[i] = (x << k) | low;
    low = x >> (32 - k);
  }
}

// Replace an endpoint x by floor (or ceil) sqrt(U*(U +/- x)/2), U=2^prec.
// Read the radicand (U +/- x) << (prec-1) two bits at a time. For prefix
// root q and remainder r, the new root is 2q+1 iff 4r+pair >= 4q+1.
HEFRA_CERT_INLINE void half_angle(Word *x, int len, bool minus, bool ceil_root) {
  Word rad[trig_words], rem[trig_words], trial[trig_words];
  const int prec = 32 * (len - 1);
  for (int i = 0; i < len; ++i)
    rad[i] = rem[i] = 0;
  rad[len - 1] = 1;
  accumulate(rad, len, x, len, minus);
  for (int i = 0; i < len; ++i)
    x[i] = 0;
  for (int d = prec; d >= 0; --d) {
    const int pos = 2 * d - (prec - 1);
    const Word pair = (bit(rad, len, pos + 1) << 1) | bit(rad, len, pos);
    // q has at most prec-d bits so far, r <= 2q. Touch only live words.
    const int live = (prec - d + 3) / 32 + 1;
    shift_in(rem, rem, live, 2, pair);
    shift_in(trial, x, live, 2, 1);
    const bool take = compare(rem, trial, live) >= 0;
    if (take)
      accumulate(rem, live, trial, live, true);
    shift_in(x, x, live, 1, take);
  }
  if (ceil_root && used(rem, len)) {
    const Word one = 1;
    accumulate(x, len, &one, 1, false);
  }
}

// Fold an arbitrary phase modulo 2m. Unsigned wrap is intentional, even at
// m=2^31, since 2m is a power of two dividing 2^32.
HEFRA_CERT_INLINE Word fold(Word phase, Word m, bool &neg) {
  Word k = phase & (2 * m - 1);
  if (k > m)
    k = 2 * m - k;
  neg = k > m / 2;
  return neg ? m - k : k;
}

// k is odd, 0 < k < m/2. Starting from |cos(pi*k/2)|=0, halve the
// angle at each level. The negative branch reverses the interval endpoints.
HEFRA_CERT_INLINE void cos_bounds(Word m, Word k, Word *lo, Word *hi, int len) {
  for (int i = 0; i < len; ++i)
    lo[i] = hi[i] = 0;
  for (Word d = 2; d != m; d *= 2) {
    bool neg;
    fold(k, d, neg);
    half_angle(lo, len, neg, neg);
    half_angle(hi, len, neg, !neg);
    if (neg)
      for (int i = 0; i < len; ++i) {
        const Word t = hi[i];
        hi[i] = lo[i];
        lo[i] = t;
      }
  }
}

HEFRA_CERT_INLINE void add_cos(Word *lo, Word *hi, Word *w, Word m, Word k, int len) {
  const bool neg = take_abs(w, weight_words);
  const int nw = used(w, weight_words);
  if (!nw)
    return; // exact cancellation BEFORE enclosing the irrational
  Word l[trig_words], h[trig_words], p[sum_words];
  cos_bounds(m, k, l, h, len);
  product(p, w, nw, neg ? h : l, len);
  accumulate(lo, weight_words + len, p, nw + len, neg);
  product(p, w, nw, neg ? l : h, len);
  accumulate(hi, weight_words + len, p, nw + len, neg);
}

// After removing the common power of two from j,n, phases are odd multiples
// of pi/m. Group the slots by index modulo stride. For m>=8, 5 has order
// m/2 mod 2m and 5^(m/8) has order four and is 1 mod m/2 (by successive
// squaring). Each group thus visits all four quarter-turns of its phase,
// with repeats. Distinct groups cannot be reflections of each other: for
// m>=8 all phases are j mod 4 whereas the reflected phases are -j mod 4.
// Consequently these two bins contain ALL contributions to k and m/2-k.
// For m=4 there is just one group and the two bins coincide.
HEFRA_CERT_INLINE void enclose(Word n, Word m, Word odd_j, const double *re, const double *im, Word *lo,
                               Word *hi, int len) {
  const Word stride = m >= 8 ? m / 8 : 1, mask = 2 * m - 1;
  Word step = 5;
  for (Word s = 1; s < stride; s *= 2)
    step = step * step & mask;
  Word phase = odd_j;
  for (Word b = 0; b < stride; ++b, phase = 5 * phase & mask) {
    Word w[2][weight_words] = {};
    bool neg;
    const Word k = fold(phase, m, neg);
    Word t = phase;
    for (Word i = b; i < n / 2; i += stride, t = t * step & mask) {
      const Word kr = fold(t, m, neg);
      add_slot(w[kr != k], re[i], neg);
      if (im) {
        const Word ki = fold(m / 2 - t, m, neg); // sin(t) = cos(pi/2-t)
        add_slot(w[ki != k], im[i], neg);
      }
    }
    add_cos(lo, hi, w[0], m, k, len);
    if (k != m / 2 - k)
      add_cos(lo, hi, w[1], m, m / 2 - k, len);
  }
}
} // namespace detail

// Certify one coefficient with the inverse embedding and single nearest-even
// rounding of oracle/ckks.py. re[n/2] is required, im may be null (zero).
// Precondition: finite binary64 components, finite positive binary64 scale.
// Writes *result only on OK. INVALID_ARGUMENT includes a proven out-of-int64
// rounded value; UNSUPPORTED means that the precision budget did not decide.
// All power-of-two degrees 2..2^31 fit the exact accumulators. No heap,
// recursion, libm, or degree-sized tables. Each pass visits each slot once;
// half angles cost O(m log(m) P^2) bit operations, m the reduced degree.
// Precision P doubles from 128 to 4096 fractional bits (at most six passes).
// Fixed arrays take several KiB of local memory per CUDA thread, independent
// of n. Intended for ambiguous coefficients, not as a batched FFT.
HEFRA_CERT_INLINE int slow(uint32_t n, uint32_t j, const double *re, const double *im, double scale,
                           int64_t *result) {
  using namespace detail;
  if (n < 2 || (n & (n - 1)) || j >= n || !re || !result)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  const Wide mant = mantissa(bits(scale));
  int shift = 1074 - unit_exp(bits(scale)); // slot * scale in units 2^(-shift) before 2/n
  for (Word s = n / 2; s > 1; s /= 2)
    ++shift;

  if (!j || j == n / 2) {
    // 5^i = 1 mod 4. On either axis the entire sum is rational, including
    // exact half-integers. Never approximate the zero or the unit cosine.
    Word sum[weight_words] = {};
    const double *v = j ? im : re;
    if (v)
      for (Word i = 0; i < n / 2; ++i)
        add_slot(sum, v[i], false);
    return round_scaled(sum, weight_words, mant, shift, *result) ? HEFRA_STATUS_INVALID_ARGUMENT
                                                                 : HEFRA_STATUS_OK;
  }
  Word m = n;
  while (!(j & 1)) {
    j /= 2;
    m /= 2;
  }
  // Off-axis, every surviving folded cosine has odd index strictly between
  // 0 and m/2. These cosines and 1 are Q-linearly independent (cyclotomic
  // basis), so the only rational case here is exact cancellation to zero.
  for (int prec = 128; prec <= max_precision; prec *= 2) {
    const int len = prec / 32 + 1, ns = weight_words + len;
    Word lo[sum_words] = {}, hi[sum_words] = {};
    enclose(n, m, j, re, im, lo, hi, len);
    int64_t l, h;
    const int lr = round_scaled(lo, ns, mant, shift + prec, l);
    const int hr = round_scaled(hi, ns, mant, shift + prec, h);
    if (lr != hr)
      continue;
    if (lr)
      return HEFRA_STATUS_INVALID_ARGUMENT; // interval wholly on one side
    if (l == h) {
      *result = l;
      return HEFRA_STATUS_OK;
    }
  }
  return HEFRA_STATUS_UNSUPPORTED;
}

// Fast certificate, shared by CPU and device: a block-floating FFT in units
// of 2^(top-112), where 2^top bounds every slot component. Unlike binary64
// it preserves useful absolute precision even for integer results near 2^63.
namespace fft {
using U128 = unsigned __int128;
using I128 = __int128;
constexpr int frac = 112;
constexpr I128 S = I128(1) << frac;
struct Complex {
  I128 x, y;
};

// Signed fixed-point product truncated toward zero. Limbs split at 56 bits
// compute floor(|a*b|/S) without forming a 224-bit product. |a|,|b| < 2*S.
HEFRA_CERT_INLINE I128 mul(I128 a, I128 b) {
  U128 x = a < 0 ? -a : a, y = b < 0 ? -b : b;
  constexpr uint64_t mask = (uint64_t(1) << 56) - 1;
  uint64_t xl = uint64_t(x) & mask, yl = uint64_t(y) & mask;
  uint64_t xh = uint64_t(x >> 56), yh = uint64_t(y >> 56);
  U128 mid = U128(xh) * yl + U128(yh) * xl + ((U128(xl) * yl) >> 56);
  I128 p = I128(U128(xh) * yh + (mid >> 56));
  return (a < 0) != (b < 0) ? -p : p;
}

static inline Complex octant_root(uint32_t k, uint32_t n, unsigned log_n) {
  // P = floor(pi*S). A rational certificate: A(x,m) is the first m terms
  // of the alternating atan(1/x) series. The lower/upper Machin sums
  // 16*A(5,32)-4*A(239,33) and 16*A(5,33)-4*A(239,32) both lie strictly
  // between P/S and (P+1)/S. Compute floor(P*k/n) without overflowing.
  constexpr U128 P = (U128(0x3243f6a8885a3ULL) << 64) | 0x08d313198a2e0370ULL;
  I128 x = I128((P >> log_n) * k + (((uint64_t(P) & (n - 1)) * k) >> log_n));
  I128 xx = mul(x, x), ct = S, st = x, cs = ct, sn = st;
  for (int j = 1; j < 20; ++j) {
    ct = mul(ct, xx) / ((2 * j - 1) * (2 * j));
    st = mul(st, xx) / ((2 * j) * (2 * j + 1));
    cs += (j & 1) ? -ct : ct;
    sn += (j & 1) ? -st : st;
  }
  // Compared with Taylor at x/S <= pi/4 < 1, xx is in error by < 1
  // unit. Each term has magnitude <= S. If its error is E, the next
  // error is < (E+2)/denominator + 1 <= E/2+2, hence < 4. Tail after
  // 20 terms is <= S/40! < 1. Replacing x/S by pi*k/n costs < 2 more
  // units (derivatives bounded by 1). Each coordinate error is < 128.
  return {cs, -sn};
}

// Table exp(-i*pi*k/n). Compute only the first octant from Taylor; all
// other octants follow by exact symmetry. Host context setup only.
static inline void build_roots(Complex *table, uint32_t n) {
  unsigned log_n = 0;
  for (uint32_t t = n; t > 1; t /= 2)
    ++log_n;
  for (uint32_t k = 0; k <= n / 4; ++k)
    table[k] = octant_root(k, n, log_n);
  for (uint32_t i = n / 4 + 1; i < n; ++i) {
    uint32_t k = i <= n / 2 ? i : n - i;
    Complex v = k <= n / 4 ? table[k] : table[n / 2 - k];
    if (k > n / 4)
      v = {-v.y, -v.x};
    table[i] = {i > n / 2 ? -v.x : v.x, v.y};
  }
}

HEFRA_CERT_INLINE I128 to_fixed(double a, int top) {
  uint64_t raw = bits(a);
  int shift = unit_exp(raw) - top + frac;
  // top = max(biased exponents) - 1022, including the all-subnormal case.
  // |a| <= 2^top, shift <= 60; each discarded tail costs < 1 unit.
  U128 m = mantissa(raw);
  I128 v = shift >= 0 ? I128(m << shift) : shift <= -53 ? 0 : I128(m >> -shift);
  return raw >> 63 ? -v : v;
}

// Normalize by 1/2 at each butterfly. In S units the exact input norm
// is <= sqrt(2)*S. The normalized exact butterfly preserves that bound by
// the triangle inequality. Initial norm error E < 2. Given E < S/2, the
// computed v has norm < 2*S; rotation adds < 2*256 units of norm error
// from the root and < 3 from truncating the four products. Averaging with
// u and truncating costs < 260 additional units per stage. By induction
// E < 2+260*log2(n) < S/2 throughout.
HEFRA_CERT_INLINE void butterfly(Complex &lo, Complex &hi, Complex w) {
  Complex u = lo, v = hi;
  I128 x = mul(v.x, w.x) - mul(v.y, w.y), y = mul(v.x, w.y) + mul(v.y, w.x);
  lo = {(u.x + x) / 2, (u.y + y) / 2};
  hi = {(u.x - x) / 2, (u.y - y) / 2};
}

struct Rounded {
  int edge; // -1 for below INT64_MIN, +1 for above INT64_MAX, 0 in-range
  int64_t value;
};
// Round exactly a*m*2^e. The high limb retains >=65 significant bits when
// discarding a low limb, so its sticky bit suffices for in-range rounding.
HEFRA_CERT_INLINE Rounded round_endpoint(I128 a, uint64_t m, int e) {
  U128 mag = a < 0 ? -a : a;
  U128 prod = U128(uint64_t(mag)) * m;
  U128 hi = (mag >> 64) * m + (prod >> 64);
  bool sticky = false;
  if (hi >> 64) {
    sticky = uint64_t(prod) != 0;
    prod = hi;
    e += 64;
  } else {
    prod = (hi << 64) | uint64_t(prod);
  }
  Rounded overflow{a < 0 ? -1 : 1, 0};
  U128 limit = (U128(1) << 63) - (a >= 0);
  if (!prod || e < -128)
    return {0, 0};
  if (e >= 0) {
    if (e >= 64 || prod > (limit >> e))
      return overflow;
    prod <<= e;
  } else {
    int r = -e;
    U128 half = U128(1) << (r - 1);
    bool above = (prod & (half - 1)) != 0 || sticky;
    bool round_bit = (prod & half) != 0;
    prod = r == 128 ? 0 : prod >> r;
    prod += round_bit && (above || (prod & 1));
    if (prod > limit)
      return overflow;
  }
  if (prod == (U128(1) << 63))
    return {0, INT64_MIN};
  return {0, a < 0 ? -int64_t(prod) : int64_t(prod)};
}

HEFRA_CERT_INLINE int certify(Complex v, Complex w, int top, uint64_t scale_bits, int64_t *out) {
  I128 x = mul(v.x, w.x) - mul(v.y, w.y);
  // Final untwist adds < 515 units. Both endpoints must be inside the same
  // rounding cell (or both outside int64 on the SAME side). Never guess.
  constexpr int radius = 2 + 260 * 31 + 515; // all uint32_t power-of-two n
  int e = top + unit_exp(scale_bits) - frac;
  Rounded lo = round_endpoint(x - radius, mantissa(scale_bits), e);
  Rounded hi = round_endpoint(x + radius, mantissa(scale_bits), e);
  if (lo.edge != hi.edge || lo.value != hi.value)
    return HEFRA_STATUS_UNSUPPORTED;
  if (lo.edge)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  *out = lo.value;
  return HEFRA_STATUS_OK;
}
} // namespace fft
} // namespace hefra_cert
#undef HEFRA_CERT_INLINE
#endif // __cplusplus
#endif // HEFRA_RNS_CERTIFY
#endif // HEFRA_RT_RNS_KERNELS_H
