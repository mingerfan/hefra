#include "Numeric.h"
#include "../Common/CpuFeatures.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/bit.h"
#include <algorithm>
#include <cassert>
#include <limits>
#if HEFRA_X86_SIMD
#include <immintrin.h>
#endif

using llvm::APInt;
namespace hefra::compiler::stage1 {
namespace {
APInt trim(const APInt &v) {
  return v.zextOrTrunc(std::max(1u, v.getActiveBits()));
}
APInt product(const APInt &a, const APInt &b) {
  if (a.isOne())
    return b;
  if (b.isOne())
    return a;
  unsigned width = std::max(1u, a.getActiveBits() + b.getActiveBits());
  return a.zextOrTrunc(width) * b.zextOrTrunc(width);
}
APInt shift(const APInt &v, unsigned bits) {
  return v.zext(v.getBitWidth() + bits).shl(bits);
}
int compare(const APInt &a, const APInt &b) {
  if (a.getActiveBits() != b.getActiveBits())
    return a.getActiveBits() < b.getActiveBits() ? -1 : 1;
  APInt x = trim(a), y = trim(b);
  return x == y ? 0 : x.ult(y) ? -1 : 1;
}
// Exact floor quotient and remainder. One decision, including ties, at the
// destination precision. Directed rounding is equivalent to first doing RN
// and then moving one ULP iff RN was on the wrong side.
APInt divide(APInt n, APInt d, int direction) {
  unsigned w = std::max(n.getBitWidth(), d.getBitWidth()) + 1;
  n = n.zext(w);
  d = d.zext(w);
  APInt q, r;
  APInt::udivrem(n, d, q, r);
  if (direction > 0
          ? !r.isZero()
          : direction == 0 && (r.shl(1).ugt(d) || (r.shl(1) == d && q[0])))
    ++q;
  return q;
}
} // namespace

Rational::Rational(APInt num, APInt den, bool neg)
    : n(std::move(num)), d(std::move(den)), negative(neg && !n.isZero()) {
  assert(!d.isZero());
  if (n.isZero()) {
    n = APInt(1, 0);
    d = APInt(1, 1);
  } else {
    unsigned common = std::min(n.countr_zero(), d.countr_zero());
    n = trim(n.lshr(common));
    d = trim(d.lshr(common));
  }
}
Rational Rational::integer(uint64_t value) {
  return Rational(APInt(64, value), APInt(1, 1), false);
}
Rational::Rational(double x) : n(1, 0), d(1, 1), negative(false) {
  assert(std::isfinite(x));
  if (x == 0)
    return;
  negative = std::signbit(x);
  uint64_t bits = llvm::bit_cast<uint64_t>(x);
  int biased = (bits >> 52) & 2047;
  uint64_t sig = (bits & ((1ULL << 52) - 1)) | (uint64_t(biased != 0) << 52);
  unsigned zeros = llvm::countr_zero(sig);
  n = APInt(64, sig >> zeros);
  int exp = std::max(biased, 1) - 1075 + int(zeros);
  if (exp > 0)
    n = shift(n, exp);
  if (exp < 0)
    d = shift(d, -exp);
}
Rational Rational::operator+(const Rational &b) const {
  if (n.isZero())
    return b;
  if (b.n.isZero())
    return *this;
  APInt lhs = product(n, b.d), rhs = product(b.n, d);
  unsigned w = std::max(lhs.getBitWidth(), rhs.getBitWidth()) + 1;
  lhs = lhs.zext(w);
  rhs = rhs.zext(w);
  APInt den = product(d, b.d);
  if (negative == b.negative)
    return Rational(lhs + rhs, std::move(den), negative);
  if (lhs.ult(rhs))
    return Rational(rhs - lhs, std::move(den), b.negative);
  return Rational(lhs - rhs, std::move(den), negative);
}
Rational Rational::operator*(const Rational &b) const {
  return Rational(product(n, b.n), product(d, b.d), negative != b.negative);
}
Rational Rational::operator/(const Rational &b) const {
  return Rational(product(n, b.d), product(d, b.n), negative != b.negative);
}
bool Rational::operator<(const Rational &b) const {
  if (negative != b.negative)
    return negative;
  int cmp = compare(product(n, b.d), product(d, b.n));
  return negative ? cmp > 0 : cmp < 0;
}
bool Rational::isInteger() const { return d.isOne(); } // dyadic literals only
Rational Rational::nearestInteger() const {
  return Rational(divide(n, d, 0), APInt(1, 1), negative);
}
std::string Rational::integerString() const {
  assert(d.isOne());
  llvm::SmallString<64> s;
  n.toStringUnsigned(s);
  return (negative ? "-" : "") + s.str().str();
}
double Rational::round(int direction) const {
  if (n.isZero())
    return 0.; // Fraction(-0.) has no sign
  if (negative)
    direction = -direction;
  int exp = int(n.getActiveBits()) - int(d.getActiveBits());
  if (exp >= 0 ? compare(n, shift(d, exp)) < 0 : compare(shift(n, -exp), d) < 0)
    --exp;
  auto overflow = [&] {
    double f = direction < 0 ? std::numeric_limits<double>::max() : INFINITY;
    return negative ? -f : f;
  };
  if (exp > 1023)
    return overflow();
  int unit = std::max(-1074, exp - 52);
  auto sig = divide(unit < 0 ? shift(n, -unit) : n,
                    unit > 0 ? shift(d, unit) : d, direction);
  uint64_t mantissa = sig.getZExtValue();
  if (exp == 1023 && mantissa == (1ULL << 53))
    return overflow();
  double value = std::ldexp(double(mantissa), unit);
  return negative ? -value : value;
}

void Bound::scaleError(const Rational &ratio, double extra) {
  if (!finite() || !std::isfinite(extra)) {
    error = INFINITY;
    return;
  }
  error =
      (ratio * Rational(error) +
       (ratio - Rational(1.)).abs() * Rational(magnitude()) + Rational(extra))
          .round();
}
Bound add(const Bound &a, const Bound &b, bool subtract) {
  if (!std::isfinite(a.magnitude()) || !std::isfinite(b.magnitude()))
    return {};
  Bound out;
  if (a.finite() && b.finite())
    out.error = (Rational(a.error) + Rational(b.error)).round();
  if (a.real() && b.real()) {
    out.lo = (Rational(a.lo) + Rational(subtract ? -b.hi : b.lo)).round(-1);
    out.hi = (Rational(a.hi) + Rational(subtract ? -b.lo : b.hi)).round();
  } else {
    out.hi = (Rational(a.magnitude()) + Rational(b.magnitude())).round();
  }
  if (a.coeff && b.coeff)
    out.coeff = *a.coeff + (subtract ? -*b.coeff : *b.coeff);
  return out;
}
Bound mul(const Bound &a, const Bound &b, bool square) {
  if (!std::isfinite(a.magnitude()) || !std::isfinite(b.magnitude()))
    return {};
  Bound out;
  Rational m(a.magnitude()), n(b.magnitude());
  if (a.finite() && b.finite()) {
    Rational e(a.error), f(b.error);
    out.error = (m * f + n * e + e * f).round();
  }
  if (!a.real() || !b.real() || square) {
    out.hi = (m * n).round();
    if (square && a.real()) {
      Rational near(std::max({0., a.lo, -a.hi}));
      out.lo = (near * near).round(-1);
    }
  } else {
    Rational corners[] = {
        Rational(a.lo) * Rational(b.lo), Rational(a.lo) * Rational(b.hi),
        Rational(a.hi) * Rational(b.lo), Rational(a.hi) * Rational(b.hi)};
    auto extremes = std::minmax_element(std::begin(corners), std::end(corners));
    out.lo = extremes.first->round(-1);
    out.hi = extremes.second->round();
  }
  return out;
}

// Charge file snapshots to the same live budget as the slot vectors. Reclaim
// idle vectors before refusing a literal, and return its bytes at last use.
std::shared_ptr<uint8_t[]> VectorPool::literal(size_t bytes) {
  while (remaining < bytes && !free.empty()) {
    free.pop_back();
    --allocated;
    remaining += vectorBytes();
  }
  if (remaining < bytes)
    throw std::bad_alloc();
  remaining -= bytes;
  return {new uint8_t[bytes], [this, bytes](uint8_t *data) {
            delete[] data;
            remaining += bytes;
          }};
}

Vector VectorPool::get(bool real) {
  std::unique_ptr<Slots> v;
  if (free.empty()) {
    if (remaining < vectorBytes())
      throw std::bad_alloc();
    remaining -= vectorBytes();
    v = std::make_unique<Slots>();
    ++allocated;
    // Never allocate while returning storage from a shared_ptr destructor.
    if (free.capacity() < allocated)
      free.reserve(2 * allocated);
  } else {
    v = std::move(free.back());
    free.pop_back();
  }
  v->lo.resize(real ? count : 0);
  v->hi.resize(count);
  return Vector(v.release(), [this](Slots *s) { free.emplace_back(s); });
}

#if HEFRA_X86_SIMD
namespace {
#define AVX2 __attribute__((target("avx2")))
// Keep masks in registers even in size-optimized builds.
#define AVX2_INLINE AVX2 inline __attribute__((always_inline))
AVX2_INLINE __m256d load(const double *v, size_t i, double scalar) {
  return v ? _mm256_loadu_pd(v + i) : _mm256_set1_pd(scalar);
}
AVX2_INLINE __m256d negate(__m256d x) { return _mm256_xor_pd(x, _mm256_set1_pd(-0.)); }

// Classify by bits (including signaling NaNs). Reject both extreme normals
// too, so a subsequent one-ULP step cannot cross into subnormals or infinity.
AVX2_INLINE __m256i normal(__m256d x) {
  auto mag = _mm256_and_si256(_mm256_castpd_si256(x), _mm256_set1_epi64x(INT64_MAX));
  return _mm256_and_si256(_mm256_cmpgt_epi64(mag, _mm256_set1_epi64x(0x0010000000000000)),
                          _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7fefffffffffffff), mag));
}
AVX2_INLINE __m256i zero(__m256d x) {
  auto bits = _mm256_slli_epi64(_mm256_castpd_si256(x), 1);
  return _mm256_cmpeq_epi64(bits, _mm256_setzero_si256());
}
AVX2_INLINE __m256i normalOrZero(__m256d x) {
  return _mm256_or_si256(normal(x), zero(x));
}
AVX2_INLINE bool all(__m256i mask) {
  return _mm256_movemask_pd(_mm256_castsi256_pd(mask)) == 15;
}
AVX2_INLINE __m256d step(__m256d x, bool up, __m256i exact) {
  auto bits = _mm256_castpd_si256(x);
  // Incrementing the encoding of a negative number moves it DOWN.
  auto neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), bits);
  auto delta = _mm256_andnot_si256(exact, _mm256_or_si256(neg, _mm256_set1_epi64x(1)));
  return _mm256_castsi256_pd(up ? _mm256_add_epi64(bits, delta) : _mm256_sub_epi64(bits, delta));
}

// Inputs are finite normals or signed zeros. A product rounded to zero
// without a zero factor is underflow: let the scalar loop step it instead.
AVX2_INLINE __m256i validProduct(__m256d x, __m256d y, __m256d z) {
  return _mm256_or_si256(normal(z), _mm256_or_si256(zero(x), zero(y)));
}
AVX2_INLINE bool outward(__m256d x, __m256d y, bool add, bool up, __m256d &result) {
  auto z = add ? _mm256_add_pd(x, y) : _mm256_mul_pd(x, y);
  if (!all(add ? normalOrZero(z) : validProduct(x, y, z)))
    return false;
  // RN with gradual underflow: a zero sum can only be exact cancellation
  // or a sum of zeros. Preserve the hardware result's sign in either case.
  auto exact = _mm256_or_si256(zero(x), zero(y));
  result = step(z, up, add ? _mm256_or_si256(exact, zero(z)) : exact);
  return true;
}

// Stop *before* committing an exceptional group. The original scalar loop
// owns that group, including overflow and witnesses.
AVX2 size_t normalRun(const Bound &a, const Slots *av, const Bound &b, const Slots *bv,
                      Slots &result, bool add, bool subtract, bool square, size_t i,
                      double &minLo, double &maxHi) {
  const size_t start = i;
  const bool ar = a.real(), br = b.real(), real = ar && br;
  auto lows = _mm256_set1_pd(INFINITY), highs = _mm256_set1_pd(-INFINITY);
  for (; i + 4 <= result.hi.size(); i += 4) {
    auto ah = load(av ? av->hi.data() : nullptr, i, a.hi);
    auto bh = load(bv ? bv->hi.data() : nullptr, i, b.hi);
    auto al = ar ? load(av ? av->lo.data() : nullptr, i, a.lo) : ah;
    auto bl = br ? load(bv ? bv->lo.data() : nullptr, i, b.lo) : bh;
    if (!all(_mm256_and_si256(_mm256_and_si256(normalOrZero(al), normalOrZero(ah)),
                              _mm256_and_si256(normalOrZero(bl), normalOrZero(bh)))))
      break;
    __m256d lo, hi;
    if (!real) {
      auto x = ar ? _mm256_max_pd(negate(al), ah) : ah;
      auto y = br ? _mm256_max_pd(negate(bl), bh) : bh;
      if (!outward(x, y, add, true, hi))
        break;
    } else if (add) {
      if (!outward(al, subtract ? negate(bh) : bl, true, false, lo) ||
          !outward(ah, subtract ? negate(bl) : bh, true, true, hi))
        break;
    } else if (square) {
      auto near = _mm256_max_pd(_mm256_setzero_pd(), _mm256_max_pd(al, negate(ah)));
      auto far = _mm256_max_pd(negate(al), ah);
      if (!outward(near, near, false, false, lo) || !outward(far, far, false, true, hi))
        break;
    } else {
      auto p = _mm256_mul_pd(al, bl), q = _mm256_mul_pd(al, bh);
      auto r = _mm256_mul_pd(ah, bl), s = _mm256_mul_pd(ah, bh);
      if (!all(_mm256_and_si256(
              _mm256_and_si256(validProduct(al, bl, p), validProduct(al, bh, q)),
              _mm256_and_si256(validProduct(ah, bl, r), validProduct(ah, bh, s)))))
        break;
      // Every zero is exact; stepping the other corners is monotone and
      // cannot reach zero. MINPD/MAXPD select the second operand on ties,
      // so this tree retains the last equal corner in scalar order.
      lo = _mm256_min_pd(_mm256_min_pd(p, q), _mm256_min_pd(r, s));
      hi = _mm256_max_pd(_mm256_max_pd(p, q), _mm256_max_pd(r, s));
      lo = step(lo, false, zero(lo));
      hi = step(hi, true, zero(hi));
    }
    if (real) {
      _mm256_storeu_pd(result.lo.data() + i, lo);
      lows = _mm256_min_pd(lows, lo);
    }
    _mm256_storeu_pd(result.hi.data() + i, hi);
    highs = _mm256_max_pd(highs, hi);
  }
  if (i == start)
    return i;
  double l[4], h[4];
  _mm256_storeu_pd(l, lows);
  _mm256_storeu_pd(h, highs);
  // Horizontal reduction loses slot order. Only a zero tie can change
  // bits; recover its last sign before merging with earlier runs/tails.
  auto lastZero = [&](const std::vector<double> &xs, double z) {
    if (z == 0.)
      for (size_t j = i; j > start; --j)
        if (xs[j - 1] == 0.)
          return xs[j - 1];
    return z;
  };
  if (real)
    minLo = std::min(lastZero(result.lo, *std::min_element(l, l + 4)), minLo);
  maxHi = std::max(lastZero(result.hi, *std::max_element(h, h + 4)), maxHi);
  return i;
}
#undef AVX2_INLINE
#undef AVX2
} // namespace
#endif

Vector VectorPool::binary(const Bound &a, const Vector &av, const Bound &b,
                          const Vector &bv, Bound &out, bool add, bool subtract,
                          bool square) {
  if ((!av && !bv) || !std::isfinite(a.magnitude()) ||
      !std::isfinite(b.magnitude()))
    return {};
  bool real = a.real() && b.real();
  Vector result = get(real);
  // NumPy minimum/maximum select the second operand on equal signed zeros.
  auto minimum = [](double x, double y) { return x < y ? x : y; };
  auto maximum = [](double x, double y) { return x > y ? x : y; };
  bool overflow = false;
  auto outward = [&](double x, double y, double direction) {
    double z = add ? x + y : x * y;
    if (!std::isfinite(z))
      overflow = true;
    if (x != 0 && y != 0 && (!add || x != -y))
      z = std::nextafter(z, direction);
    if (!std::isfinite(z))
      overflow = true;
    return z;
  };
  double minLo = INFINITY, maxHi = -INFINITY;
#if HEFRA_X86_SIMD
  const bool simd = CpuFeatures::hasAvx2();
#endif
  for (size_t i = 0; i < count && !overflow; ++i) {
#if HEFRA_X86_SIMD
    if (simd && i % 4 == 0 && i + 4 <= count) {
      i = normalRun(a, av.get(), b, bv.get(), *result, add, subtract, square, i, minLo, maxHi);
      if (i == count)
        break;
    }
#endif
    double ah = av ? av->hi[i] : a.hi, bh = bv ? bv->hi[i] : b.hi;
    double al = av && a.real() ? av->lo[i] : a.lo,
           bl = bv && b.real() ? bv->lo[i] : b.lo;
    double lo = INFINITY, hi = -INFINITY;
    if (!real) {
      hi = outward(a.real() ? maximum(-al, ah) : ah,
                   b.real() ? maximum(-bl, bh) : bh, INFINITY);
    } else if (add) {
      lo = outward(al, subtract ? -bh : bl, -INFINITY);
      hi = outward(ah, subtract ? -bl : bh, INFINITY);
    } else if (square) {
      double near = maximum(0., maximum(al, -ah)), far = maximum(-al, ah);
      lo = outward(near, near, -INFINITY);
      hi = outward(far, far, INFINITY);
    } else {
      for (double x : {al, ah})
        for (double y : {bl, bh}) {
          lo = minimum(lo, outward(x, y, -INFINITY));
          hi = maximum(hi, outward(x, y, INFINITY));
        }
    }
    if (real)
      minLo = minimum(minLo, result->lo[i] = lo);
    maxHi = maximum(maxHi, result->hi[i] = hi);
  }
  if (overflow) {
    auto witness = std::move(out.coeff);
    out = {};
    out.coeff = std::move(witness);
    return {};
  }
  auto mixedZero = [](const std::vector<double> &xs, double z) {
    return std::any_of(xs.begin(), xs.end(), [z](double x) {
      return x == 0. && std::signbit(x) != std::signbit(z);
    });
  };
  if ((real && minLo == 0. && out.lo < 0. && mixedZero(result->lo, minLo)) ||
      (maxHi == 0. && out.hi > 0. && mixedZero(result->hi, maxHi)))
    throw AmbiguousZero{};
  if (real)
    out.lo = std::max(out.lo, minLo);
  out.hi = std::min(out.hi, maxHi);
  return result;
}
} // namespace hefra::compiler::stage1
