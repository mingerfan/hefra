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

Vector VectorPool::get(bool real) {
  std::unique_ptr<Slots> v;
  if (free.empty()) {
    if (allocated >= maxBuffers)
      throw std::bad_alloc();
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
AVX2 inline __m256d load(const double *v, size_t i, double scalar) {
  return v ? _mm256_loadu_pd(v + i) : _mm256_set1_pd(scalar);
}
AVX2 inline __m256d negate(__m256d x) { return _mm256_xor_pd(x, _mm256_set1_pd(-0.)); }

// Classify by bits (including signaling NaNs). Reject both extreme normals
// too, so a subsequent one-ULP step cannot cross into subnormals or infinity.
AVX2 inline __m256i normal(__m256d x) {
  auto mag = _mm256_and_si256(_mm256_castpd_si256(x), _mm256_set1_epi64x(INT64_MAX));
  return _mm256_and_si256(_mm256_cmpgt_epi64(mag, _mm256_set1_epi64x(0x0010000000000000)),
                          _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7fefffffffffffff), mag));
}
AVX2 inline bool all(__m256i mask) {
  return _mm256_movemask_pd(_mm256_castsi256_pd(mask)) == 15;
}
AVX2 inline __m256d step(__m256d x, bool up) {
  auto bits = _mm256_castpd_si256(x);
  // Incrementing the encoding of a negative number moves it DOWN.
  auto neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), bits);
  auto delta = _mm256_or_si256(neg, _mm256_set1_epi64x(1));
  return _mm256_castsi256_pd(up ? _mm256_add_epi64(bits, delta) : _mm256_sub_epi64(bits, delta));
}

// Stop *before* committing an exceptional group. The original scalar loop
// owns that group, including signed-zero tie order, overflow and witnesses.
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
    if (!all(_mm256_and_si256(_mm256_and_si256(normal(al), normal(ah)),
                              _mm256_and_si256(normal(bl), normal(bh)))))
      break;
    __m256d lo, hi;
    if (!real) {
      auto x = ar ? _mm256_max_pd(negate(al), ah) : ah;
      auto y = br ? _mm256_max_pd(negate(bl), bh) : bh;
      lo = hi = add ? _mm256_add_pd(x, y) : _mm256_mul_pd(x, y);
    } else if (add) {
      lo = _mm256_add_pd(al, subtract ? negate(bh) : bl);
      hi = _mm256_add_pd(ah, subtract ? negate(bl) : bh);
    } else if (square) {
      auto near = _mm256_max_pd(_mm256_setzero_pd(), _mm256_max_pd(al, negate(ah)));
      auto far = _mm256_max_pd(negate(al), ah);
      lo = _mm256_mul_pd(near, near);
      hi = _mm256_mul_pd(far, far);
    } else {
      auto p = _mm256_mul_pd(al, bl), q = _mm256_mul_pd(al, bh);
      auto r = _mm256_mul_pd(ah, bl), s = _mm256_mul_pd(ah, bh);
      if (!all(_mm256_and_si256(_mm256_and_si256(normal(p), normal(q)),
                                _mm256_and_si256(normal(r), normal(s)))))
        break;
      // nextafter is monotone here: step only the two selected corners.
      lo = _mm256_min_pd(_mm256_min_pd(p, q), _mm256_min_pd(r, s));
      hi = _mm256_max_pd(_mm256_max_pd(p, q), _mm256_max_pd(r, s));
    }
    if (!all(_mm256_and_si256(normal(lo), normal(hi))))
      break;
    if (real) {
      lo = step(lo, false);
      _mm256_storeu_pd(result.lo.data() + i, lo);
      lows = _mm256_min_pd(lows, lo);
    }
    hi = step(hi, true);
    _mm256_storeu_pd(result.hi.data() + i, hi);
    highs = _mm256_max_pd(highs, hi);
  }
  if (i == start)
    return i;
  double l[4], h[4];
  _mm256_storeu_pd(l, lows);
  _mm256_storeu_pd(h, highs);
  minLo = std::min(minLo, *std::min_element(l, l + 4));
  maxHi = std::max(maxHi, *std::max_element(h, h + 4));
  return i;
}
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
