#include "Numeric.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/bit.h"
#include <algorithm>
#include <cassert>
#include <limits>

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
  for (size_t i = 0; i < count && !overflow; ++i) {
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
