#pragma once

#include "llvm/ADT/APInt.h"
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hefra::compiler::stage1 {
// Sign and two nonnegative magnitudes. Every operation sizes its result from
// its operands; in particular neither a modulus nor a ratio goes via double.
class Rational {
  llvm::APInt n, d;
  bool negative;
  Rational(llvm::APInt num, llvm::APInt den, bool neg);

public:
  explicit Rational(double x);
  static Rational integer(uint64_t value);
  Rational abs() const { return Rational(n, d, false); }
  Rational operator-() const { return Rational(n, d, !negative); }
  Rational operator+(const Rational &b) const;
  Rational operator-(const Rational &b) const { return *this + (-b); }
  Rational operator*(const Rational &b) const;
  Rational operator/(const Rational &b) const;
  bool operator<(const Rational &b) const;
  bool isInteger() const;
  Rational nearestInteger() const;
  std::string integerString() const;
  // direction = -1 (lower), 0 (nearest, ties to even), +1 (upper).
  double round(int direction = 1) const;
};

struct Bound {
  // NaN is internal only and denotes a complex disk, never a real lower end.
  double lo = NAN, hi = INFINITY, error = INFINITY;
  // All supported deterministic witnesses have only a constant coefficient.
  // The small-ring, nonuniform encoder is dispatched to the exact oracle.
  std::optional<Rational> coeff;
  bool real() const { return !std::isnan(lo); }
  double magnitude() const {
    return real() ? std::max(std::abs(lo), std::abs(hi)) : hi;
  }
  bool finite() const {
    return std::isfinite(magnitude()) && std::isfinite(error);
  }
  void scaleError(const Rational &ratio, double extra = 0.);
};
Bound add(const Bound &a, const Bound &b, bool subtract);
Bound mul(const Bound &a, const Bound &b, bool square);

// NumPy reduction order for equal +0/-0 extrema depends on its host SIMD
// dispatch. An observable ambiguous tie needs the matching host oracle.
struct AmbiguousZero {};

struct Slots {
  // Empty lo denotes a disk; literals have equal endpoints.
  std::vector<double> lo, hi;
};
using Vector = std::shared_ptr<Slots>;
class VectorPool {
  size_t count, allocated = 0;
  uint64_t remaining;
  std::vector<std::unique_ptr<Slots>> free;
  size_t vectorBytes() const { return 2 * sizeof(double) * count + sizeof(Slots); }

public:
  VectorPool(size_t count, uint64_t budget) : count(count), remaining(budget) {}
  std::shared_ptr<uint8_t[]> literal(size_t bytes);
  Vector get(bool real);
  Vector binary(const Bound &a, const Vector &av, const Bound &b,
                const Vector &bv, Bound &out, bool add, bool subtract,
                bool square);
};
} // namespace hefra::compiler::stage1
