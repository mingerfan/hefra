// Read-only Gate 1A. The registered contract verifier runs before this phase;
// authorization of declarations, recipes and KS plans stays in the adapter.
#include "Numeric.h"
#include "hefra/Compiler/Stage1.h"
#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

using namespace mlir;
namespace hefra::compiler {
namespace {
using namespace stage1;
namespace json = llvm::json;
namespace endian = llvm::support::endian;

// Match Python's .17g, independent of the process locale and the sign of zero.
std::string domainNumber(double x) {
  char text[32]; // 17 significant digits, sign, decimal point and exponent.
  auto end = std::to_chars(text, text + sizeof(text), x == 0. ? 0. : x,
                           std::chars_format::general, 17);
  return {text, end.ptr};
}

[[noreturn]] void unsupported() {
  throw BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                             "Stage 1 analysis requires the Python oracle");
}
void check(bool ok, const Twine &message) {
  if (!ok)
    throw BatchResult::failure(HEFRA_COMPILER_DIAGNOSTIC, message.str());
}
void valid(bool ok) {
  if (!ok)
    throw BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT,
                               "invalid Stage 1 analysis control");
}
const json::Array &array(const json::Object &obj, StringRef key) {
  const auto *a = obj.getArray(key);
  valid(a != nullptr);
  return *a;
}
double number(const json::Value &v) {
  auto bits = v.getAsUINT64();
  valid(bits.has_value());
  double x = llvm::bit_cast<double>(*bits);
  valid(std::isfinite(x));
  return x;
}
struct Profile {
  double bottom, tol, minBits, drift, enc, ks, rescale, maxError;
  explicit Profile(const json::Array &a) {
    valid(a.size() == 8);
    bottom = number(a[0]);
    tol = number(a[1]);
    minBits = number(a[2]);
    drift = number(a[3]);
    enc = number(a[4]);
    ks = number(a[5]);
    rescale = number(a[6]);
    maxError = number(a[7]);
    valid(bottom > 0 && tol >= 0 && tol < 1 && minBits >= 0 && drift >= 0 &&
          enc >= 0 && ks >= 0 && rescale >= 0 && maxError >= 0);
  }
};
struct Level {
  Rational modulus{1.}, divisor{1.};
  bool tail = false;
};
struct Port {
  unsigned level = 0, ncomp = 0;
  double scale = 0;
  StringRef key;
  size_t count = 0;
};
struct Site {
  StringRef symbol;
  double limit;
  bool project;
};
struct Literal {
  const uint8_t *data = nullptr;
  std::shared_ptr<uint8_t[]> snapshot; // only for file inputs
  double at(size_t i) const {
    return llvm::bit_cast<double>(endian::read64le(data + i * 8));
  }
};
struct ValueState {
  Port port;
  size_t uses = 0;
  Literal literal;
  Bound bound;
  Vector slots;
};
struct Anchor {
  double lo, hi, epsilon;
  bool relu;
  StringRef description;
  Value in, out;
  const Bound *captured = nullptr;
};

struct Partition {
  Value input;
  size_t pieces;
  const json::Array *splits;
};
using Refinements = llvm::DenseMap<Value, SmallVector<Partition, 1>>;

// Ideal real endpoints only. FE_TONEAREST, gradual underflow and disabled
// contraction are the same prerequisites as for the ordinary numeric walk.
struct Interval {
  double lo, hi;
  static Interval outward(double rounded, double residual) {
    return {residual < 0 ? std::nextafter(rounded, -INFINITY) : rounded,
            residual > 0 ? std::nextafter(rounded, INFINITY) : rounded};
  }
  static Interval sum(double a, double b) {
    if (std::abs(a) < std::abs(b))
      std::swap(a, b);
    double s = a + b;
    if (!std::isfinite(s))
      return {s, s};
    // FastTwoSum gives the exact residual, including subnormal sums.
    return outward(s == 0. ? 0. : s, b - (s - a));
  }
  static Interval product(double a, double b) {
    if (a == 0. || b == 0.)
      return {0., 0.};
    double p = a * b;
    if (!std::isfinite(p))
      return {p, p};
    // At most 106 significant product bits. Below this cutoff even a
    // nonzero FMA residual can round to zero. Use Numeric's exact path.
    if (std::abs(p) < 0x1p-968) {
      auto exact = Rational(a) * Rational(b);
      return {exact.round(-1), exact.round()};
    }
    return outward(p, std::fma(a, b, -p));
  }
  Interval times(Interval b) const {
    // Start at exact +0 when it belongs to the product. This also handles
    // ties with a negative subnormal rounded upward to -0.
    bool zero = (lo <= 0. && hi >= 0.) || (b.lo <= 0. && b.hi >= 0.);
    Interval result = zero ? Interval{0., 0.} : Interval{INFINITY, -INFINITY};
    for (double x : {lo, hi})
      for (double y : {b.lo, b.hi}) {
        auto p = product(x, y);
        result.lo = std::min(result.lo, p.lo);
        result.hi = std::max(result.hi, p.hi);
      }
    return result;
  }
};

// Translate each verified cone once. Neither MLIR handles, slot vectors nor
// coefficient witnesses participate in the per-piece loop.
struct Step {
  enum Kind { Add, Sub, Zero, Neg, Mul, Square } kind;
  size_t dst, lhs, rhs;
  Interval eval(Interval a, Interval b) const {
    switch (kind) {
    case Add:
      return {Interval::sum(a.lo, b.lo).lo, Interval::sum(a.hi, b.hi).hi};
    case Sub:
      return {Interval::sum(a.lo, -b.hi).lo, Interval::sum(a.hi, -b.lo).hi};
    case Zero:
      return {0., 0.};
    case Neg:
      return {-a.hi, -a.lo};
    case Mul:
      return a.times(b);
    case Square: {
      double near = std::max({0., a.lo, -a.hi});
      double far = std::max(-a.lo, a.hi);
      return {Interval::product(near, near).lo, Interval::product(far, far).hi};
    }
    }
    llvm_unreachable("unclassified range transfer");
  }
};

// Only independent immutable byte spans run in the pool. The graph and the
// diagnostics stay on this thread, in SSA order, even on malformed input.
using Digest = std::array<uint8_t, 32>;
void hashInputs(llvm::ArrayRef<HefraCompilerBufferV1> sources,
                std::vector<Digest> &hashes, CompileLimits limits) {
  if (sources.empty())
    return;
  limits.jobs = std::min<size_t>(limits.jobs, sources.size());
  size_t total = 0;
  for (const auto &s : sources)
    if (s.kind == HEFRA_COMPILER_BYTES)
      total += s.size;
  auto pool = total >= (1u << 20) ? makeThreadPool(limits) : nullptr;
  std::atomic<size_t> next{0};
  auto worker = [&] {
    for (;;) {
      size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= sources.size())
        return;
      const auto &s = sources[i];
      if (s.kind == HEFRA_COMPILER_BYTES)
        hashes[i] = llvm::SHA256::hash(
            {static_cast<const uint8_t *>(s.data), size_t(s.size)});
    }
  };
  if (!pool)
    return worker();
  for (unsigned i = 0; i < limits.jobs; ++i)
    pool->async(worker);
  pool->wait();
}

class Analysis {
  const BatchInput &input;
  const json::Object &control;
  Profile profile;
  Block *block = nullptr;
  size_t n = 0;
  bool hasP = false, hardOnly = false, trackChanges = false,
       hasRawTable = false;
  std::vector<Level> levels;
  std::vector<Site> sites;
  std::vector<Anchor> anchors;
  llvm::DenseMap<Value, SmallVector<Anchor *, 1>> entries;
  llvm::DenseMap<Value, Anchor *> exits;
  std::vector<Digest> hashes;
  llvm::StringMap<unsigned> byName;
  std::vector<bool> changed;
  llvm::DenseMap<Type, Port> ports;
  llvm::DenseMap<Value, size_t> ids;
  // Pool outlives all references in states; no Value survives this invocation.
  std::unique_ptr<VectorPool> pool;
  std::vector<ValueState> states;
  std::string diagnostic;

  void catalog(ModuleOp module) {
    auto context =
        module->getAttrOfType<fhe::CryptoContextAttr>("fhe.crypto_context");
    check(bool(context), "Gate 1A requires the planned module context");
    auto spec = context.getSpec();
    auto ring = spec.getAs<DictionaryAttr>("ring");
    auto degree = ring ? ring.getAs<IntegerAttr>("N") : IntegerAttr{};
    auto basis = spec.getAs<ArrayAttr>("basis_at_level");
    auto aux = spec.getAs<ArrayAttr>("ordered_P");
    valid(degree && basis && !basis.empty() && aux);
    int64_t size = degree.getInt();
    if (size < 2 || size > INT32_MAX || (size & (size - 1)))
      unsupported();
    n = size;
    hasP = !aux.empty();
    ArrayAttr prev;
    for (auto attr : basis) {
      auto current = dyn_cast<ArrayAttr>(attr);
      valid(current && !current.empty());
      Level l;
      for (auto p : current) {
        auto value = dyn_cast<IntegerAttr>(p);
        valid(value && value.getInt() > 1);
        auto prime = Rational::integer(value.getInt());
        l.modulus = l.modulus * prime;
        if (prev && !llvm::is_contained(prev, p))
          l.divisor = l.divisor * prime;
      }
      if (prev) {
        for (auto p : prev)
          if (!llvm::is_contained(current, p))
            l.divisor =
                l.divisor / Rational::integer(cast<IntegerAttr>(p).getInt());
        l.tail = current.size() == prev.size() + 1 &&
                 current.getValue().drop_back() == prev.getValue();
      }
      levels.push_back(std::move(l));
      prev = current;
    }
  }

  void parseControl() {
    valid(control.size() == (control.get("ranges") ? 8 : 7) &&
          control.getBoolean("hard").has_value());
    hardOnly = *control.getBoolean("hard");
    auto *raw = control.get("raw");
    valid(raw != nullptr);
    hasRawTable = !raw->getAsNull().has_value();
    const json::Array empty;
    const auto &names = hasRawTable ? array(control, "raw") : empty;
    valid(names.size() == input.inputs.size());
    hashes.resize(names.size());
    for (auto [i, name] : llvm::enumerate(names)) {
      const auto &b = input.inputs[i];
      valid(name.getAsString().has_value() &&
            (b.kind == HEFRA_COMPILER_BYTES || b.kind == HEFRA_COMPILER_READ_FD) &&
            byName.try_emplace(*name.getAsString(), i).second);
    }
    for (auto &item : array(control, "sites")) {
      auto *a = item.getAsArray();
      valid(a && a->size() == 3 && (*a)[0].getAsString() &&
            (*a)[2].getAsBoolean());
      sites.push_back(
          {*(*a)[0].getAsString(), number((*a)[1]), *(*a)[2].getAsBoolean()});
    }
    for (auto &item : array(control, "anchors")) {
      auto *a = item.getAsArray();
      valid(a && a->size() == 5 && (*a)[3].getAsBoolean() &&
            (*a)[4].getAsString());
      anchors.push_back({number((*a)[0]),
                         number((*a)[1]),
                         number((*a)[2]),
                         *(*a)[3].getAsBoolean(),
                         *(*a)[4].getAsString(),
                         {},
                         {}});
    }
    auto *changes = control.get("changes");
    valid(changes != nullptr);
    trackChanges = !changes->getAsNull().has_value();
    if (trackChanges) {
      for (const auto &v : array(control, "changes")) {
        valid(v.getAsBoolean().has_value());
        changed.push_back(*v.getAsBoolean());
      }
    }
  }

  Port port(Type t) {
    auto it = ports.find(t);
    if (it != ports.end())
      return it->second;
    Port p;
    if (auto tensor = dyn_cast<RankedTensorType>(t)) {
      check(tensor.getRank() == 1 && tensor.getDimSize(0) > 0 &&
                size_t(tensor.getDimSize(0)) <= n / 2 &&
                tensor.getElementType().isF64(),
            "expected compact real slot tensor fitting N/2");
      p.count = tensor.getDimSize(0);
    } else {
      constexpr auto message =
          "expected a planned CKKS type with level in the context";
      auto read = [&](auto ty) {
        auto l = ty.getLevel();
        check(ty.getCtx().getValue() == "ctx0" && l && *l >= 0 &&
                  size_t(*l) < levels.size(),
              message);
        p.level = *l;
        auto s = ty.getScale();
        if (s)
          p.scale = s.getValueAsDouble();
        check(p.scale > 0 && std::isfinite(p.scale),
              "scale must be a positive finite binary64");
      };
      if (auto ct = dyn_cast<fhe::CtType>(t)) {
        read(ct);
        p.key = ct.getKeyset().getValue();
        p.ncomp = ct.getNcomp();
      } else if (auto pt = dyn_cast<fhe::PtType>(t))
        read(pt);
      else
        check(false, message);
    }
    ports.try_emplace(t, p);
    return p;
  }
  ValueState &state(Value v) {
    auto it = ids.find(v);
    check(it != ids.end(), "invalid function-local FHE SSA");
    return states[it->second];
  }
  void define(Value v) {
    ids.try_emplace(v, states.size());
    auto &s = states.emplace_back();
    s.port = port(v.getType());
  }
  Literal literal(fhe::ConstRawOp op) {
    auto it = byName.find(op.getRawId());
    if (it == byName.end())
      return {};
    const auto &s = input.inputs[it->second];
    constexpr auto mismatch = "constant content mismatch";
    size_t size = 8 * state(op.getResult()).port.count;
    check(s.size == size, mismatch);
    Literal value{static_cast<const uint8_t *>(s.data), {}};
    if (s.kind == HEFRA_COMPILER_READ_FD) {
      // The driver checked offset + size for overflow. Never seek or close
      // the borrowed fd. Hash and decode the very same private snapshot.
      struct stat st;
      check(!fstat(s.fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
                s.offset + size <= uint64_t(st.st_size),
            mismatch);
      value.snapshot = pool->literal(size);
      value.data = value.snapshot.get();
      for (size_t pos = 0; pos < size;) {
        auto count = pread(s.fd, value.snapshot.get() + pos, size - pos,
                           s.offset + pos);
        if (count < 0 && errno == EINTR)
          continue;
        check(count > 0, mismatch);
        pos += count;
      }
    }
    // Structural-only requests read just the unit in a candidate drift
    // exemption. Inline bytes in a full walk were hashed by the worker pool.
    auto &sha = hashes[it->second];
    if (hardOnly || value.snapshot)
      sha = llvm::SHA256::hash({value.data, size});
    check(llvm::toHex(sha, true) == op.getSha256(), mismatch);
    return value;
  }
  bool steady(const Port &p) const {
    return std::abs(std::log2(p.scale) - std::log2(profile.bottom)) <=
           profile.drift;
  }
  void requireSteady(const Port &p) const {
    if (!steady(p))
      check(
          false,
          Twine(
              "UNSAT: post-rescale steady scale outside drift band at level ") +
              Twine(p.level));
  }
  bool closedPair(fhe::RescaleNextOp first) {
    if (!hasRawTable)
      return false;
    auto mid = first.getResult();
    if (!mid.hasOneUse())
      return false;
    auto second = dyn_cast<fhe::RescaleNextOp>(*mid.user_begin());
    if (!second || second.getIn() != mid)
      return false;
    auto lift = first.getIn();
    auto &p = state(lift).port;
    unsigned level = p.level;
    if (level < 2 || state(mid).port.level != level - 1 ||
        port(second.getResult().getType()).level != level - 2 ||
        !levels[level].tail || !levels[level - 1].tail || !lift.hasOneUse() ||
        p.ncomp != 2)
      return false;
    auto times = lift.getDefiningOp<fhe::MulPlainOp>();
    if (!times)
      return false;
    Value rel = times->getOperand(0);
    auto relin = rel.getDefiningOp<fhe::RelinOp>();
    auto unit = times->getOperand(1).getDefiningOp<fhe::EncodeOp>();
    if (!relin || !unit || !rel.hasOneUse() || state(rel).port.ncomp != 2)
      return false;
    auto prod = relin.getIn();
    if (!prod.hasOneUse() || state(prod).port.ncomp != 3 ||
        !isa_and_present<fhe::SquareOp, fhe::MulOp>(prod.getDefiningOp()))
      return false;
    for (Value v : prod.getDefiningOp()->getOperands()) {
      auto &x = state(v).port;
      if (x.ncomp != 2 || x.key != p.key)
        return false;
      requireSteady(x);
    }
    auto raw = unit->getOperand(0).getDefiningOp<fhe::ConstRawOp>();
    if (!raw || state(raw.getResult()).port.count != n / 2)
      return false;
    auto s = literal(raw);
    if (!s.data)
      return false;
    for (size_t i = 0; i < n / 2; ++i)
      if (endian::read64le(s.data + 8 * i) != 0x3ff0000000000000ULL)
        return false;
    return true;
  }

  void recordAnchor(Operation &op, bool entry) {
    auto attr = op.getAttr(entry ? "hefra.recipe_entry" : "hefra.recipe_exit");
    if (!attr)
      return;
    auto id = dyn_cast<IntegerAttr>(attr);
    constexpr auto message = "lost, duplicated or invalid nonlinear anchor";
    check(id && !isa<BoolAttr>(attr) && id.getValue().isSignedIntN(64) &&
              id.getInt() >= 0 && size_t(id.getInt()) < anchors.size() &&
              isa<fhe::AddPlainOp>(op),
          message);
    auto &a = anchors[id.getInt()];
    check(!(entry ? a.in : a.out), message);
    check(entry || a.in, "nonlinear anchor exit precedes entry");
    if (entry)
      a.in = op.getOperand(0);
    else
      a.out = op.getResult(0);
  }

  void hardGate() {
    auto *ret = &block->back();
    check(isa<func::ReturnOp>(ret) && ret->getNumOperands(),
          "expected static Stage 1 returns");
    for (auto arg : block->getArguments())
      define(arg);
    unsigned callIndex = 0;
    for (auto &op : block->without_terminator()) {
      if (isa<fhe::CustomCallOp>(op))
        unsupported();
      if (!isa<fhe::AddOp, fhe::SubOp, fhe::NegOp, fhe::SquareOp, fhe::MulOp,
               fhe::MulPlainOp, fhe::AddPlainOp, fhe::SubPlainOp,
               fhe::ModDropOp, fhe::RescaleNextOp, fhe::RelinOp, fhe::RotateOp,
               fhe::ConjugateOp, fhe::EncodeOp, fhe::ConstRawOp,
               fhe::ReinterpretScaleOp, func::CallOp>(op) ||
          op.getNumRegions())
        check(false, Twine("Gate 1A: unsupported operation ") +
                         op.getName().getStringRef());
      check(op.getNumResults() == 1, "bootstrap planned signature mismatch");
      for (Value v : op.getOperands())
        ++state(v).uses;
      define(op.getResult(0));
      const auto &out = states.back().port;
      if (isa<fhe::EncodeOp>(op)) {
        check(std::log2(out.scale) >= profile.minBits,
              "UNSAT: encode scale below b_min");
      } else if (auto rs = dyn_cast<fhe::RescaleNextOp>(op)) {
        if (!steady(out) && !closedPair(rs))
          requireSteady(out);
      } else if (isa<fhe::ReinterpretScaleOp>(op)) {
        double src = state(op.getOperand(0)).port.scale;
        check(src < out.scale && !(Rational(profile.tol) * Rational(out.scale) <
                                   Rational(out.scale) - Rational(src)),
              "reinterpret_scale must raise the smaller scale within rel_tol");
      } else if (isa<fhe::RelinOp, fhe::RotateOp, fhe::ConjugateOp>(op)) {
        check(hasP, "key switching requires a nonempty auxiliary basis P");
      } else if (auto call = dyn_cast<func::CallOp>(op)) {
        check(!sites.empty() && op.getAttrs().size() == 1,
              "unexpected Stage 1 func.call");
        check(callIndex < sites.size() &&
                  sites[callIndex++].symbol == call.getCallee() &&
                  op.getNumOperands() == 1,
              "bootstrap site order or use mismatch");
        requireSteady(out);
      }
    }
    check(callIndex == sites.size(), "bootstrap site order or use mismatch");
    for (Value v : ret->getOperands()) {
      auto &s = state(v);
      ++s.uses;
      check(!s.port.count, "Stage 1 must return CKKS values");
    }
    for (auto &op : *block) {
      recordAnchor(op, true);
      recordAnchor(op, false);
    }
    for (auto &a : anchors) {
      check(a.in && a.out, "dangling nonlinear anchor after rewriting");
      entries[a.in].push_back(&a);
      check(exits.try_emplace(a.out, &a).second,
            "conflicting nonlinear exit anchor");
    }
  }

  std::string name(Value v) const {
    std::string text;
    llvm::raw_string_ostream os(text);
    AsmState names(block->getParentOp()->getParentOp());
    v.printAsOperand(os, names);
    return text;
  }
  Value firstUnbounded(Value input) {
    // IDs follow argument and definition order. The earliest value reached
    // cannot itself have an unbounded operand: that would precede it.
    Value first = input;
    SmallVector<Value> work{input};
    llvm::DenseSet<Value> seen;
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (ids.lookup(v) < ids.lookup(first))
        first = v;
      if (auto *op = v.getDefiningOp())
        for (Value operand : op->getOperands())
          if (!std::isfinite(state(operand).bound.magnitude()))
            work.push_back(operand);
    }
    return first;
  }
  std::string bootstrapDomainError(size_t index, Value input) {
    const auto &b = state(input).bound;
    std::string message = "UNSAT: bootstrap input outside reference domain at site " +
                          std::to_string(index) + ", input " + name(input) + ": ";
    std::string limit = ". Required max_abs <= " + domainNumber(sites[index].limit) +
                        " (max_abs_input). ";
    if (std::isfinite(b.magnitude())) {
      if (b.real())
        message += "interval=[" + domainNumber(b.lo) + ", " + domainNumber(b.hi) + "], ";
      return message + "max_abs=" + domainNumber(b.magnitude()) + limit +
             "A conservative upper bound above the limit does not prove an actual input is out of domain.";
    }
    Value root = firstUnbounded(input);
    message += "max_abs=unknown/unbounded" + limit +
               "First loss of a finite bound at " + name(root);
    auto *op = root.getDefiningOp();
    if (!op)
      return message + " (block argument): input bound undeclared or unbounded.";
    message += " (" + op->getName().getStringRef().str() + "): ";
    if (isa<fhe::ConstRawOp>(op))
      return message + "no inline data (path=, external or missing source).";
    return message + "floating-point overflow during interval propagation.";
  }
  void note(Value v, StringRef reason) {
    if (diagnostic.empty())
      diagnostic = name(v) + ": " + reason.str();
  }
  void capacity(Value v, const Bound &b) {
    auto &p = state(v).port;
    auto &q = levels[p.level].modulus;
    if (b.coeff && !(Rational(2.) * b.coeff->abs() < q))
      check(false, Twine("Unsafe (Proven Broken) at ") + name(v) +
                       ": exact coefficient exceeds centered modulus capacity");
    if (!b.finite() ||
        !(Rational(2.) * (Rational(b.magnitude()) + Rational(b.error)) *
              Rational(p.scale) <
          q))
      note(v, "coefficient capacity cannot be proven");
  }
  void capture(Value v, const Bound &b) {
    auto it = entries.find(v);
    if (it == entries.end())
      return;
    for (auto *a : it->second) {
      if (!(b.real() && a->lo <= b.lo && b.lo <= b.hi && b.hi <= a->hi))
        check(false, Twine("nonlinear domain violation at ") + name(v) + ": " +
                         a->description);
      a->captured = &b;
    }
  }
  Bound recipeExit(Anchor &a, const Bound &y) {
    check(a.captured, "nonlinear anchor must start before its exit");
    Bound result;
    Rational eps(a.epsilon);
    if (y.real() && std::isfinite(y.magnitude())) {
      result.lo = (Rational(y.lo) - eps).round(-1);
      result.hi = (Rational(y.hi) + eps).round();
    }
    if (a.relu) {
      double lo = std::max(0., a.captured->lo),
             hi = std::max(0., a.captured->hi);
      result.lo = result.real() ? std::max(result.lo, lo) : lo;
      result.hi = std::min(result.hi, hi);
      check(
          result.lo <= result.hi,
          "nonlinear approximation record contradicts audited function range");
    }
    if (std::isfinite(y.error))
      result.error = (Rational(y.error) + eps).round();
    a.captured = nullptr;
    return result;
  }

  void encode(ValueState &out, const ValueState &src) {
    auto &y = out.bound;
    y = src.bound;
    size_t count = src.port.count;
    if (count < n / 2 && y.real()) {
      y.lo = std::min(y.lo, 0.);
      y.hi = std::max(y.hi, 0.);
    }
    double extra =
        std::max(profile.enc,
                 (Rational::integer(n / 2) / Rational(out.port.scale)).round());
    if (src.literal.data) {
      if (y.real() && y.lo == y.hi) {
        Rational product = Rational(y.lo) * Rational(out.port.scale);
        y.coeff = product.nearestInteger();
        if (product.isInteger())
          extra = profile.enc;
      } else if (n <= 64)
        unsupported();
      if (out.uses && (count < n / 2 || src.bound.lo != src.bound.hi)) {
        auto &v = out.slots = pool->get(true);
        for (size_t i = 0; i < n / 2; ++i)
          v->lo[i] = v->hi[i] = i < count ? src.literal.at(i) : 0.;
      }
    }
    y.scaleError(Rational(1.), extra);
  }

  Refinements partitions() {
    Refinements groups;
    std::vector<Value> values(states.size());
    for (auto &it : ids)
      values[it.second] = it.first;
    size_t remaining = 524288;
    for (const auto &row : array(control, "ranges")) {
      auto *a = row.getAsArray();
      valid(a && a->size() == 4);
      auto out = (*a)[0].getAsInteger(), in = (*a)[1].getAsInteger();
      auto k = (*a)[2].getAsUINT64();
      auto *points = (*a)[3].getAsArray();
      valid(out && in && k && points);
      valid((*k >= 2 && *k <= 262144 && points->empty()) ||
            (!*k && points->size() >= 2 && points->size() <= 262145));
      size_t count = *k ? *k : points->size() - 1;
      valid(count <= remaining);
      remaining -= count;
      double prev = -INFINITY;
      for (const auto &point : *points) {
        double p = number(point);
        valid(prev < p);
        prev = p;
      }
      // A stale, foreign or reversed cut cannot change a bound.
      if (*in < 0 || *out <= *in || size_t(*out) >= values.size() ||
          !states[*in].port.ncomp || !states[*out].port.ncomp)
        continue;
      Value v = values[*out];
      if (!exits.count(v))
        groups[v].push_back({values[*in], count, *k ? nullptr : points});
    }
    // Reuse the existing exit lookup. A real recipe exit always takes
    // precedence; nullptr denotes a range-only edge.
    for (auto &it : groups)
      exits.try_emplace(it.first, nullptr);
    return groups;
  }

  std::optional<Interval> envelope(Value output, const Partition &hint) {
    const auto &x = state(hint.input).bound;
    if (!x.real() || !std::isfinite(x.magnitude()) || x.lo > x.hi)
      return {};
    auto *points = hint.splits;
    if (points && (number((*points)[0]) > x.lo ||
                   number((*points)[hint.pieces]) < x.hi))
      return {};

    SmallVector<Value> pending{output}, cone;
    llvm::DenseSet<Value> seen;
    while (!pending.empty()) {
      Value v = pending.pop_back_val();
      if (!seen.insert(v).second || v == hint.input)
        continue;
      Operation *op = v.getDefiningOp();
      if (!op || op->hasAttr("hefra.recipe_entry") || op->hasAttr("hefra.recipe_exit"))
        return {};
      cone.push_back(v);
      for (Value operand : op->getOperands())
        pending.push_back(operand);
    }
    if (!seen.count(hint.input))
      return {};
    llvm::sort(cone, [&](Value a, Value b) { return ids.lookup(a) < ids.lookup(b); });
    llvm::DenseMap<Value, size_t> pos;
    pos[hint.input] = 0;
    SmallVector<Interval> vals(1);
    SmallVector<Step> steps;
    for (Value v : cone) {
      auto *op = v.getDefiningOp();
      if (isa<fhe::ConstRawOp, fhe::EncodeOp>(op)) {
        // The ordinary transfer authenticated the literal and included
        // compact padding at encode. Never read the source a second time.
        const auto &c = state(v).bound;
        if (!c.real() || !std::isfinite(c.magnitude()))
          return {};
        pos[v] = vals.size();
        vals.push_back({c.lo, c.hi});
        continue;
      }
      if (isa<fhe::ModDropOp, fhe::RelinOp, fhe::RescaleNextOp,
              fhe::ReinterpretScaleOp>(op)) {
        pos[v] = pos.lookup(op->getOperand(0));
        continue;
      }
      Step::Kind kind;
      if (isa<fhe::AddOp, fhe::AddPlainOp>(op))
        kind = Step::Add;
      else if (isa<fhe::SubOp, fhe::SubPlainOp>(op))
        kind = op->getOperand(0) == op->getOperand(1) ? Step::Zero : Step::Sub;
      else if (isa<fhe::SquareOp>(op))
        kind = Step::Square;
      else if (isa<fhe::MulOp, fhe::MulPlainOp>(op))
        kind = Step::Mul;
      else if (isa<fhe::NegOp>(op))
        kind = Step::Neg;
      else
        return {};
      pos[v] = vals.size();
      steps.push_back({kind, vals.size(), pos.lookup(op->getOperand(0)),
                       pos.lookup(op->getOperand(op->getNumOperands() - 1))});
      vals.emplace_back();
    }
    size_t result = pos.lookup(output);
    Interval hull{INFINITY, -INFINITY};
    double prev = points ? number((*points)[0]) : x.lo;
    for (size_t i = 1; i <= hint.pieces; ++i) {
      double next = x.hi;
      if (points)
        next = number((*points)[i]);
      else if (i < hint.pieces) {
        double t = double(i) / double(hint.pieces);
        double p = x.lo < 0. && x.hi > 0. ? x.lo * (1. - t) + x.hi * t
                                          : x.lo + (x.hi - x.lo) * t;
        next = std::max(prev, std::min(x.hi, p));
      }
      vals[0] = {std::max(x.lo, prev), std::min(x.hi, next)};
      prev = next;
      if (vals[0].lo > vals[0].hi)
        continue;
      for (const auto &s : steps) {
        Interval z = s.eval(vals[s.lhs], vals[s.rhs]);
        if (!std::isfinite(z.lo) || !std::isfinite(z.hi))
          return {};
        vals[s.dst] = z;
      }
      hull.lo = std::min(hull.lo, vals[result].lo);
      hull.hi = std::max(hull.hi, vals[result].hi);
    }
    return hull;
  }

  void tighten(Value v, ValueState &out, const Partition &hint) {
    auto &y = out.bound;
    if (!y.real())
      return;
    auto ref = envelope(v, hint);
    if (!ref)
      return;
    double lo = std::max(y.lo, ref->lo), hi = std::min(y.hi, ref->hi);
    if (lo > hi || (lo == y.lo && hi == y.hi))
      return;
    if (auto &sb = out.slots) {
      // A management operation can share a live sibling's vector.
      auto clipped = pool->get(true);
      for (size_t i = 0; i < n / 2; ++i) {
        clipped->lo[i] = std::max(sb->lo[i], lo);
        clipped->hi[i] = std::min(sb->hi[i], hi);
        if (clipped->lo[i] > clipped->hi[i])
          return;
      }
      sb = std::move(clipped);
    }
    y.lo = lo;
    y.hi = hi;
  }

  void walk(const Refinements *ranges = nullptr) {
    const auto &args = array(control, "args");
    valid(args.size() == block->getNumArguments());
    for (auto [i, v] : llvm::enumerate(block->getArguments())) {
      auto *a = args[i].getAsArray();
      valid(a && a->size() == 3);
      auto &s = state(v);
      if (!(*a)[0].getAsNull())
        s.bound.lo = number((*a)[0]);
      s.bound.hi = number((*a)[1]);
      s.bound.error = number((*a)[2]);
      if (!s.port.count)
        capacity(v, s.bound);
      capture(v, s.bound);
    }
    size_t callIndex = 0, switchIndex = 0;
    for (auto &op : block->without_terminator()) {
      Value v = op.getResult(0);
      auto &out = state(v);
      auto &y = out.bound;
      if (auto raw = dyn_cast<fhe::ConstRawOp>(op)) {
        if (auto s = literal(raw); s.data) {
          double lo = INFINITY, hi = -INFINITY;
          for (size_t i = 0; i < out.port.count; ++i) {
            double z = s.at(i);
            check(std::isfinite(z), "nonfinite inline raw value");
            if (z <= lo)
              lo = z;
            if (z >= hi)
              hi = z;
          }
          if (lo == 0. || hi == 0.) {
            double extreme = lo == 0. ? lo : hi;
            for (size_t i = 0; i < out.port.count; ++i)
              if (s.at(i) == 0. &&
                  std::signbit(s.at(i)) != std::signbit(extreme))
                unsupported();
          }
          y = {lo, hi, 0., {}};
          if (out.uses)
            out.literal = std::move(s);
        }
        continue;
      }
      auto &src = state(op.getOperand(0));
      auto &x = src.bound;
      auto &sb = out.slots;
      if (isa<fhe::EncodeOp>(op))
        encode(out, src);
      else if (isa<fhe::AddOp, fhe::AddPlainOp, fhe::SubOp, fhe::SubPlainOp>(
                   op)) {
        bool sub = isa<fhe::SubOp, fhe::SubPlainOp>(op);
        if (sub && op.getOperand(0) == op.getOperand(1))
          y = {0., 0., 0., Rational(0.)};
        else {
          auto &b = state(op.getOperand(1));
          y = add(x, b.bound, sub);
          sb =
              pool->binary(x, src.slots, b.bound, b.slots, y, true, sub, false);
        }
      } else if (isa<fhe::MulOp, fhe::MulPlainOp, fhe::SquareOp>(op)) {
        bool square = isa<fhe::SquareOp>(op);
        auto &b = square ? src : state(op.getOperand(1));
        y = mul(x, b.bound, square);
        y.scaleError(Rational(src.port.scale) * Rational(b.port.scale) /
                     Rational(out.port.scale));
        sb = pool->binary(x, src.slots, b.bound, b.slots, y, false, false,
                          square);
      } else {
        y = x;
        sb = src.slots;
        if (isa<fhe::NegOp>(op)) {
          if (x.real()) {
            y.lo = -x.hi;
            y.hi = -x.lo;
          }
          if (x.coeff)
            y.coeff = -*x.coeff;
          if (sb && x.real()) {
            sb = pool->get(true);
            for (size_t i = 0; i < n / 2; ++i) {
              sb->lo[i] = -src.slots->hi[i];
              sb->hi[i] = -src.slots->lo[i];
            }
          }
        } else if (isa<fhe::ReinterpretScaleOp>(op)) {
          y.scaleError(Rational(src.port.scale) / Rational(out.port.scale));
        } else if (isa<fhe::RotateOp, fhe::ConjugateOp, fhe::RelinOp>(op)) {
          bool primitive = true;
          if (auto rot = dyn_cast<fhe::RotateOp>(op)) {
            size_t step = uint64_t(rot.getStepAttr().getInt()) & (n / 2 - 1);
            primitive = step != 0;
            if (sb && step) {
              sb = pool->get(x.real());
              for (size_t i = 0; i < n / 2; ++i) {
                size_t j = (i + step) & (n / 2 - 1);
                if (x.real())
                  sb->lo[i] = src.slots->lo[j];
                sb->hi[i] = src.slots->hi[j];
              }
            }
          }
          bool variable = false;
          if (primitive && trackChanges) {
            check(switchIndex < changed.size(),
                  "Gate 1A: KeySwitch plan or source SSA changed");
            variable = changed[switchIndex++];
          }
          if (variable) {
            y.error = INFINITY;
            note(v, "variable KeySwitch accuracy is not certified");
          } else
            y.scaleError(Rational(1.), profile.ks);
          y.coeff.reset();
        } else if (isa<fhe::RescaleNextOp>(op)) {
          auto &divisor = levels[src.port.level].divisor;
          double e = std::max(
              profile.rescale,
              (Rational::integer(n / 2) / Rational(out.port.scale)).round());
          y.scaleError(Rational(src.port.scale) /
                           (divisor * Rational(out.port.scale)),
                       e);
          if (x.coeff)
            y.coeff = (*x.coeff / divisor).nearestInteger();
        } else if (isa<func::CallOp>(op)) {
          auto &site = sites[callIndex++];
          if (!(x.magnitude() <= site.limit))
            check(false, bootstrapDomainError(callIndex - 1, op.getOperand(0)));
          if (site.project && !x.real()) {
            y.lo = -x.magnitude();
            if (sb) {
              sb = pool->get(true);
              for (size_t i = 0; i < n / 2; ++i) {
                sb->hi[i] = src.slots->hi[i];
                sb->lo[i] = -sb->hi[i];
              }
            }
          }
          y.error = INFINITY;
          y.coeff.reset();
          note(v, "bootstrap accuracy is not certified");
        } else if (!isa<fhe::ModDropOp>(op))
          unsupported();
      }
      if (auto it = exits.find(v); it != exits.end()) {
        if (auto *exit = it->second) {
          capacity(v, y);
          y = recipeExit(*exit, y);
          sb.reset();
        } else {
          for (const auto &hint : ranges->find(v)->second)
            tighten(v, out, hint);
        }
      }
      capacity(v, y);
      if (!out.uses)
        sb.reset();
      for (Value operand : op.getOperands()) {
        auto &s = state(operand);
        if (!--s.uses) {
          s.slots.reset();
          s.literal = {};
        }
      }
      capture(v, y);
    }
    check(switchIndex == changed.size(),
          "Gate 1A: KeySwitch plan or source SSA changed");
    for (const auto &a : anchors)
      check(!a.captured, "dangling nonlinear anchor");
    for (Value v : block->back().getOperands()) {
      auto &s = state(v);
      if (s.bound.error > profile.maxError)
        note(v, "output error budget cannot be proven");
      if (!--s.uses)
        s.slots.reset();
    }
  }

  BatchResult report() const {
    BatchResult result;
    auto &data = result.report;
    data = "HAB1";
    if (hardOnly)
      return result;
    // Fixed LE record followed by optional signed unbounded integer text.
    // No native padding, handles or slot vectors cross this boundary.
    for (auto &s : states) {
      auto &b = s.bound;
      auto coeff = b.coeff ? b.coeff->integerString() : std::string();
      char record[28];
      endian::write64le(record, llvm::bit_cast<uint64_t>(b.lo));
      endian::write64le(record + 8, llvm::bit_cast<uint64_t>(b.hi));
      endian::write64le(record + 16, llvm::bit_cast<uint64_t>(b.error));
      endian::write32le(record + 24, coeff.size());
      data.append(record, sizeof(record));
      data.append(coeff);
    }
    data.append(diagnostic);
    return result;
  }

public:
  Analysis(const BatchInput &input, const json::Object &control)
      : input(input), control(control), profile(array(control, "profile")) {}
  BatchResult run() {
    auto module = unwrap(input.module);
    parseControl();
    // The Python entry already ran the registered crypto contract. The
    // private C batch is callable directly too: never index unverified ODS
    // arguments/results or assume dominance on such an invocation.
    {
      std::string diagnostic;
      ScopedDiagnosticHandler handler(module.getContext(), [&](Diagnostic &d) {
        if (diagnostic.empty())
          diagnostic = d.str();
      });
      if (failed(mlir::verify(module)))
        check(false, Twine("Gate 1A: ") + diagnostic);
    }
    catalog(module);
    for (Operation &op : *module.getBody()) {
      auto fn = dyn_cast<func::FuncOp>(op);
      check(bool(fn), "expected a single defined Stage 1 function");
      if (fn.isDeclaration())
        continue;
      check(!block && fn.getBody().hasOneBlock(),
            "expected one single-block Stage 1 function");
      block = &fn.getBody().front();
    }
    check(block && !block->empty(), "missing defined Stage 1 function");
    if (std::fegetround() != FE_TONEAREST)
      unsupported();
    volatile double tiny = std::numeric_limits<double>::denorm_min();
    if (tiny + tiny == 0.)
      unsupported(); // FTZ/DAZ
    size_t values = block->getNumArguments();
    for (auto &op : *block)
      values += op.getNumResults();
    size_t perValue = sizeof(ValueState) + 128;
    if (values > input.limits.memoryBytes / perValue)
      throw std::bad_alloc();
    pool = std::make_unique<VectorPool>(n / 2, input.limits.memoryBytes -
                                                   values * perValue);
    states.reserve(values);
    ids.reserve(values);
    if (!hardOnly)
      hashInputs(input.inputs, hashes, input.limits);
    hardGate();
    if (control.get("ranges")) {
      auto ranges = partitions();
      if (!hardOnly)
        walk(&ranges);
    } else if (!hardOnly)
      walk();
    return report();
  }
};
} // namespace

BatchResult analyzeStage1(const BatchInput &input) {
  auto control = input.control;
  if (!control.consume_front("HFA1"))
    unsupported();
  auto parsed = json::parse(control);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    valid(false);
  }
  auto *obj = parsed->getAsObject();
  std::string canonical;
  llvm::raw_string_ostream(canonical) << *parsed;
  valid(obj != nullptr && canonical == control);
  try {
    return Analysis(input, *obj).run();
  } catch (const AmbiguousZero &) {
    unsupported();
  }
}
} // namespace hefra::compiler
