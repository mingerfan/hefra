#include "Lowering.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/STLExtras.h"

#include <limits>
#include <optional>
#include <string>
#include <type_traits>

using namespace mlir;

namespace hefra::fhe_to_rns {
namespace {

// The order of 5 modulo 2N is N/2 (N a power of two, N >= 4).
int64_t rotationElement(int64_t n, int64_t step) {
  uint64_t mask = 2 * static_cast<uint64_t>(n) - 1;
  int64_t exponent = step % (n / 2);
  if (exponent < 0)
    exponent += n / 2;
  uint64_t g = 1;
  for (uint64_t p = 5; exponent; exponent >>= 1, p = (p * p) & mask)
    if (exponent & 1)
      g = (g * p) & mask;
  return g;
}

// The verified catalogue uses either bare primes (their own IDs) or records.
IntegerAttr primeField(Attribute entry, StringRef field) {
  if (auto record = dyn_cast<DictionaryAttr>(entry))
    return record.getAs<IntegerAttr>(field);
  return cast<IntegerAttr>(entry);
}

// The fixed scheme has exactly one legal plan. It is also the fallback for
// direct native pass callers that do not run the Stage 1 planner.
DictionaryAttr fixedPlan(rns::CtType ct, DictionaryAttr spec, StringRef kind,
                         std::optional<int64_t> g, Builder &builder) {
  auto q = ct.getBasis().getIds();
  llvm::SmallDenseSet<int64_t> working(q.begin(), q.end());
  SmallVector<Attribute> p;
  for (Attribute entry : spec.getAs<ArrayAttr>("ordered_P"))
    p.push_back(primeField(entry, "id"));
  SmallVector<int64_t> active;
  for (auto [idx, row] :
       llvm::enumerate(spec.getAs<ArrayAttr>("digit_partition"))) {
    if (llvm::any_of(cast<ArrayAttr>(row), [&](Attribute a) {
          return working.contains(cast<IntegerAttr>(a).getInt());
        }))
      active.push_back(idx); // Full EVK row, not a local digit number.
  }
  auto keyset = ct.getKeyset().getValue();
  std::string key = (keyset + "." + kind).str();
  if (g)
    key += "." + std::to_string(*g);
  return builder.getDictionaryAttr({
      builder.getNamedAttr("active_Q", builder.getI64ArrayAttr(q)),
      builder.getNamedAttr("ordered_P", builder.getArrayAttr(p)),
      builder.getNamedAttr("active_digit_ids", builder.getI64ArrayAttr(active)),
      builder.getNamedAttr("evk_id", builder.getStringAttr(key)),
      builder.getNamedAttr("keyset", builder.getStringAttr(keyset)),
  });
}

// Only the P prefix length and digit width are choices. Derive the rest from
// the same ciphertext, catalogue and switch direction as the fixed plan.
FailureOr<DictionaryAttr> variablePlan(Operation *op, DictionaryAttr spec,
                                       DictionaryAttr fixed,
                                       DictionaryAttr plan, Builder &builder) {
  auto universe = spec.getAs<ArrayAttr>("working_prime_universe").getValue();
  auto width = plan.getAs<IntegerAttr>("digit_width");
  if (!width || !width.getType().isSignlessInteger(64) || width.getInt() < 1 ||
      static_cast<uint64_t>(width.getInt()) > universe.size())
    return op->emitOpError("expected hefra.keyswitch.digit_width to be an i64 "
                           "in [1, size of working_prime_universe]");
  auto p = plan.getAs<ArrayAttr>("ordered_P");
  auto fullP = fixed.getAs<ArrayAttr>("ordered_P");
  if (!p || p.empty() || p.getValue() != fullP.getValue().take_front(p.size()))
    return op->emitOpError("expected hefra.keyswitch.ordered_P to be a "
                           "nonempty prefix of context P");

  llvm::DynamicAPInt pProduct(1);
  auto catalogue = spec.getAs<ArrayAttr>("ordered_P").getValue();
  for (Attribute entry : catalogue.take_front(p.size()))
    pProduct *= primeField(entry, "value").getInt();

  // Partition global Q first; only the row product and activity are local.
  auto q = fixed.getAs<ArrayAttr>("active_Q");
  llvm::SmallDenseSet<Attribute> working(q.begin(), q.end());
  SmallVector<Attribute> rows;
  SmallVector<int64_t> active;
  while (!universe.empty()) {
    auto block = universe.take_front(width.getInt());
    universe = universe.drop_front(block.size());
    SmallVector<Attribute> row;
    llvm::DynamicAPInt product(1);
    for (Attribute entry : block) {
      auto id = primeField(entry, "id");
      row.push_back(id);
      if (working.contains(id))
        product *= primeField(entry, "value").getInt();
    }
    if (product >= pProduct)
      return op->emitOpError("hefra.keyswitch P product must exceed active "
                             "digit product at row ")
             << rows.size();
    if (product != 1)
      active.push_back(rows.size());
    rows.push_back(builder.getArrayAttr(row));
  }
  if (p == fullP && builder.getArrayAttr(rows) == spec.get("digit_partition"))
    return op->emitOpError("unchanged hefra.keyswitch scheme requires the "
                           "five-field fixed plan");

  std::string key = fixed.getAs<StringAttr>("evk_id").str();
  key += ".p" + std::to_string(p.size());
  key += ".w" + std::to_string(width.getInt());
  NamedAttrList expected(fixed);
  expected.set("ordered_P", p);
  expected.set("digit_width", width);
  expected.set("active_digit_ids", builder.getI64ArrayAttr(active));
  expected.set("evk_id", builder.getStringAttr(key));
  return expected.getDictionary(builder.getContext());
}

LogicalResult lowerKeySwitch(Operation *op, rns::CtType ct, DictionaryAttr spec,
                             StringRef kind, std::optional<int64_t> g,
                             SmallVectorImpl<Value> &parts,
                             ConversionPatternRewriter &r) {
  auto module = op->getParentOfType<ModuleOp>();
  auto marker = module->getDiscardableAttr("hefra.keyswitch_planned");
  if (marker && marker != r.getBoolAttr(true))
    return op->emitOpError("expected module hefra.keyswitch_planned = true");
  auto attr = op->getDiscardableAttr("hefra.keyswitch");
  if (g == 1) { // Identity rotation, including whole periods.
    if (attr)
      return op->emitOpError("identity rotation cannot have hefra.keyswitch");
    return success();
  }
  if (marker && !attr)
    return op->emitOpError("missing hefra.keyswitch plan");

  auto expected = fixedPlan(ct, spec, kind, g, r);
  auto plan = expected;
  if (attr) {
    plan = dyn_cast<DictionaryAttr>(attr);
    if (plan && plan.get("digit_width")) {
      if (!marker)
        return op->emitOpError("variable hefra.keyswitch requires module "
                               "hefra.keyswitch_planned = true");
      if (plan.size() != expected.size() + 1)
        return op->emitOpError(
            "expected a six-field hefra.keyswitch dictionary");
      auto variable = variablePlan(op, spec, expected, plan, r);
      if (failed(variable))
        return failure();
      expected = *variable;
    } else if (!plan || plan.size() != expected.size())
      return op->emitOpError(
          "expected a five-field hefra.keyswitch dictionary");
    // Exact attribute equality checks types (including i64 width), order and
    // contents before any untrusted field is cast or narrowed.
    for (NamedAttribute field : expected)
      if (plan.get(field.getName()) != field.getValue())
        return op->emitOpError("invalid hefra.keyswitch.")
               << field.getName().getValue() << "; expected "
               << field.getValue();
  }

  SmallVector<int64_t> ids;
  for (StringRef field : {"active_Q", "ordered_P"})
    for (Attribute id : plan.getAs<ArrayAttr>(field))
      ids.push_back(cast<IntegerAttr>(id).getInt());
  SmallVector<int32_t> active;
  for (Attribute id : plan.getAs<ArrayAttr>("active_digit_ids")) {
    int64_t idx = cast<IntegerAttr>(id).getInt();
    if (idx > std::numeric_limits<int32_t>::max())
      return op->emitOpError("hefra.keyswitch digit index exceeds i32");
    active.push_back(idx);
  }
  auto key = plan.getAs<StringAttr>("evk_id").getValue();
  auto loc = op->getLoc();
  bool relin = !g;
  auto b = ct.getBasis();
  auto bp = rns::BasisAttr::get(r.getContext(), ids);
  auto poly = [&](rns::BasisAttr basis, StringRef domain) {
    return rns::PolyType::get(r.getContext(), ct.getCtx(), basis, domain);
  };
  auto coeffB = poly(b, "coeff"), nttB = nttPolyType(ct);
  auto coeffBP = poly(bp, "coeff"), nttBP = poly(bp, "ntt");
  Value coeff = rns::InttOp::create(r, loc, coeffB, parts.back());
  SmallVector<Value> digits;
  auto width = plan.getAs<IntegerAttr>("digit_width");
  for (int32_t idx : active) {
    auto up = rns::ModUpOp::create(r, loc, coeffBP, coeff, idx);
    // The same source, result basis and row ID may denote different CRT rows.
    if (width)
      up->setDiscardableAttr("hefra.digit_width", width);
    digits.push_back(rns::NttOp::create(r, loc, nttBP, up));
  }
  auto src = r.getStringAttr(relin ? "s^2" : "s");
  auto dst = r.getStringAttr(relin ? "s" : "inv_sigma_s");
  auto keyTy = rns::EvkType::get(r.getContext(), ct.getCtx(), ct.getKeyset(),
                                 kind, g, src, dst, bp, active);
  Value evk = rns::EvkRefOp::create(
      r, loc, keyTy, key, kind, relin ? "s^2->s" : "s->inv_sigma_s",
      g ? r.getI64IntegerAttr(*g) : IntegerAttr(), active, bp);
  auto sw = rns::KeySwitchInnerOp::create(r, loc, nttBP, nttBP, digits, evk,
                                          r.getI32TensorAttr(active));
  auto project = [&](Value u) -> Value {
    Value c = rns::InttOp::create(r, loc, coeffBP, u);
    Value down = rns::ModDownOp::create(r, loc, coeffB, c);
    return rns::NttOp::create(r, loc, nttB, down);
  };
  Value u0 = project(sw.getU0()), u1 = project(sw.getU1());
  parts[0] = rns::PolyAddOp::create(r, loc, parts[0], u0);
  if (relin) {
    parts[1] = rns::PolyAddOp::create(r, loc, parts[1], u1);
    parts.pop_back();
  } else {
    // Switch first; only the switched pair is in the automorphism's key.
    parts[0] = rns::AutomorphismOp::create(r, loc, parts[0], *g);
    parts[1] = rns::AutomorphismOp::create(r, loc, u1, *g);
  }
  return success();
}

template <typename Op>
class LowerKeySwitch final : public CiphertextPattern<Op> {
public:
  LowerKeySwitch(const TypeConverter &types, DictionaryAttr spec)
      : CiphertextPattern<Op>(types, spec.getContext()), spec(spec) {}

private:
  LogicalResult lowerParts(Op op, typename Op::Adaptor, rns::CtType out,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    if constexpr (std::is_same_v<Op, fhe::RelinOp>) {
      return lowerKeySwitch(op, out, spec, "relin", std::nullopt, parts, r);
    } else {
      int64_t n =
          spec.getAs<DictionaryAttr>("ring").getAs<IntegerAttr>("N").getInt();
      if constexpr (std::is_same_v<Op, fhe::RotateOp>) {
        if (n < 4)
          return op.emitOpError("rotate requires N >= 4");
        int64_t g = rotationElement(n, op.getStepAttr().getInt());
        return lowerKeySwitch(op, out, spec, "rot", g, parts, r);
      } else {
        return lowerKeySwitch(op, out, spec, "conj", 2 * n - 1, parts, r);
      }
    }
  }

  DictionaryAttr spec;
};

} // namespace

void populateKeySwitchPatterns(RewritePatternSet &patterns,
                               const TypeConverter &types,
                               DictionaryAttr spec) {
  patterns.add<LowerKeySwitch<fhe::RelinOp>, LowerKeySwitch<fhe::RotateOp>,
               LowerKeySwitch<fhe::ConjugateOp>>(types, spec);
}

} // namespace hefra::fhe_to_rns
