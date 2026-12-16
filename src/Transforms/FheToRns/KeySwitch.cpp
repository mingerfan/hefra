#include "Lowering.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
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

// Fixed and variable schemes both number digits in the global partition.
// Only the intersection with the working basis contributes to the product.
FailureOr<SmallVector<int64_t>> activeDigits(Operation *op, DictionaryAttr spec,
                                             ArrayAttr q, ArrayAttr rows,
                                             size_t pCount, bool strict) {
  llvm::SmallDenseSet<Attribute> working(q.begin(), q.end());
  llvm::SmallDenseMap<Attribute, int64_t> moduli;
  llvm::DynamicAPInt pProduct(1);
  if (strict) {
    auto p = spec.getAs<ArrayAttr>("ordered_P").getValue();
    for (Attribute entry : p.take_front(pCount))
      pProduct *= primeField(entry, "value").getInt();
    for (Attribute entry : spec.getAs<ArrayAttr>("working_prime_universe"))
      moduli[primeField(entry, "id")] = primeField(entry, "value").getInt();
  }
  SmallVector<int64_t> active;
  for (auto [idx, row] : llvm::enumerate(rows)) {
    llvm::DynamicAPInt product(1);
    bool used = false;
    for (Attribute id : cast<ArrayAttr>(row)) {
      if (!working.contains(id))
        continue;
      used = true;
      if (!strict)
        break;
      product *= moduli.lookup(id);
    }
    if (strict && product >= pProduct)
      return op->emitOpError("hefra.keyswitch P product must exceed active "
                             "digit product at row ")
             << idx;
    if (used)
      active.push_back(idx);
  }
  return active;
}

// Only the P prefix length and digit width are choices. A variable scheme
// partitions global Q before intersecting its rows with the working basis.
FailureOr<ArrayAttr> variablePartition(Operation *op, DictionaryAttr spec,
                                       ArrayAttr fullP, DictionaryAttr plan,
                                       Builder &builder) {
  auto universe = spec.getAs<ArrayAttr>("working_prime_universe").getValue();
  auto width = plan.getAs<IntegerAttr>("digit_width");
  if (!width || !width.getType().isSignlessInteger(64) || width.getInt() < 1 ||
      static_cast<uint64_t>(width.getInt()) > universe.size())
    return op->emitOpError("expected hefra.keyswitch.digit_width to be an i64 "
                           "in [1, size of working_prime_universe]");
  auto p = plan.getAs<ArrayAttr>("ordered_P");
  if (!p || p.empty() || p.getValue() != fullP.getValue().take_front(p.size()))
    return op->emitOpError("expected hefra.keyswitch.ordered_P to be a "
                           "nonempty prefix of context P");

  SmallVector<Attribute> rows;
  while (!universe.empty()) {
    auto block = universe.take_front(width.getInt());
    universe = universe.drop_front(block.size());
    SmallVector<Attribute> row;
    for (Attribute entry : block)
      row.push_back(primeField(entry, "id"));
    rows.push_back(builder.getArrayAttr(row));
  }
  auto partition = builder.getArrayAttr(rows);
  if (p == fullP && partition == spec.get("digit_partition"))
    return op->emitOpError("unchanged hefra.keyswitch scheme requires the ")
           << (isa<fhe::KeySwitchOp>(op) ? "six-field" : "five-field")
           << " fixed plan";
  return partition;
}

// The input ciphertext owns the EVK, including for a cross-key switch. Only
// legacy same-key callers may omit the plan. A null plan denotes an identity.
FailureOr<DictionaryAttr> checkedPlan(Operation *op, rns::CtType ct,
                                      DictionaryAttr spec, StringRef kind,
                                      std::optional<int64_t> g, Builder &r) {
  auto cross = dyn_cast<fhe::KeySwitchOp>(op);
  auto module = op->getParentOfType<ModuleOp>();
  auto marker = module->getDiscardableAttr("hefra.keyswitch_planned");
  if ((cross || marker) && marker != r.getBoolAttr(true))
    return op->emitOpError("expected module hefra.keyswitch_planned = true");
  auto attr = op->getDiscardableAttr("hefra.keyswitch");
  if (g == 1) { // Identity rotation, including whole periods.
    if (attr)
      return op->emitOpError("identity rotation cannot have hefra.keyswitch");
    return DictionaryAttr();
  }
  if (marker && !attr)
    return op->emitOpError("missing hefra.keyswitch plan");

  auto plan = dyn_cast_if_present<DictionaryAttr>(attr);
  bool variable = plan && plan.get("digit_width");
  if (variable && !marker)
    return op->emitOpError("variable hefra.keyswitch requires module "
                           "hefra.keyswitch_planned = true");
  if (attr && !plan)
    return op->emitOpError("expected a hefra.keyswitch dictionary");

  auto q = r.getI64ArrayAttr(ct.getBasis().getIds());
  auto partition = spec.getAs<ArrayAttr>("digit_partition");
  SmallVector<Attribute> pIds;
  for (Attribute entry : spec.getAs<ArrayAttr>("ordered_P"))
    pIds.push_back(primeField(entry, "id"));
  auto p = r.getArrayAttr(pIds);
  auto keyset = ct.getKeyset().getValue();
  std::string key = (keyset + "." + kind).str();
  if (g)
    key += "." + std::to_string(*g);
  if (cross)
    key += ("." + cross.getDestination()).str();
  IntegerAttr width;
  if (variable) {
    auto rows = variablePartition(op, spec, p, plan, r);
    if (failed(rows))
      return failure();
    partition = *rows;
    p = plan.getAs<ArrayAttr>("ordered_P");
    width = plan.getAs<IntegerAttr>("digit_width");
    key += ".p" + std::to_string(p.size());
    key += ".w" + std::to_string(width.getInt());
  }
  // Only fixed same-key operations retain the legacy product policy.
  auto digits =
      activeDigits(op, spec, q, partition, p.size(), variable || cross);
  if (failed(digits))
    return failure();
  NamedAttrList expected;
  expected.set("active_Q", q);
  expected.set("ordered_P", p);
  expected.set("active_digit_ids", r.getI64ArrayAttr(*digits));
  expected.set("evk_id", r.getStringAttr(key));
  expected.set("keyset", r.getStringAttr(keyset));
  if (cross)
    expected.set("destination_keyset", r.getStringAttr(cross.getDestination()));
  if (width)
    expected.set("digit_width", width);
  auto canonical = expected.getDictionary(r.getContext());
  if (plan) {
    if (plan.size() != canonical.size()) {
      StringRef count = variable ? "six" : "five";
      if (cross)
        count = variable ? "seven" : "six";
      return op->emitOpError("expected a ")
             << count << "-field hefra.keyswitch dictionary";
    }
    // Exact attribute equality checks types (including i64 width) and order.
    for (NamedAttribute field : canonical)
      if (plan.get(field.getName()) != field.getValue())
        return op->emitOpError("invalid hefra.keyswitch.")
               << field.getName().getValue() << "; expected "
               << field.getValue();
  }

  return canonical;
}

LogicalResult lowerKeySwitch(Operation *op, rns::CtType ct, DictionaryAttr spec,
                             StringRef kind, std::optional<int64_t> g,
                             SmallVectorImpl<Value> &parts,
                             ConversionPatternRewriter &r) {
  auto verified = checkedPlan(op, ct, spec, kind, g, r);
  if (failed(verified))
    return failure();
  auto plan = *verified;
  if (!plan)
    return success(); // Identity rotation.

  SmallVector<int64_t> ids(ct.getBasis().getIds());
  for (Attribute id : plan.getAs<ArrayAttr>("ordered_P"))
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
  bool relin = kind == "relin";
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
  auto destination = plan.getAs<StringAttr>("destination_keyset");
  auto src = destination ? plan.getAs<StringAttr>("keyset")
                         : r.getStringAttr(relin ? "s^2" : "s");
  auto dst =
      destination ? destination : r.getStringAttr(relin ? "s" : "inv_sigma_s");
  auto keyTy = rns::EvkType::get(r.getContext(), ct.getCtx(), ct.getKeyset(),
                                 kind, g, src, dst, bp, active);
  Value evk = rns::EvkRefOp::create(
      r, loc, keyTy, key, kind, (src.getValue() + "->" + dst.getValue()).str(),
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
  } else if (destination) {
    // c1 was switched into the destination key; c0 is the only residual.
    parts[1] = u1;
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
  LogicalResult lowerParts(Op op, typename Op::Adaptor args, rns::CtType,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    auto in = cast<rns::CtType>(args.getIn().getType());
    if constexpr (std::is_same_v<Op, fhe::KeySwitchOp>) {
      return lowerKeySwitch(op, in, spec, "cross", std::nullopt, parts, r);
    } else if constexpr (std::is_same_v<Op, fhe::RelinOp>) {
      return lowerKeySwitch(op, in, spec, "relin", std::nullopt, parts, r);
    } else {
      int64_t n =
          spec.getAs<DictionaryAttr>("ring").getAs<IntegerAttr>("N").getInt();
      if constexpr (std::is_same_v<Op, fhe::RotateOp>) {
        if (n < 4)
          return op.emitOpError("rotate requires N >= 4");
        int64_t g = rotationElement(n, op.getStepAttr().getInt());
        return lowerKeySwitch(op, in, spec, "rot", g, parts, r);
      } else {
        return lowerKeySwitch(op, in, spec, "conj", 2 * n - 1, parts, r);
      }
    }
  }

  DictionaryAttr spec;
};

} // namespace

void populateKeySwitchPatterns(RewritePatternSet &patterns,
                               const TypeConverter &types,
                               DictionaryAttr spec) {
  patterns
      .add<LowerKeySwitch<fhe::RelinOp>, LowerKeySwitch<fhe::RotateOp>,
           LowerKeySwitch<fhe::ConjugateOp>, LowerKeySwitch<fhe::KeySwitchOp>>(
          types, spec);
}

} // namespace hefra::fhe_to_rns
