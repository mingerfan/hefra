#include "Lowering.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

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

void lowerKeySwitch(Location loc, rns::CtType ct, DictionaryAttr spec,
                    StringRef kind, std::optional<int64_t> g,
                    SmallVectorImpl<Value> &parts,
                    ConversionPatternRewriter &r) {
  bool relin = !g;
  auto b = ct.getBasis();
  auto ids = llvm::to_vector(b.getIds());
  llvm::SmallDenseSet<int64_t> working(ids.begin(), ids.end());
  for (Attribute entry : spec.getAs<ArrayAttr>("ordered_P")) {
    if (auto record = dyn_cast<DictionaryAttr>(entry))
      entry = record.get("id");
    ids.push_back(cast<IntegerAttr>(entry).getInt());
  }
  auto bp = rns::BasisAttr::get(r.getContext(), ids);
  auto poly = [&](rns::BasisAttr basis, StringRef domain) {
    return rns::PolyType::get(r.getContext(), ct.getCtx(), basis, domain);
  };
  auto coeffB = poly(b, "coeff"), nttB = nttPolyType(ct);
  auto coeffBP = poly(bp, "coeff"), nttBP = poly(bp, "ntt");
  Value coeff = rns::InttOp::create(r, loc, coeffB, parts.back());
  SmallVector<int32_t> active;
  SmallVector<Value> digits;
  for (auto [idx, row] :
       llvm::enumerate(spec.getAs<ArrayAttr>("digit_partition"))) {
    if (!llvm::any_of(cast<ArrayAttr>(row), [&](Attribute a) {
          return working.contains(cast<IntegerAttr>(a).getInt());
        }))
      continue;
    active.push_back(idx); // EVK row in the full partition, not digits.size().
    Value up = rns::ModUpOp::create(r, loc, coeffBP, coeff, idx);
    digits.push_back(rns::NttOp::create(r, loc, nttBP, up));
  }
  auto src = r.getStringAttr(relin ? "s^2" : "s");
  auto dst = r.getStringAttr(relin ? "s" : "inv_sigma_s");
  auto keyTy = rns::EvkType::get(r.getContext(), ct.getCtx(), ct.getKeyset(),
                                 kind, g, src, dst, bp, active);
  // stage1.passes._key_name: keyset.kind[.galois_elt], not the signed step.
  std::string key = (ct.getKeyset().getValue() + "." + kind).str();
  if (g)
    key += "." + std::to_string(*g);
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
      lowerKeySwitch(op.getLoc(), out, spec, "relin", std::nullopt, parts, r);
    } else {
      int64_t n =
          spec.getAs<DictionaryAttr>("ring").getAs<IntegerAttr>("N").getInt();
      if constexpr (std::is_same_v<Op, fhe::RotateOp>) {
        if (n < 4)
          return op.emitOpError("rotate requires N >= 4");
        int64_t g = rotationElement(n, op.getStepAttr().getInt());
        // Includes nonzero multiples of the slot count.
        if (g != 1)
          lowerKeySwitch(op.getLoc(), out, spec, "rot", g, parts, r);
      } else {
        lowerKeySwitch(op.getLoc(), out, spec, "conj", 2 * n - 1, parts, r);
      }
    }
    return success();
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
