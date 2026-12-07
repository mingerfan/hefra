#include "hefra/Dialect/FHE/FHEDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace hefra::fhe {
namespace {
FailureOr<std::optional<int32_t>> parseLevel(AsmParser &parser) {
  int32_t level;
  if (parser.parseInteger(level))
    return failure();
  return std::optional<int32_t>(level);
}
} // namespace
} // namespace hefra::fhe

#include "fhe/Dialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "fhe/Types.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "fhe/Attrs.cpp.inc"
#define GET_OP_CLASSES
#include "fhe/Ops.cpp.inc"

namespace hefra::fhe {

void FHEDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "fhe/Types.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "fhe/Attrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "fhe/Ops.cpp.inc"
      >();
}

namespace {
using EmitError = llvm::function_ref<InFlightDiagnostic()>;

bool validScale(FloatAttr scale) {
  return scale && scale.getType().isF64() && scale.getValue().isFinite() &&
         !scale.getValue().isNegative() && !scale.getValue().isZero();
}

bool isSha256(StringRef digest) {
  return digest.size() == 64 && llvm::all_of(digest, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

// Level and scale are inferred independently. A rule is decidable when all
// participating ports carry its field. FloatAttr equality on finite positive
// f64 values compares the uniqued bit patterns.
template <typename T, typename... Rest>
bool agreeIfKnown(T first, Rest... rest) {
  return !first || (!rest || ...) || ((first == rest) && ...);
}

bool productScale(FloatAttr a, FloatAttr b, FloatAttr result) {
  if (!a || !b || !result)
    return true;
  APFloat product = a.getValue();
  product.multiply(b.getValue(), APFloat::rmNearestTiesToEven);
  return product.isFinite() && !product.isZero() &&
         product.bitwiseIsEqual(result.getValue());
}

// RN64(numerator / denominator), rounding the exact quotient of catalogue
// products, not the two products separately. In particular two u32 primes
// need not have a binary64-exact product. Round once at the final exponent.
APFloat roundedRatio(APInt numerator, APInt denominator) {
  constexpr auto rn = APFloat::rmNearestTiesToEven;
  APFloat result(0.0);
  if (denominator.isOne()) {
    result.convertFromAPInt(numerator, /*isSigned=*/false, rn);
    return result;
  }
  unsigned n = numerator.getActiveBits(), d = denominator.getActiveBits();
  int exp = static_cast<int>(n) - static_cast<int>(d);
  unsigned width = std::max(n, d);
  if (numerator.zextOrTrunc(width).shl(width - n).ult(
          denominator.zextOrTrunc(width).shl(width - d)))
    --exp;
  if (exp > 1023)
    return APFloat::getInf(APFloat::IEEEdouble());
  if (exp < -1075)
    return result;
  int shift = std::min(52 - exp, 1074); // respect the subnormal spacing
  width = std::max(n + std::max(shift, 0), d + std::max(-shift, 0)) + 1;
  numerator = numerator.zextOrTrunc(width).shl(std::max(shift, 0));
  denominator = denominator.zextOrTrunc(width).shl(std::max(-shift, 0));
  APInt q, rem;
  APInt::udivrem(numerator, denominator, q, rem);
  auto otherHalf = denominator - rem;
  if (rem.ugt(otherHalf) || (rem == otherHalf && q[0]))
    ++q;
  result.convertFromAPInt(q, /*isSigned=*/false, rn);
  return scalbn(result, -shift, rn);
}

bool sameIdentity(CtType a, CtType b) {
  return a.getCtx() == b.getCtx() && a.getKeyset() == b.getKeyset();
}

LogicalResult verifyEncoded(EmitError emit, FlatSymbolRefAttr ctx,
                            std::optional<int32_t> level, FloatAttr scale) {
  if (!ctx || ctx.getValue().empty())
    return emit() << "expected a nonempty ctx symbol";
  if (level && *level < 0)
    return emit() << "level must be nonnegative";
  if (scale && !validScale(scale))
    return emit() << "scale must be positive finite f64";
  return success();
}

bool isRule(Attribute rule) {
  if (auto name = dyn_cast_if_present<StringAttr>(rule))
    return !name.getValue().empty();
  auto dict = dyn_cast_if_present<DictionaryAttr>(rule);
  return dict && !dict.empty();
}

LogicalResult verifyDomain(Operation *op, ArrayAttr domain) {
  // The ODS F64ArrayAttr constraint checks the element types first.
  if (domain.size() != 2)
    return op->emitOpError("domain must be a pair of f64 endpoints");
  auto lo = cast<FloatAttr>(domain[0]).getValue();
  auto hi = cast<FloatAttr>(domain[1]).getValue();
  if (!lo.isFinite() || !hi.isFinite() || !(lo < hi))
    return op->emitOpError("domain requires finite endpoints with lo < hi");
  return success();
}

LogicalResult verifySum(Operation *op, CtType lhs, CtType rhs, CtType out) {
  if (!sameIdentity(lhs, rhs) || !sameIdentity(lhs, out) ||
      !agreeIfKnown(lhs.getLevel(), rhs.getLevel(), out.getLevel()) ||
      !agreeIfKnown(lhs.getScale(), rhs.getScale(), out.getScale()))
    return op->emitOpError(
        "operands and result must agree in ctx, keyset, level and scale bits");
  // A missing high component contributes zero, as in the CKKS oracle.
  if (out.getNcomp() != std::max(lhs.getNcomp(), rhs.getNcomp()))
    return op->emitOpError(
        "result must preserve metadata and the larger component count");
  return success();
}

LogicalResult verifyPlainSum(Operation *op, CtType ct, PtType pt, CtType out) {
  if (ct.getCtx() != pt.getCtx() ||
      !agreeIfKnown(ct.getLevel(), pt.getLevel(), out.getLevel()) ||
      !agreeIfKnown(ct.getScale(), pt.getScale(), out.getScale()))
    return op->emitOpError(
        "operands and result must agree in ctx, level and scale bits");
  if (!sameIdentity(ct, out) || out.getNcomp() != ct.getNcomp())
    return op->emitOpError("result must preserve the ciphertext type");
  return success();
}

LogicalResult verifyProduct(Operation *op, CtType lhs, CtType rhs, CtType out) {
  if (!sameIdentity(lhs, rhs) || !sameIdentity(lhs, out) ||
      !agreeIfKnown(lhs.getLevel(), rhs.getLevel(), out.getLevel()))
    return op->emitOpError(
        "operands and result must agree in ctx, keyset and level");
  if (lhs.getNcomp() != 2 || rhs.getNcomp() != 2 || out.getNcomp() != 3)
    return op->emitOpError(
        "requires two-component inputs and a three-component result");
  if (!productScale(lhs.getScale(), rhs.getScale(), out.getScale()))
    return op->emitOpError(
        "result scale must equal the positive finite RN64 scale product");
  return success();
}

bool preservesPort(CtType in, CtType out) {
  return sameIdentity(in, out) && in.getNcomp() == out.getNcomp() &&
         agreeIfKnown(in.getLevel(), out.getLevel()) &&
         agreeIfKnown(in.getScale(), out.getScale());
}

LogicalResult verifyGalois(Operation *op, CtType in, CtType out) {
  if (in.getNcomp() != 2 || !preservesPort(in, out))
    return op->emitOpError(
        "requires a two-component ciphertext and unchanged result type");
  return success();
}
} // namespace

LogicalResult CtType::verify(EmitError emit, FlatSymbolRefAttr ctx,
                             FlatSymbolRefAttr keyset,
                             std::optional<int32_t> level, int32_t ncomp,
                             FloatAttr scale) {
  if (!keyset || keyset.getValue().empty())
    return emit() << "expected a nonempty keyset symbol";
  if (ncomp != 2 && ncomp != 3)
    return emit() << "ncomp must be 2 or 3";
  return verifyEncoded(emit, ctx, level, scale);
}

LogicalResult PtType::verify(EmitError emit, FlatSymbolRefAttr ctx,
                             std::optional<int32_t> level, FloatAttr scale) {
  return verifyEncoded(emit, ctx, level, scale);
}

LogicalResult CryptoContextAttr::verify(EmitError emit, DictionaryAttr spec) {
  // Keep the versioned convention/parameter records structured. Auditing the
  // prime catalogue and security profile is a Stage 1 obligation, not an ODS
  // parser side effect. The verifier checks the local shape of the contract.
  if (!spec || !spec.getAs<StringAttr>("scheme") ||
      spec.getAs<StringAttr>("scheme").getValue() != "CKKS")
    return emit() << "expected a CKKS context";
  auto ring = spec.getAs<DictionaryAttr>("ring");
  auto n = ring ? ring.getAs<IntegerAttr>("N") : nullptr;
  if (!n || !n.getType().isSignlessInteger(64) || n.getInt() < 2 ||
      !llvm::isPowerOf2_64(n.getInt()))
    return emit() << "ring.N must be a power of two greater than one";
  auto i64 = [](Attribute a) -> int64_t {
    auto i = dyn_cast_if_present<IntegerAttr>(a);
    return i && i.getType().isSignlessInteger(64) ? i.getInt() : -1;
  };
  llvm::SmallDenseSet<int64_t> working, ids, primes;
  for (StringRef key : {"working_prime_universe", "ordered_P"}) {
    auto entries = spec.getAs<ArrayAttr>(key);
    if (!entries || entries.empty())
      return emit() << "expected a nonempty prime catalogue for " << key;
    for (Attribute entry : entries) {
      // A bare prime is its own stable ID (the compact oracle representation).
      auto record = dyn_cast<DictionaryAttr>(entry);
      auto id = i64(record ? record.get("id") : entry);
      auto m = i64(record ? record.get("value") : entry);
      if (id < 0 || !ids.insert(id).second || m < 3 ||
          m >= (INT64_C(1) << 60) ||
          (m - 1) % (2 * n.getValue().getZExtValue()) ||
          !primes.insert(m).second)
        return emit() << "expected distinct prime IDs and moduli < 2^60 "
                         "congruent to 1 mod 2N";
      if (key == "working_prime_universe")
        working.insert(id);
    }
  }
  for (StringRef key : {"basis_at_level", "digit_partition"}) {
    auto rows = spec.getAs<ArrayAttr>(key);
    if (!rows || rows.empty())
      return emit() << "expected a nonempty array for " << key;
    llvm::SmallDenseSet<int64_t> covered;
    for (Attribute row : rows) {
      auto array = dyn_cast<ArrayAttr>(row);
      if (!array || array.empty())
        return emit() << "expected nonempty ID arrays in " << key;
      llvm::SmallDenseSet<int64_t> seen;
      for (Attribute a : array) {
        auto id = i64(a);
        if (!working.contains(id) || !seen.insert(id).second)
          return emit() << "expected distinct working prime IDs in each " << key
                        << " entry";
        if (!covered.insert(id).second && key == "digit_partition")
          return emit() << "digit blocks must be disjoint";
      }
    }
    if (covered.size() != working.size())
      return emit() << key << " must cover the working prime universe";
  }
  for (StringRef key :
       {"ntt_convention", "arith_convention", "slot_map", "rotation_order",
        "encoder_convention", "ks_gadget", "security_profile"})
    if (!isRule(spec.get(key)))
      return emit() << "expected a convention name or record for " << key;
  Attribute bound = spec.get("default_input_bound");
  if (auto f = dyn_cast_if_present<FloatAttr>(bound)) {
    if (!f.getValue().isFinite() || f.getValue().isNegative())
      return emit() << "default_input_bound must be finite and nonnegative";
  } else if (auto i = dyn_cast_if_present<IntegerAttr>(bound);
             !i || i.getValue().isNegative()) {
    return emit() << "expected a nonnegative default_input_bound";
  }
  return success();
}

LogicalResult RegionContractAttr::verify(EmitError emit, int32_t depthCost,
                                         StringAttr scaleMode) {
  if (depthCost < 0)
    return emit() << "depth_cost must be nonnegative";
  if (!scaleMode || scaleMode.getValue() != "preserve")
    return emit() << "expected scale_mode = \"preserve\"";
  return success();
}

LogicalResult CustomContractAttr::verify(EmitError emit, Attribute levelRule,
                                         Attribute scaleRule,
                                         ArrayAttr requiredEvks,
                                         DictionaryAttr numericalTransfer) {
  if (!isRule(levelRule) || !isRule(scaleRule))
    return emit() << "level_rule and scale_rule must be nonempty rule names or "
                     "dictionaries";
  if (!requiredEvks)
    return emit() << "missing required_evks";
  llvm::SmallDenseSet<Attribute> seen;
  for (Attribute evk : requiredEvks) {
    if (!isRule(evk) && !isa<SymbolRefAttr>(evk))
      return emit()
             << "expected EVK name, symbol or descriptor in required_evks";
    if (!seen.insert(evk).second)
      return emit() << "duplicate entry in required_evks";
  }
  if (numericalTransfer && numericalTransfer.empty())
    return emit() << "numerical_transfer, if provided, must be nonempty";
  return success();
}

LogicalResult AddOp::verify() {
  return verifySum(*this, getLhs().getType(), getRhs().getType(),
                   getResult().getType());
}
LogicalResult SubOp::verify() {
  return verifySum(*this, getLhs().getType(), getRhs().getType(),
                   getResult().getType());
}
LogicalResult NegOp::verify() {
  if (!preservesPort(getIn().getType(), getResult().getType()))
    return emitOpError("requires an unchanged ciphertext type");
  return success();
}
LogicalResult AddPlainOp::verify() {
  return verifyPlainSum(*this, getCt().getType(), getPt().getType(),
                        getResult().getType());
}
LogicalResult SubPlainOp::verify() {
  return verifyPlainSum(*this, getCt().getType(), getPt().getType(),
                        getResult().getType());
}
LogicalResult MulOp::verify() {
  return verifyProduct(*this, getLhs().getType(), getRhs().getType(),
                       getResult().getType());
}
LogicalResult SquareOp::verify() {
  return verifyProduct(*this, getIn().getType(), getIn().getType(),
                       getResult().getType());
}
LogicalResult MulPlainOp::verify() {
  auto ct = getCt().getType();
  auto pt = getPt().getType();
  auto out = getResult().getType();
  if (!sameIdentity(ct, out) || ct.getCtx() != pt.getCtx() ||
      !agreeIfKnown(ct.getLevel(), pt.getLevel(), out.getLevel()) ||
      ct.getNcomp() != out.getNcomp())
    return emitOpError("requires common ctx/level and unchanged keyset/ncomp");
  if (!productScale(ct.getScale(), pt.getScale(), out.getScale()))
    return emitOpError(
        "result scale must equal the positive finite RN64 scale product");
  return success();
}
LogicalResult RotateOp::verify() {
  return verifyGalois(*this, getIn().getType(), getResult().getType());
}
LogicalResult ConjugateOp::verify() {
  return verifyGalois(*this, getIn().getType(), getResult().getType());
}

LogicalResult ConstRawOp::verify() {
  if (getRawId().empty())
    return emitOpError("raw_id must be nonempty");
  if (!isSha256(getSha256()))
    return emitOpError("sha256 must contain 64 lowercase hex digits");
  if (getShape() != getResult().getType().getShape() || getShape().front() <= 0)
    return emitOpError("shape must match the nonempty result tensor");
  return success();
}
LogicalResult EncodeOp::verify() {
  auto out = getResult().getType();
  if (getRaw().getType().getDimSize(0) <= 0)
    return emitOpError("expected nonempty slot tensor");
  if (auto level = getLevelAttr();
      level && (level.getInt() < 0 ||
                (out.getLevel() && level.getInt() != *out.getLevel())))
    return emitOpError("explicit level must equal result level");
  if (auto scale = getScaleAttr();
      scale && (!validScale(scale) || !agreeIfKnown(scale, out.getScale())))
    return emitOpError("explicit scale must equal the positive finite result "
                       "scale bit-for-bit");
  return success();
}
LogicalResult PolyEvalOp::verify() {
  if (!sameIdentity(getX().getType(), getResult().getType()))
    return emitOpError("must preserve ctx and keyset");
  if (getBasis() != "chebyshev" && getBasis() != "monomial")
    return emitOpError("basis must be chebyshev or monomial");
  auto coeffs = getCoeffs();
  auto type = dyn_cast<RankedTensorType>(coeffs.getType());
  if (!type || type.getRank() != 1 || type.getDimSize(0) <= 0)
    return emitOpError("coeffs must be a nonempty rank-one dense f64 tensor");
  if (!llvm::all_of(coeffs.getValues<APFloat>(),
                    [](const APFloat &v) { return v.isFinite(); }))
    return emitOpError("coeffs must be finite");
  return verifyDomain(*this, getDomain());
}
LogicalResult NonlinearOp::verify() {
  if (!sameIdentity(getX().getType(), getResult().getType()))
    return emitOpError("must preserve ctx and keyset");
  if (getFn().empty() || getProfile().empty())
    return emitOpError("fn and profile must be nonempty names");
  if (auto domain = getDomain())
    return verifyDomain(*this, *domain);
  return success();
}

LogicalResult RelinOp::verify() {
  auto in = getIn().getType(), out = getResult().getType();
  if (in.getNcomp() != 3 || out.getNcomp() != 2 || !sameIdentity(in, out) ||
      !agreeIfKnown(in.getLevel(), out.getLevel()) ||
      !agreeIfKnown(in.getScale(), out.getScale()))
    return emitOpError(
        "requires 3 -> 2 components with unchanged ctx/keyset/level/scale");
  return success();
}
LogicalResult RescaleNextOp::verify() {
  auto in = getIn().getType(), out = getResult().getType();
  if (!sameIdentity(in, out) || in.getNcomp() != out.getNcomp() ||
      (in.getLevel() &&
       (*in.getLevel() == 0 ||
        (out.getLevel() && *out.getLevel() != *in.getLevel() - 1))))
    return emitOpError(
        "requires level L -> L-1 with unchanged ctx/keyset/ncomp");
  auto mod = (*this)->getParentOfType<ModuleOp>();
  auto context =
      mod ? mod->getAttrOfType<CryptoContextAttr>("fhe.crypto_context")
          : nullptr;
  if (!context || !in.getLevel() || !out.getLevel())
    return success(); // No resolved transition yet.
  auto spec = context.getSpec();
  auto levels = spec.getAs<ArrayAttr>("basis_at_level");
  if (static_cast<size_t>(*in.getLevel()) >= levels.size())
    return emitOpError("level outside the module context");
  auto src = cast<ArrayAttr>(levels[*in.getLevel()]);
  auto dst = cast<ArrayAttr>(levels[*out.getLevel()]);
  APInt dropped(1, 1), added(1, 1);
  for (Attribute entry : spec.getAs<ArrayAttr>("working_prime_universe")) {
    auto record = dyn_cast<DictionaryAttr>(entry);
    auto id = record ? record.get("id") : entry;
    bool before = llvm::is_contained(src, id),
         after = llvm::is_contained(dst, id);
    if (before != after) {
      auto m =
          cast<IntegerAttr>(record ? record.get("value") : entry).getValue();
      APInt &p = before ? dropped : added;
      unsigned bits = p.getActiveBits() + m.getActiveBits();
      p = p.zextOrTrunc(bits) * m.zextOrTrunc(bits);
    }
  }
  if (dropped.isOne())
    return emitOpError("rescaling must drop at least one source prime");
  if (in.getScale() && out.getScale()) {
    auto divisor = roundedRatio(dropped, added);
    auto expected = in.getScale().getValue();
    expected.divide(divisor, APFloat::rmNearestTiesToEven);
    if (!expected.bitwiseIsEqual(out.getScale().getValue()))
      return emitOpError(
          "result scale bits must equal the RN64 rescale quotient");
  }
  return success();
}
LogicalResult ModDropOp::verify() {
  auto in = getIn().getType(), out = getResult().getType();
  int64_t target = getTargetLevelAttr().getInt();
  if (target < 0 || (out.getLevel() && *out.getLevel() != target) ||
      (in.getLevel() && target >= *in.getLevel()))
    return emitOpError(
        "target_level must equal the strictly lower result level");
  if (!sameIdentity(in, out) || in.getNcomp() != out.getNcomp() ||
      !agreeIfKnown(in.getScale(), out.getScale()))
    return emitOpError("must preserve ctx/keyset/ncomp and scale bits");
  // With a resolved module context, a lower level need not be a subset.
  if (!in.getLevel())
    return success();
  if (auto mod = (*this)->getParentOfType<ModuleOp>()) {
    if (auto context =
            mod->getAttrOfType<CryptoContextAttr>("fhe.crypto_context")) {
      auto levels = context.getSpec().getAs<ArrayAttr>("basis_at_level");
      if (static_cast<size_t>(*in.getLevel()) >= levels.size())
        return emitOpError("level outside the module context");
      auto src = cast<ArrayAttr>(levels[*in.getLevel()]);
      auto dst = cast<ArrayAttr>(levels[target]);
      if (dst.size() >= src.size() || !llvm::all_of(dst, [&](Attribute id) {
            return llvm::is_contained(src, id);
          }))
        return emitOpError(
            "target level basis must be a proper subset of the input basis");
    }
  }
  return success();
}
LogicalResult ReinterpretScaleOp::verify() {
  auto in = getIn().getType(), out = getResult().getType();
  if (!sameIdentity(in, out) || !agreeIfKnown(in.getLevel(), out.getLevel()) ||
      in.getNcomp() != out.getNcomp())
    return emitOpError("must preserve ctx/keyset/level/ncomp");
  if (!validScale(getTargetScaleAttr()) ||
      !agreeIfKnown(getTargetScaleAttr(), out.getScale()))
    return emitOpError(
        "target_scale must equal the positive finite result scale bit-for-bit");
  return success();
}
LogicalResult BootstrapOp::verify() {
  auto in = getIn().getType(), out = getResult().getType();
  if (!sameIdentity(in, out) || getTargetLevelAttr().getInt() < 0 ||
      (out.getLevel() && *out.getLevel() != getTargetLevelAttr().getInt()) ||
      in.getNcomp() != 2 || out.getNcomp() != 2)
    return emitOpError("requires two-component ports, unchanged ctx/keyset and "
                       "result at target_level");
  // Reserved syntax only: Gate 1A rejects bootstraps without a validated
  // decomposition.
  return success();
}

LogicalResult RegionOp::verifyRegions() {
  if (!llvm::hasSingleElement(getBody()))
    return emitOpError("expected one nonempty body block");
  Block &block = getBody().front();
  if (!llvm::equal(getArgs().getTypes(), block.getArgumentTypes()))
    return emitOpError("entry argument types must match region operands");
  if (block.empty() || !isa<YieldOp>(block.back()))
    return emitOpError("body must terminate with fhe.yield");
  if (!llvm::equal(block.back().getOperandTypes(), getResultTypes()))
    return emitOpError("yield types must match region results");

  // Test dialect identity AND registration at every depth: an unknown op
  // named fhe.* is not a checked FHE primitive, nor is a pure foreign op.
  WalkResult walk = getBody().walk([&](Operation *op) {
    if (op->isRegistered() &&
        op->getDialect() == getOperation()->getDialect() &&
        isMemoryEffectFree(op))
      return WalkResult::advance();
    emitOpError("body requires registered side-effect-free FHE ops, got ")
        << op->getName();
    return WalkResult::interrupt();
  });
  return failure(walk.wasInterrupted());
}

LogicalResult CustomCallOp::verifyRouteB(Operation *module) {
  auto research = module->getAttrOfType<BoolAttr>("hefra.research_opaque");
  if (!research || !research.getValue())
    return emitOpError(
        "requires module authorization hefra.research_opaque = true");
  auto hash = (*this)->getAttrOfType<StringAttr>("contract_sha256");
  if (!hash || !isSha256(hash.getValue()))
    return emitOpError("requires a 64-lowercase-hex contract_sha256");
  if (getOutputs().empty())
    return emitOpError("Route B requires at least one ciphertext result");
  return success();
}

LogicalResult CustomCallOp::verify() {
  // A semantic contract may change level, ncomp and scale, not silently mix
  // cryptographic identities. Plaintexts have no keyset.
  FlatSymbolRefAttr ctx, keyset;
  auto checkPort = [&](Type type) {
    FlatSymbolRefAttr portCtx;
    if (auto ct = dyn_cast<CtType>(type)) {
      if (keyset && keyset != ct.getKeyset())
        return false;
      keyset = ct.getKeyset();
      portCtx = ct.getCtx();
    } else {
      portCtx = cast<PtType>(type).getCtx();
    }
    if (ctx && ctx != portCtx)
      return false;
    ctx = portCtx;
    return true;
  };
  if (!llvm::all_of(getOperandTypes(), checkPort) ||
      !llvm::all_of(getResultTypes(), checkPort))
    return emitOpError(
        "all ports must share a ctx and all ciphertexts a keyset");
  return success();
}

} // namespace hefra::fhe
