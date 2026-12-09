#include "Lowering.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "llvm/ADT/STLExtras.h"

#include <type_traits>

using namespace mlir;

namespace hefra::fhe_to_rns {
namespace {

template <typename Op, typename PolyOp>
struct LowerSum final : CiphertextPattern<Op> {
  using CiphertextPattern<Op>::CiphertextPattern;

  LogicalResult lowerParts(Op op, typename Op::Adaptor args, rns::CtType,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    Location loc = op.getLoc();
    auto rhs = unpackCiphertext(args.getRhs(), loc, r);
    // Missing high components are zero. In particular a larger RHS
    // contributes *negated* high parts to a subtraction introduced by L2.
    for (auto [i, b] : llvm::enumerate(rhs)) {
      if (i < parts.size()) {
        parts[i] = PolyOp::create(r, loc, parts[i], b);
        continue;
      }
      if constexpr (std::is_same_v<PolyOp, rns::PolySubOp>)
        b = rns::PolyNegOp::create(r, loc, b);
      parts.push_back(b);
    }
    return success();
  }
};

struct LowerNeg final : CiphertextPattern<fhe::NegOp> {
  using CiphertextPattern::CiphertextPattern;

  LogicalResult lowerParts(fhe::NegOp op, OpAdaptor, rns::CtType,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    for (Value &part : parts)
      part = rns::PolyNegOp::create(r, op.getLoc(), part);
    return success();
  }
};

template <typename Op, typename PolyOp>
struct LowerPlainArithmetic final : CiphertextPattern<Op> {
  using CiphertextPattern<Op>::CiphertextPattern;

  LogicalResult lowerParts(Op op, typename Op::Adaptor args, rns::CtType out,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    Location loc = op.getLoc();
    Value pt = rns::PtUnpackOp::create(r, loc, nttPolyType(out), args.getPt());
    if constexpr (std::is_same_v<PolyOp, rns::PolyMulOp>) {
      for (Value &part : parts)
        part = PolyOp::create(r, loc, part, pt);
    } else {
      parts[0] = PolyOp::create(r, loc, parts[0], pt);
    }
    return success();
  }
};

template <typename Op> struct LowerProduct final : CiphertextPattern<Op> {
  using CiphertextPattern<Op>::CiphertextPattern;

  LogicalResult lowerParts(Op op, typename Op::Adaptor args, rns::CtType,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    Location loc = op.getLoc();
    SmallVector<Value> rhs;
    if constexpr (std::is_same_v<Op, fhe::SquareOp>)
      rhs.assign(parts);
    else
      rhs = unpackCiphertext(args.getRhs(), loc, r);
    Value cross = rns::PolyMulOp::create(r, loc, parts[1], rhs[0]);
    parts.assign({rns::PolyMulOp::create(r, loc, parts[0], rhs[0]),
                  rns::PolyMaddOp::create(r, loc, parts[0], rhs[1], cross),
                  rns::PolyMulOp::create(r, loc, parts[1], rhs[1])});
    return success();
  }
};

} // namespace

void populateArithmeticPatterns(RewritePatternSet &patterns,
                                const TypeConverter &types) {
  patterns.add<LowerSum<fhe::AddOp, rns::PolyAddOp>,
               LowerSum<fhe::SubOp, rns::PolySubOp>, LowerNeg,
               LowerPlainArithmetic<fhe::AddPlainOp, rns::PolyAddOp>,
               LowerPlainArithmetic<fhe::SubPlainOp, rns::PolySubOp>,
               LowerPlainArithmetic<fhe::MulPlainOp, rns::PolyMulOp>,
               LowerProduct<fhe::MulOp>, LowerProduct<fhe::SquareOp>>(
      types, patterns.getContext());
}

} // namespace hefra::fhe_to_rns
