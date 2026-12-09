#include "Lowering.h"

#include "hefra/Dialect/FHE/FHEDialect.h"

using namespace mlir;

namespace hefra::fhe_to_rns {
namespace {

struct LowerRescaleNext final : CiphertextPattern<fhe::RescaleNextOp> {
  using CiphertextPattern::CiphertextPattern;

  LogicalResult lowerParts(fhe::RescaleNextOp op, OpAdaptor args,
                           rns::CtType out, SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    Location loc = op.getLoc();
    auto src = cast<rns::CtType>(args.getIn().getType()).getBasis();
    auto dst = out.getBasis();
    bool last = src.getIds().drop_back() == dst.getIds();
    auto srcCoeff =
        rns::PolyType::get(r.getContext(), out.getCtx(), src, "coeff");
    auto dstCoeff =
        rns::PolyType::get(r.getContext(), out.getCtx(), dst, "coeff");
    auto ntt = nttPolyType(out);
    for (Value &part : parts) {
      part = rns::InttOp::create(r, loc, srcCoeff, part);
      if (last)
        part = rns::RescaleLastOp::create(r, loc, dstCoeff, part);
      else
        part = rns::RescaleBasisOp::create(r, loc, dstCoeff, part);
      part = rns::NttOp::create(r, loc, ntt, part);
    }
    return success();
  }
};

struct LowerModDrop final : CiphertextPattern<fhe::ModDropOp> {
  using CiphertextPattern::CiphertextPattern;

  LogicalResult lowerParts(fhe::ModDropOp op, OpAdaptor, rns::CtType out,
                           SmallVectorImpl<Value> &parts,
                           ConversionPatternRewriter &r) const final {
    auto ntt = nttPolyType(out);
    for (Value &part : parts)
      part =
          rns::DropLimbsOp::create(r, op.getLoc(), ntt, part, out.getBasis());
    return success();
  }
};

struct LowerReinterpretScale final
    : CiphertextPattern<fhe::ReinterpretScaleOp> {
  using CiphertextPattern::CiphertextPattern;

  LogicalResult lowerParts(fhe::ReinterpretScaleOp, OpAdaptor, rns::CtType,
                           SmallVectorImpl<Value> &,
                           ConversionPatternRewriter &) const final {
    // Only the packed ciphertext's scale changes, never its polynomial parts.
    return success();
  }
};

} // namespace

void populateLevelAndScalePatterns(RewritePatternSet &patterns,
                                   const TypeConverter &types) {
  patterns.add<LowerRescaleNext, LowerModDrop, LowerReinterpretScale>(
      types, patterns.getContext());
}

} // namespace hefra::fhe_to_rns
