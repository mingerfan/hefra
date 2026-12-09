#include "Lowering.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/IR/BuiltinOps.h"

#include <limits>
#include <string>

using namespace mlir;

namespace hefra::fhe_to_rns {
namespace {

struct LowerConstRaw final : OpConversionPattern<fhe::ConstRawOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(fhe::ConstRawOp op, OpAdaptor,
                                ConversionPatternRewriter &r) const final {
    auto out = convertResultType(op, *getTypeConverter());
    if (!out)
      return failure();
    int64_t n = op.getShape().front();
    if (n > std::numeric_limits<int64_t>::max() / 8)
      return op.emitOpError("raw_ref byte_len exceeds i64");
    r.replaceOpWithNewOp<rns::RawRefOp>(op, out, op.getRawId(), op.getSha256(),
                                        op.getShape(), "f64", n * 8);
    return success();
  }
};

struct LowerEncode final : OpConversionPattern<fhe::EncodeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(fhe::EncodeOp op, OpAdaptor args,
                                ConversionPatternRewriter &r) const final {
    auto out = convertResultType(op, *getTypeConverter());
    if (!out)
      return failure();
    r.replaceOpWithNewOp<rns::EncodeCkksOp>(op, out, args.getRaw());
    return success();
  }
};

struct LowerCustomCall final : OpConversionPattern<fhe::CustomCallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(fhe::CustomCallOp op, OpAdaptor args,
                                ConversionPatternRewriter &r) const final {
    if (failed(op.verifyRouteB(op->getParentOfType<ModuleOp>())))
      return failure();
    SmallVector<Type> outputs;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(), outputs)))
      return op.emitOpError("cannot convert unplanned or out-of-range result");
    auto callee = op.getCallee();
    std::string name = callee.getRootReference().getValue().str();
    for (auto nested : callee.getNestedReferences())
      name += ("::" + nested.getValue()).str();
    r.replaceOpWithNewOp<rns::OpaqueCallOp>(
        op, outputs, args.getArgs(), r.getStringAttr(name),
        op->getAttrOfType<StringAttr>("contract_sha256"), op.getParamsAttr());
    return success();
  }
};

} // namespace

void populateBoundaryPatterns(RewritePatternSet &patterns,
                              const TypeConverter &types) {
  patterns.add<LowerConstRaw, LowerEncode, LowerCustomCall>(
      types, patterns.getContext());
}

} // namespace hefra::fhe_to_rns
