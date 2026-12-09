#pragma once

#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Transforms/DialectConversion.h"

namespace hefra::fhe_to_rns {

void populateArithmeticPatterns(mlir::RewritePatternSet &patterns,
                                const mlir::TypeConverter &types);
void populateLevelAndScalePatterns(mlir::RewritePatternSet &patterns,
                                   const mlir::TypeConverter &types);
void populateKeySwitchPatterns(mlir::RewritePatternSet &patterns,
                               const mlir::TypeConverter &types,
                               mlir::DictionaryAttr spec);
void populateBoundaryPatterns(mlir::RewritePatternSet &patterns,
                              const mlir::TypeConverter &types);

mlir::Type convertResultType(mlir::Operation *op,
                             const mlir::TypeConverter &types);
rns::PolyType nttPolyType(rns::CtType ct);
llvm::SmallVector<mlir::Value>
unpackCiphertext(mlir::Value value, mlir::Location loc,
                 mlir::ConversionPatternRewriter &rewriter);

// Component-wise rules share the unpack/repack path. The first remapped
// operand is the ciphertext whose parts the concrete rule updates.
template <typename Op>
class CiphertextPattern : public mlir::OpConversionPattern<Op> {
public:
  using Base = mlir::OpConversionPattern<Op>;
  using Base::Base;
  using typename Base::OpAdaptor;

  mlir::LogicalResult
  matchAndRewrite(Op op, OpAdaptor args,
                  mlir::ConversionPatternRewriter &rewriter) const final {
    auto type = convertResultType(op, *this->getTypeConverter());
    if (!type)
      return mlir::failure();
    auto out = mlir::cast<rns::CtType>(type);
    auto parts =
        unpackCiphertext(args.getOperands().front(), op.getLoc(), rewriter);
    if (mlir::failed(lowerParts(op, args, out, parts, rewriter)))
      return mlir::failure();
    rewriter.replaceOpWithNewOp<rns::CtPackOp>(op, out, parts);
    return mlir::success();
  }

private:
  virtual mlir::LogicalResult
  lowerParts(Op op, OpAdaptor args, rns::CtType out,
             llvm::SmallVectorImpl<mlir::Value> &parts,
             mlir::ConversionPatternRewriter &rewriter) const = 0;
};

} // namespace hefra::fhe_to_rns
