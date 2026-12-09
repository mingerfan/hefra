#include "Lowering.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace hefra::fhe_to_rns {

Type convertResultType(Operation *op, const TypeConverter &types) {
  Type out = types.convertType(op->getResult(0).getType());
  if (!out)
    op->emitOpError(
        "result is unplanned or its level is outside basis_at_level");
  return out;
}

rns::PolyType nttPolyType(rns::CtType ct) {
  return rns::PolyType::get(ct.getContext(), ct.getCtx(), ct.getBasis(), "ntt");
}

SmallVector<Value> unpackCiphertext(Value value, Location loc,
                                    ConversionPatternRewriter &rewriter) {
  if (auto pack = value.getDefiningOp<rns::CtPackOp>())
    return llvm::to_vector(pack.getParts());
  auto ct = cast<rns::CtType>(value.getType());
  SmallVector<Type> types(ct.getNcomp(), nttPolyType(ct));
  ValueRange parts =
      rns::CtUnpackOp::create(rewriter, loc, types, value).getParts();
  return llvm::to_vector(parts);
}

} // namespace hefra::fhe_to_rns
