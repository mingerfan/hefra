#include "hefra/Extension.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"

namespace {
// L2 uses MLIR's registered operation API; it does not need private generated
// dialect headers from the compiler's build tree.
bool isOp(mlir::Operation *op, llvm::StringRef name) {
  return op && op->getName().isRegistered() &&
         op->getName().getStringRef() == name;
}

struct NegOptPass final
    : mlir::PassWrapper<NegOptPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NegOptPass)

  llvm::StringRef getArgument() const final {
    return "bench-single-track-neg-opt-fold";
  }
  llvm::StringRef getDescription() const final {
    return "Cancel FHE double negation and subtract a negated addend";
  }
  void runOnOperation() final {
    // Do not erase evidence of ill-typed neg/add before the structural gate.
    if (mlir::failed(mlir::verify(getOperation())))
      return signalPassFailure();

    getOperation().walk<mlir::WalkOrder::PostOrder>([](mlir::Operation *op) {
      bool cancel = isOp(op, "fhe.neg");
      if (!cancel && !isOp(op, "fhe.add"))
        return;
      auto *inner = op->getOperand(cancel ? 0 : 1).getDefiningOp();
      if (!isOp(inner, "fhe.neg"))
        return;
      mlir::Value replacement = inner->getOperand(0);
      if (!cancel) {
        mlir::OpBuilder builder(op);
        mlir::OperationState sub(op->getLoc(), "fhe.sub");
        sub.addOperands({op->getOperand(0), replacement});
        sub.addTypes(op->getResultTypes()); // Includes zero-extended sums.
        sub.addAttributes(op->getAttrs());
        replacement = builder.create(sub)->getResult(0);
      }
      op->getResult(0).replaceAllUsesWith(replacement);
      op->erase();
      if (inner->use_empty())
        inner->erase();
    });
  }
};
} // namespace

HEFRA_REGISTER_PASSES(registry) { registry.add<NegOptPass>(); }
