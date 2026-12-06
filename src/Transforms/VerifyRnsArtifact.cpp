#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"

namespace hefra {
namespace {
class VerifyRnsArtifactPass final
    : public mlir::PassWrapper<VerifyRnsArtifactPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyRnsArtifactPass)

  llvm::StringRef getArgument() const override {
    return "hefra-verify-rns-artifact";
  }
  llvm::StringRef getDescription() const override {
    return "Verify Stage 1 RNS operations and research authorization (Gate 1B)";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    auto research =
        module->getAttrOfType<mlir::BoolAttr>("hefra.research_opaque");
    auto policy = module.walk([&](mlir::Operation *op) {
      auto name = op->getName();
      auto dialect = name.getDialectNamespace();
      if (!name.isRegistered() ||
          (dialect != "builtin" && dialect != "func" && dialect != "rns")) {
        op->emitOpError("is not on the Stage 1 whitelist (registered builtin, "
                        "func and rns operations only)");
        return mlir::WalkResult::interrupt();
      }
      if (mlir::isa<rns::OpaqueCallOp>(op) &&
          !(research && research.getValue())) {
        op->emitOpError(
            "requires module authorization hefra.research_opaque = true");
        return mlir::WalkResult::interrupt();
      }
      // Signatures (even of declarations) and unused SSA values are part of
      // the artifact too. Ordered prime IDs need not be numerically sorted.
      mlir::AttrTypeWalker ports;
      ports.addWalk([&](mlir::Type t) -> mlir::WalkResult {
        auto ns = t.getDialect().getNamespace();
        if ((ns != "builtin" && ns != "rns") || mlir::isa<mlir::OpaqueType>(t))
          return op->emitOpError("non-Stage 1 type: ") << t;
        return mlir::WalkResult::advance();
      });
      ports.addWalk([&](rns::BasisAttr basis) -> mlir::WalkResult {
        return basis.verify([&] { return op->emitOpError(); }, basis.getIds());
      });
      ports.addWalk([&](rns::EvkType key) -> mlir::WalkResult {
        return key.verify([&] { return op->emitOpError(); }, key.getCtx(),
                          key.getKeyset(), key.getKind(), key.getGaloisElt(),
                          key.getSrc(), key.getDst(), key.getBasis(),
                          key.getActiveDigits());
      });
      for (mlir::Type type : op->getResultTypes())
        if (ports.walk(type).wasInterrupted())
          return mlir::WalkResult::interrupt();
      for (mlir::Region &region : op->getRegions())
        for (mlir::Block &block : region)
          for (mlir::Type type : block.getArgumentTypes())
            if (ports.walk(type).wasInterrupted())
              return mlir::WalkResult::interrupt();
      return ports.walk(op->getAttrDictionary());
    });

    // Replay ODS constraints and the RNS dialect's domain, ordered basis and
    // digit/EVK verifiers, even when pass-manager verification is disabled.
    if (policy.wasInterrupted() || mlir::failed(mlir::verify(module)))
      return signalPassFailure();
    markAllAnalysesPreserved();
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createVerifyRnsArtifactPass() {
  return std::make_unique<VerifyRnsArtifactPass>();
}
} // namespace hefra
