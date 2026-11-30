#include "MarkModule.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

namespace hefra {
namespace {
class MarkModulePass final
    : public mlir::PassWrapper<MarkModulePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkModulePass)

  llvm::StringRef getArgument() const override { return "hefra-mark"; }
  llvm::StringRef getDescription() const override {
    return "Mark a module so callers can verify Hefra pass registration";
  }
  void runOnOperation() override {
    getOperation()->setAttr("hefra.marked", mlir::UnitAttr::get(&getContext()));
  }
};
} // namespace

void registerMarkModulePass() { mlir::PassRegistration<MarkModulePass>(); }
} // namespace hefra
