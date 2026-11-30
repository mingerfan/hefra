#include "hefra/Extension.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace {
class MarkModulePass final
    : public mlir::PassWrapper<MarkModulePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkModulePass)

  llvm::StringRef getArgument() const override { return "cse-demo-mark"; }
  llvm::StringRef getDescription() const override {
    return "Mark a module so callers can verify Hefra extension registration";
  }
  void runOnOperation() override {
    getOperation()->setAttr("hefra.marked", mlir::UnitAttr::get(&getContext()));
  }
};
} // namespace

HEFRA_REGISTER_PASSES(registry) { registry.add<MarkModulePass>(); }
