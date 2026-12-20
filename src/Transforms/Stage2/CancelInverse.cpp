#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace hefra {
namespace {
struct CancelInversePass final
    : PassWrapper<CancelInversePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CancelInversePass)
  CancelInversePass() = default;
  CancelInversePass(const CancelInversePass &other) : PassWrapper(other) {}

  Pass::Option<std::string> mode{*this, "mode", llvm::cl::init("auto")};

  StringRef getArgument() const final { return "hefra-rns-cancel-inverse"; }
  StringRef getDescription() const final {
    return "Validate the Stage 2 inverse NTT cancellation policy";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, rns::RNSDialect>();
  }

  // Validate before function dispatch, even on a module with no functions.
  LogicalResult initialize(MLIRContext *context) final {
    StringRef value = mode.getValue();
    if (value != "off" && value != "auto" && value != "on")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid mode '" << value
             << "'; expected off, auto or on";
    return success();
  }
  void runOnOperation() final { markAllAnalysesPreserved(); }
};
} // namespace

std::unique_ptr<Pass> createCancelInversePass() {
  return std::make_unique<CancelInversePass>();
}
} // namespace hefra
