#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace hefra {
namespace {
struct OutlineNttCrtPass final
    : PassWrapper<OutlineNttCrtPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OutlineNttCrtPass)
  OutlineNttCrtPass() = default;
  OutlineNttCrtPass(const OutlineNttCrtPass &other) : PassWrapper(other) {}

  Pass::Option<std::string> modDown{*this, "mod-down", llvm::cl::init("auto")};
  Pass::Option<std::string> rescale{*this, "rescale", llvm::cl::init("auto")};

  StringRef getArgument() const final { return "hefra-flow-outline-ntt-crt"; }
  StringRef getDescription() const final {
    return "Validate the Stage 2 NTT-CRT outlining policy";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, func::FuncDialect, flow::FlowDialect,
                    rns::RNSDialect>();
  }

  LogicalResult initialize(MLIRContext *context) final {
    StringRef down = modDown.getValue();
    if (down != "off" && down != "auto" && down != "plain" && down != "add")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid mod-down '" << down
             << "'; expected off, auto, plain or add";
    StringRef scale = rescale.getValue();
    if (scale != "off" && scale != "auto" && scale != "last")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid rescale '" << scale
             << "'; expected off, auto or last";
    return success();
  }
  void runOnOperation() final { markAllAnalysesPreserved(); }
};
} // namespace

std::unique_ptr<Pass> createOutlineNttCrtPass() {
  return std::make_unique<OutlineNttCrtPass>();
}
} // namespace hefra
