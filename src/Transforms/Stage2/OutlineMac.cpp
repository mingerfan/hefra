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
struct OutlineMacPass final
    : PassWrapper<OutlineMacPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OutlineMacPass)
  OutlineMacPass() = default;
  OutlineMacPass(const OutlineMacPass &other) : PassWrapper(other) {}

  Pass::Option<int> width{*this, "width", llvm::cl::init(8)};

  StringRef getArgument() const final { return "hefra-flow-outline-mac"; }
  StringRef getDescription() const final {
    return "Validate the Stage 2 MAC outlining width";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, func::FuncDialect, flow::FlowDialect,
                    rns::RNSDialect>();
  }

  LogicalResult initialize(MLIRContext *context) final {
    if (width != 0 && width != 4 && width != 8)
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid width " << width.getValue()
             << "; expected 0 (off), 4 or 8";
    return success();
  }
  void runOnOperation() final { markAllAnalysesPreserved(); }
};
} // namespace

std::unique_ptr<Pass> createOutlineMacPass() {
  return std::make_unique<OutlineMacPass>();
}
} // namespace hefra
