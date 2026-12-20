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
struct ContractMaddPass final
    : PassWrapper<ContractMaddPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ContractMaddPass)
  ContractMaddPass() = default;
  ContractMaddPass(const ContractMaddPass &other) : PassWrapper(other) {}

  Pass::Option<std::string> mode{*this, "mode", llvm::cl::init("auto")};

  StringRef getArgument() const final { return "hefra-rns-contract-madd"; }
  StringRef getDescription() const final {
    return "Validate the Stage 2 RNS multiply-add contraction policy";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, rns::RNSDialect>();
  }

  LogicalResult initialize(MLIRContext *context) final {
    StringRef value = mode.getValue();
    if (value != "off" && value != "auto" && value != "static")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid mode '" << value
             << "'; expected off, auto or static";
    return success();
  }
  void runOnOperation() final { markAllAnalysesPreserved(); }
};
} // namespace

std::unique_ptr<Pass> createContractMaddPass() {
  return std::make_unique<ContractMaddPass>();
}
} // namespace hefra
