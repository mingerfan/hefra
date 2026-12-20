#include "hefra/Transforms/Passes.h"

#include "Fusion.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace hefra {
namespace {
struct ContractMaddPass final
    : PassWrapper<ContractMaddPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ContractMaddPass)
  ContractMaddPass() { mode = "auto"; }
  ContractMaddPass(const ContractMaddPass &other) : PassWrapper(other) {}

  Pass::Option<std::string> mode{*this, "mode"};
  Pass::Option<bool> report{*this, "report"};
  // A bare F0 pipeline must leave unplaced pointwise graphs alone. The
  // Stage 2 adapter also accepts fragments with two *absent* placements.
  Pass::Option<bool> allowUnplaced{*this, "allow-unplaced"};

  StringRef getArgument() const final { return "hefra-rns-contract-madd"; }
  StringRef getDescription() const final {
    return "Contract single-use modular products at their add consumers";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, flow::FlowDialect, rns::RNSDialect>();
  }

  LogicalResult initialize(MLIRContext *context) final {
    StringRef value = mode.getValue();
    if (value != "off" && value != "auto" && value != "static")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid mode '" << value
             << "'; expected off, auto or static";
    return success();
  }

  void runOnOperation() final {
    if (mode == "off")
      return markAllAnalysesPreserved();
    int64_t contracted = 0;
    for (Block &block : getOperation()) {
      for (auto add :
           llvm::make_early_inc_range(block.getOps<rns::PolyAddOp>())) {
        for (unsigned i : {0u, 1u}) {
          Value x = add->getOperand(i), y = add->getOperand(1 - i);
          auto mul = x.getDefiningOp<rns::PolyMulOp>();
          if (!mul || !x.hasOneUse() ||
              !stage2::localEdge(mul, add, allowUnplaced))
            continue;
          Value u = mul.getA(), v = mul.getB();
          Type type = add.getOut().getType();
          if (u.getType() != type || v.getType() != type ||
              x.getType() != type || y.getType() != type)
            continue;
          // Insert here, not at the mul: y may have been defined in between.
          OpBuilder b(add);
          auto madd = rns::PolyMaddOp::create(b, add.getLoc(), type, u, v, y);
          madd->setAttrs(add->getAttrs());
          add.getOut().replaceAllUsesWith(madd.getOut());
          add.erase();
          mul.erase();
          ++contracted;
          break; // For mul + mul the right product remains the addend.
        }
      }
    }
    if (report)
      stage2::reportCounts(getOperation(), {contracted});
  }
};
} // namespace

std::unique_ptr<Pass> createContractMaddPass() {
  return std::make_unique<ContractMaddPass>();
}
} // namespace hefra
