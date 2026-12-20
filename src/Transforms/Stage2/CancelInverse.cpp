#include "hefra/Transforms/Passes.h"

#include "Fusion.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace hefra {
namespace {
// INTT(NTT(x)) canonicalizes residues. A bare argument, cast or external
// result is not a range proof, even when its polynomial type matches.
bool canonical(Value x) {
  return isa_and_nonnull<
      rns::RescaleLastOp, rns::RescaleBasisOp, rns::ModDownOp, rns::ModUpOp,
      rns::ModRaiseOp, rns::InttOp, rns::CtUnpackOp, rns::DropLimbsOp,
      rns::PolyAddOp, rns::PolySubOp, rns::PolyMulOp, rns::PolyMaddOp,
      rns::PolyNegOp, rns::AutomorphismOp, rns::ModReduceOp>(x.getDefiningOp());
}

struct CancelInversePass final
    : PassWrapper<CancelInversePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CancelInversePass)
  CancelInversePass() { mode = "auto"; }
  CancelInversePass(const CancelInversePass &other) : PassWrapper(other) {}

  Pass::Option<std::string> mode{*this, "mode"};
  Pass::Option<bool> report{*this, "report"};

  StringRef getArgument() const final { return "hefra-rns-cancel-inverse"; }
  StringRef getDescription() const final {
    return "Bypass verified canonical NTT -> INTT edges in SSA order";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, flow::FlowDialect, rns::RNSDialect>();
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

  void runOnOperation() final {
    if (mode == "off")
      return markAllAnalysesPreserved();
    int64_t pairs = 0, bypasses = 0;
    for (Block &block : getOperation()) {
      // Erase only the current consumer and possibly its earlier producer.
      // Later consumers therefore observe updated sources, not a fixed point.
      for (auto inv : llvm::make_early_inc_range(block.getOps<rns::InttOp>())) {
        auto ntt = inv.getInput().getDefiningOp<rns::NttOp>();
        if (!ntt || !stage2::localEdge(ntt, inv))
          continue;
        Value src = ntt.getInput();
        if (!canonical(src) || src.getType() != inv.getOut().getType() ||
            !stage2::transformTypes(src.getType(), ntt.getOut().getType()))
          continue;
        inv.getOut().replaceAllUsesWith(src);
        inv.erase();
        if (ntt.use_empty()) {
          ntt.erase();
          ++pairs;
        } else {
          ++bypasses;
        }
      }
    }
    if (report)
      stage2::reportCounts(getOperation(), {pairs, bypasses});
  }
};
} // namespace

std::unique_ptr<Pass> createCancelInversePass() {
  return std::make_unique<CancelInversePass>();
}
} // namespace hefra
