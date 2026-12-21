// Derived from: benchmarks/ckks_bootstrap/BootstrapChain.cpp
// Keep only the fixed Q43 real K17 proposal; never rewrite the private graph.
#include "hefra/Extension.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
class RealRefresh final
    : public PassWrapper<RealRefresh, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RealRefresh)
  llvm::StringRef getArgument() const override {
    return "bench-resnet20-native-real-k17";
  }
  llvm::StringRef getDescription() const override {
    return "Propose Q43 S2C-first K17 real projection at Q6";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto phase = module->getAttrOfType<StringAttr>("hefra.bootstrap_phase");
    if (phase && phase.getValue() == "rewrite")
      return;
    if (!phase || phase.getValue() != "propose") {
      module.emitError("expected a bootstrap strategy phase");
      return signalPassFailure();
    }
    Builder b(&getContext());
    module->setAttr("hefra.bootstrap_proposal", b.getDictionaryAttr({
        b.getNamedAttr("version", b.getI64IntegerAttr(1)),
        b.getNamedAttr("template", b.getStringAttr("s2c_q43_real_k17")),
        b.getNamedAttr("input_level", b.getI64IntegerAttr(3)),
        b.getNamedAttr("max_abs_input", b.getF64FloatAttr(1.0)),
    }));
  }
};
} // namespace

HEFRA_REGISTER_PASSES(registry) { registry.add<RealRefresh>(); }
