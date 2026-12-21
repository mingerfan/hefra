#include "hefra/Extension.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"

using namespace mlir;

namespace {
// Share prefixes only within a block: every cached result dominates its reuse.
void chainRotations(Block &block) {
  llvm::DenseMap<Value, llvm::SmallVector<Value, 4>> prefixes;
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (op.getName().getStringRef() != "fhe.rotate")
      continue;
    int64_t step = op.getAttrOfType<IntegerAttr>("step").getInt();
    if (step <= 0)
      continue;

    Value source = op.getOperand(0);
    auto &prefix = prefixes[source];
    if (step == 1) {
      if (prefix.empty())
        prefix.push_back(op.getResult(0));
      continue;
    }

    OpBuilder builder(&op);
    while (prefix.size() < static_cast<size_t>(step)) {
      Operation *unit = builder.clone(op);
      unit->setOperand(0, prefix.empty() ? source : prefix.back());
      unit->setAttr("step", builder.getI32IntegerAttr(1));
      prefix.push_back(unit->getResult(0));
    }
    op.getResult(0).replaceAllUsesWith(prefix[step - 1]);
    op.erase();
  }
}

class BootstrapChainPass final
    : public PassWrapper<BootstrapChainPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BootstrapChainPass)

  BootstrapChainPass() = default;
  BootstrapChainPass(const BootstrapChainPass &other) : PassWrapper(other) {}

  llvm::StringRef getArgument() const override {
    return "bench-ckks-bootstrap-chain";
  }
  llvm::StringRef getDescription() const override {
    return "Share unit-step rotation chains in the dense CKKS bootstrap";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto phase = module->getAttrOfType<StringAttr>("hefra.bootstrap_phase");
    if (phase && phase.getValue() == "propose") {
      Builder b(&getContext());
      auto templateName = sse ? (radix2 ? "sse_radix2" : "sse_dense")
                              : (radix2 ? "radix2" : "dense");
      auto proposal = b.getDictionaryAttr({
          b.getNamedAttr("version", b.getI64IntegerAttr(1)),
          b.getNamedAttr("template", b.getStringAttr(templateName)),
          b.getNamedAttr("max_abs_input", b.getF64FloatAttr(1.0)),
      });
      module->setAttr("hefra.bootstrap_proposal", proposal);
      return;
    }
    if (!phase || phase.getValue() != "rewrite") {
      module.emitError("expected hefra.bootstrap_phase 'propose' or 'rewrite'");
      return signalPassFailure();
    }
    if (chain && !radix2)
      module.walk([](Block *block) { chainRotations(*block); });
  }

private:
  Pass::Option<bool> sse{*this, "sse", llvm::cl::init(false),
                         llvm::cl::desc("Request the pinned Q2 sparse lift")};
  Pass::Option<bool> radix2{
      *this, "radix2", llvm::cl::init(false),
      llvm::cl::desc("Use radix2 instead of dense chains")};
  Pass::Option<bool> chain{*this, "chain", llvm::cl::init(true),
                           llvm::cl::desc("Chain positive rotations by one")};
};

// S2C-first is a two-sided template. Keep the exact FHE expression; in
// particular this is not the old projection-to-bottom chain proposal.
class S2CFirstPass final
    : public PassWrapper<S2CFirstPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(S2CFirstPass)
  S2CFirstPass() = default;
  S2CFirstPass(const S2CFirstPass &other) : PassWrapper(other) {}
  llvm::StringRef getArgument() const override {
    return "bench-ckks-bootstrap-s2c";
  }
  llvm::StringRef getDescription() const override {
    return "Propose full-complex Q34/P9 S2C-first with pinned H32 lift";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto phase = module->getAttrOfType<StringAttr>("hefra.bootstrap_phase");
    if (!phase || (recovery != 128 && recovery != 512)) {
      module.emitError("expected a bootstrap phase and recovery=128 or 512");
      return signalPassFailure();
    }
    if (phase.getValue() == "rewrite")
      return;
    if (phase.getValue() != "propose") {
      module.emitError("invalid bootstrap strategy phase");
      return signalPassFailure();
    }
    Builder b(&getContext());
    module->setAttr(
        "hefra.bootstrap_proposal",
        b.getDictionaryAttr({
            b.getNamedAttr("version", b.getI64IntegerAttr(1)),
            b.getNamedAttr(
                "template",
                b.getStringAttr(recovery == 128 ? "s2c_q34_r128" : "s2c_q34")),
            b.getNamedAttr("input_level", b.getI64IntegerAttr(3)),
            b.getNamedAttr("max_abs_input", b.getF64FloatAttr(1.0)),
        }));
  }

private:
  Pass::Option<int> recovery{*this, "recovery", llvm::cl::init(512),
                             llvm::cl::desc("K17/R512 or historical K16/R128")};
};

// Explicit Re(x) projection, never a replacement for complex identity.
class RealS2CFirstPass final
    : public PassWrapper<RealS2CFirstPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RealS2CFirstPass)
  RealS2CFirstPass() = default;
  RealS2CFirstPass(const RealS2CFirstPass &other) : PassWrapper(other) {}
  llvm::StringRef getArgument() const override {
    return "bench-ckks-bootstrap-s2c-real";
  }
  llvm::StringRef getDescription() const override {
    return "Propose Q43/P11 or P12 single-real-branch refresh";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto phase = module->getAttrOfType<StringAttr>("hefra.bootstrap_phase");
    if (!phase || (k != 12 && k != 17)) {
      module.emitError("expected a bootstrap phase and k=12 or 17");
      return signalPassFailure();
    }
    if (phase.getValue() == "rewrite")
      return;
    if (phase.getValue() != "propose") {
      module.emitError("invalid bootstrap strategy phase");
      return signalPassFailure();
    }
    Builder b(&getContext());
    module->setAttr(
        "hefra.bootstrap_proposal",
        b.getDictionaryAttr({
            b.getNamedAttr("version", b.getI64IntegerAttr(1)),
            b.getNamedAttr("template",
                           b.getStringAttr(k == 12 ? "s2c_q43_real_k12"
                                                   : "s2c_q43_real_k17")),
            b.getNamedAttr("input_level", b.getI64IntegerAttr(3)),
            b.getNamedAttr("max_abs_input", b.getF64FloatAttr(1.0)),
        }));
  }

private:
  Pass::Option<int> k{
      *this, "k", llvm::cl::init(17),
      llvm::cl::desc("K17/D30 or experimental K12/D22 with carry tails")};
};
} // namespace

namespace HEFRA_EXT_NAMESPACE {
void addKeySwitchPasses(hefra::ext::detail::PassRegistrar &registry);
}

HEFRA_REGISTER_PASSES(registry) {
  registry.add<BootstrapChainPass>();
  registry.add<S2CFirstPass>();
  registry.add<RealS2CFirstPass>();
  HEFRA_EXT_NAMESPACE::addKeySwitchPasses(registry);
}
