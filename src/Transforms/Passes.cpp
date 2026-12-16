#include "hefra/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

#include "PassRegistration.inc"

using namespace mlir;

namespace hefra {
namespace {
// The checked template is instantiated by Stage 1 with the actual site
// scale. Like an extension, a builtin sees only a disposable proposal or
// a private post-lift module, never the application module.
template <bool Radix2>
struct BootstrapPass final
    : PassWrapper<BootstrapPass<Radix2>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BootstrapPass)
  BootstrapPass() = default;
  BootstrapPass(const BootstrapPass &p)
      : PassWrapper<BootstrapPass<Radix2>, OperationPass<ModuleOp>>(p) {}
  Pass::Option<int> inputLevel{*this, "input-level", llvm::cl::init(0)};
  Pass::Option<double> bound{*this, "max-abs-input", llvm::cl::init(1.)};

  StringRef getArgument() const final {
    return Radix2 ? "hefra-bootstrap-radix2" : "hefra-bootstrap-dense";
  }
  StringRef getDescription() const final {
    return "Propose a full-slot CKKS refresh template";
  }
  void runOnOperation() final {
    ModuleOp m = this->getOperation();
    auto phase = m->getAttrOfType<StringAttr>("hefra.bootstrap_phase");
    if (phase && phase.getValue() == "rewrite")
      return;
    if (!phase || phase.getValue() != "propose") {
      m.emitError("expected isolated bootstrap strategy module");
      return this->signalPassFailure();
    }
    Builder b(m.getContext());
    m->setAttr(
        "hefra.bootstrap_proposal",
        b.getDictionaryAttr({
            b.getNamedAttr("version", b.getI64IntegerAttr(1)),
            b.getNamedAttr("template",
                           b.getStringAttr(Radix2 ? "radix2" : "dense")),
            b.getNamedAttr("input_level", b.getI64IntegerAttr(inputLevel)),
            b.getNamedAttr("max_abs_input", b.getF64FloatAttr(bound)),
        }));
  }
};
} // namespace

llvm::Error registerPasses() {
  static const std::string registrationError = []() -> std::string {
    auto passes = llvm::to_vector(generated::upstreamPasses);
    passes.append({{"hefra-verify-fhe-crypto-contract",
                    createVerifyFheCryptoContractPass},
                   {"hefra-bootstrap-dense",
                    []() -> std::unique_ptr<Pass> {
                      return std::make_unique<BootstrapPass<false>>();
                    }},
                   {"hefra-bootstrap-radix2",
                    []() -> std::unique_ptr<Pass> {
                      return std::make_unique<BootstrapPass<true>>();
                    }},
                   {"convert-fhe-to-rns", createConvertFheToRnsPass},
                   {"hefra-verify-rns-artifact", createVerifyRnsArtifactPass},
                   {"hefra-flow-fuse-pointwise", createFlowFusePointwisePass}});
    llvm::StringSet<> seen;
    for (const auto &entry : passes) {
      if (entry.create()->getArgument() != entry.name)
        return std::string("Pass registration mismatch: ") + entry.name;
      if (!seen.insert(entry.name).second || PassInfo::lookup(entry.name) ||
          PassPipelineInfo::lookup(entry.name))
        return std::string("Pass registration conflict: ") + entry.name;
    }
    // Accept the hefra-prefixed pipeline spelling without registering the
    // same Pass TypeID twice. Existing pipelines keep convert-fhe-to-rns.
    constexpr StringLiteral lower = "hefra-convert-fhe-to-rns";
    if (!seen.insert(lower).second || PassInfo::lookup(lower) ||
        PassPipelineInfo::lookup(lower))
      return std::string("Pass registration conflict: ") + lower.str();
    for (const auto &entry : passes)
      mlir::registerPass(entry.create);
    PassPipelineRegistration<>(
        lower, "Lower CKKS arithmetic to RNS SSA",
        [](OpPassManager &pm) { pm.addPass(createConvertFheToRnsPass()); });
    return {};
  }();
  if (!registrationError.empty())
    return llvm::createStringError(std::make_error_code(std::errc::io_error),
                                   registrationError);
  return llvm::Error::success();
}

} // namespace hefra
