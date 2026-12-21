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
// Strategies see only legal choices, never a mutable FHE module. An empty
// answer is UNSAT; malformed proposals and pass failures are hard errors.
template <bool Fixed>
struct KeySwitchPass final
    : PassWrapper<KeySwitchPass<Fixed>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KeySwitchPass)
  KeySwitchPass() = default;
  KeySwitchPass(const KeySwitchPass &p)
      : PassWrapper<KeySwitchPass<Fixed>, OperationPass<ModuleOp>>(p) {}
  Pass::Option<int> primes{*this, "p-count", llvm::cl::init(0)};
  Pass::Option<int> width{*this, "digit-width", llvm::cl::init(0)};

  StringRef getArgument() const final {
    return Fixed ? "hefra-ks-fixed" : "hefra-ks-uniform";
  }
  StringRef getDescription() const final {
    return "Select the original or one explicit HYBRID scheme";
  }
  void runOnOperation() final {
    ModuleOp m = this->getOperation();
    Builder b(m.getContext());
    auto problem = m->getAttrOfType<DictionaryAttr>("hefra.keyswitch_problem");
    auto sites = problem ? problem.getAs<ArrayAttr>("sites") : ArrayAttr();
    if (!sites || problem.get("version") != b.getI64IntegerAttr(1) ||
        (Fixed ? primes != 0 || width != 0 : primes <= 0 || width <= 0)) {
      m.emitError("expected KeySwitch problem and legal strategy options");
      return this->signalPassFailure();
    }
    SmallVector<int64_t> indices;
    for (auto a : sites) {
      auto site = dyn_cast<DictionaryAttr>(a);
      auto choices = site ? site.getAs<ArrayAttr>("options") : ArrayAttr();
      if (!choices || choices.empty()) {
        m.emitError("missing KeySwitch choices");
        return this->signalPassFailure();
      }
      if (Fixed) {
        indices.push_back(0);
        continue;
      }
      auto it = llvm::find_if(choices, [&](Attribute opt) {
        auto d = dyn_cast<DictionaryAttr>(opt);
        return d && d.get("p_count") == b.getI64IntegerAttr(primes) &&
               d.get("digit_width") == b.getI64IntegerAttr(width);
      });
      if (it == choices.end()) {
        indices.clear();
        break;
      }
      indices.push_back(it - choices.begin());
    }
    m->setAttr("hefra.keyswitch_choice",
               b.getDictionaryAttr({
                   b.getNamedAttr("version", b.getI64IntegerAttr(1)),
                   b.getNamedAttr("indices", b.getI64ArrayAttr(indices)),
               }));
  }
};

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
                   {"hefra-ks-fixed",
                    []() -> std::unique_ptr<Pass> {
                      return std::make_unique<KeySwitchPass<true>>();
                    }},
                   {"hefra-ks-uniform",
                    []() -> std::unique_ptr<Pass> {
                      return std::make_unique<KeySwitchPass<false>>();
                    }},
                   {"convert-fhe-to-rns", createConvertFheToRnsPass},
                   {"hefra-verify-rns-artifact", createVerifyRnsArtifactPass},
                   {"hefra-flow-fuse-pointwise", createFlowFusePointwisePass},
                   {"hefra-rns-cancel-inverse", createCancelInversePass},
                   {"hefra-rns-contract-madd", createContractMaddPass},
                   {"hefra-flow-outline-ntt-crt", createOutlineNttCrtPass},
                   {"hefra-flow-outline-mac", createOutlineMacPass}});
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
