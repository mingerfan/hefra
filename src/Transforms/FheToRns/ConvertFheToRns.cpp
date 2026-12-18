#include "hefra/Transforms/Passes.h"

#include "Lowering.h"
#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace hefra {
namespace {
// FHE ports have an implicit NTT domain. Resolve their level through the
// actual catalogue; a level is neither a prime ID nor a limb count.
struct PortConverter : TypeConverter {
  PortConverter(ArrayRef<rns::BasisAttr> bases) {
    addConversion([](Type t) { return t; });
    auto basisFor = [bases](auto t) -> rns::BasisAttr {
      auto level = t.getLevel();
      if (!t.getScale() || !level ||
          static_cast<size_t>(*level) >= bases.size())
        return {};
      return bases[*level];
    };
    addConversion([basisFor](fhe::CtType t) -> Type {
      if (auto b = basisFor(t))
        return rns::CtType::get(t.getContext(), t.getCtx(), t.getKeyset(), b,
                                t.getNcomp(), "ntt", t.getScale());
      return {};
    });
    addConversion([basisFor](fhe::PtType t) -> Type {
      if (auto b = basisFor(t))
        return rns::PtType::get(t.getContext(), t.getCtx(), b, "ntt",
                                t.getScale());
      return {};
    });
  }
};

struct ConvertFheToRnsPass final
    : PassWrapper<ConvertFheToRnsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertFheToRnsPass)
  StringRef getArgument() const final { return "convert-fhe-to-rns"; }
  StringRef getDescription() const final {
    return "Lower planned CKKS primitives to component-wise RNS SSA";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<rns::RNSDialect>();
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto context =
        module->getAttrOfType<fhe::CryptoContextAttr>("fhe.crypto_context");
    if (!context) {
      module.emitError("conversion requires module fhe.crypto_context "
                       "with basis_at_level");
      return signalPassFailure();
    }
    if (failed(context.verify([&] { return module.emitError(); },
                              context.getSpec())) ||
        failed(mlir::verify(module)))
      return signalPassFailure();
    SmallVector<rns::BasisAttr> bases;
    for (auto row : context.getSpec().getAs<ArrayAttr>("basis_at_level")) {
      auto ids = llvm::map_to_vector(cast<ArrayAttr>(row), [](Attribute id) {
        return cast<IntegerAttr>(id).getInt();
      });
      bases.push_back(rns::BasisAttr::get(&getContext(), ids));
    }
    PortConverter types(bases);
    RewritePatternSet patterns(&getContext());
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                   types);
    populateCallOpTypeConversionPattern(patterns, types);
    populateReturnOpTypeConversionPattern(patterns, types);
    fhe_to_rns::populateArithmeticPatterns(patterns, types);
    fhe_to_rns::populateLevelAndScalePatterns(patterns, types);
    fhe_to_rns::populateKeySwitchPatterns(patterns, types, context.getSpec());
    fhe_to_rns::populateBoundaryPatterns(patterns, types);
    ConversionTarget target(getContext());
    // A single mathematical catalogue, no guessed bases, opaque fallbacks or
    // mixed-stage ops. Residual high-level ops fail legalization.
    target.addDynamicallyLegalOp<ModuleOp>(
        [&](ModuleOp m) { return m == module; });
    target.addLegalDialect<rns::RNSDialect>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp f) {
      return types.isSignatureLegal(f.getFunctionType()) &&
             types.isLegal(&f.getBody());
    });
    target.addDynamicallyLegalOp<func::ReturnOp, func::CallOp>(
        [&](Operation *op) { return types.isLegal(op); });
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      return signalPassFailure();
    module->setAttr("rns.crypto_context", context.getSpec());
    module->removeAttr("fhe.crypto_context");

    // Dialect conversion legalizes SSA ports, not arbitrary nested type attrs
    // (e.g. custom_call params). Replay the common RNS checks now. Bootstrap,
    // Route A and planned island symbols still need to be resolved before the
    // independent portable-artifact gate can check the final layout.
    OpPassManager post(ModuleOp::getOperationName());
    post.addPass(createVerifyConvertedRnsPass());
    if (failed(runPipeline(post, module)))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<Pass> createConvertFheToRnsPass() {
  return std::make_unique<ConvertFheToRnsPass>();
}

} // namespace hefra
