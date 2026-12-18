#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace hefra {
namespace {

WalkResult checkContract(Operation *op, ModuleOp module) {
  if (!op->isRegistered() && op->getName().getDialectNamespace() == "fhe")
    return op->emitOpError("unregistered FHE operation at Gate 1A");
  if (isa<fhe::PolyEvalOp, fhe::NonlinearOp, fhe::RegionOp>(op))
    return op->emitOpError("must be expanded or inlined before Gate 1A");
  if (isa<fhe::BootstrapOp>(op))
    return op->emitOpError("unverified bootstrap at Gate 1A: no validated "
                           "decomposition is available");

  if (isa<fhe::KeySwitchOp>(op)) {
    // Only a planned, internal cross-key site can reach this gate. Lowering
    // checks the full dictionary against the actual basis and direction.
    auto marker = module->getAttrOfType<BoolAttr>("hefra.keyswitch_planned");
    if (!marker || !marker.getValue())
      return op->emitOpError("expected module hefra.keyswitch_planned = true");
    auto plan = op->getAttrOfType<DictionaryAttr>("hefra.keyswitch");
    if (!plan || plan.empty())
      return op->emitOpError("expected hefra.keyswitch plan at Gate 1A");
  }

  if (auto call = dyn_cast<fhe::CustomCallOp>(op);
      call && failed(call.verifyRouteB(module)))
    return WalkResult::interrupt();

  auto emitError = [&] { return op->emitOpError(); };
  if (isa<ModuleOp>(op)) {
    if (auto attr = op->getAttr("fhe.crypto_context")) {
      auto ctx = dyn_cast<fhe::CryptoContextAttr>(attr);
      if (!ctx)
        return op->emitOpError(
            "expected #fhe.crypto_context for fhe.crypto_context");
      if (failed(ctx.verify(emitError, ctx.getSpec())))
        return WalkResult::interrupt();
    }
  }

  // Every SSA value is either an operation result or a block argument. Types
  // also occur inside attributes, notably the signature of a bodyless func.
  AttrTypeWalker types;
  types.addWalk([&](OpaqueType type) -> WalkResult {
    if (type.getDialectNamespace().getValue() == "fhe")
      return op->emitOpError("cannot verify an unregistered FHE type");
    return WalkResult::advance();
  });
  types.addWalk([&](fhe::CtType ct) -> WalkResult {
    if (!ct.getLevel() || !ct.getScale())
      return op->emitOpError(
          "Gate 1A requires a planned fhe.ct with level and scale");
    return ct.verify(emitError, ct.getCtx(), ct.getKeyset(), ct.getLevel(),
                     ct.getNcomp(), ct.getScale());
  });
  types.addWalk([&](fhe::PtType pt) -> WalkResult {
    if (!pt.getLevel() || !pt.getScale())
      return op->emitOpError(
          "Gate 1A requires a planned fhe.pt with level and scale");
    return pt.verify(emitError, pt.getCtx(), pt.getLevel(), pt.getScale());
  });
  for (Type type : op->getResultTypes())
    if (types.walk(type).wasInterrupted())
      return WalkResult::interrupt();
  for (Region &region : op->getRegions())
    for (Block &block : region)
      for (Type type : block.getArgumentTypes())
        if (types.walk(type).wasInterrupted())
          return WalkResult::interrupt();
  return types.walk(op->getAttrDictionary());
}

class VerifyFheCryptoContractPass final
    : public PassWrapper<VerifyFheCryptoContractPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyFheCryptoContractPass)

  StringRef getArgument() const final {
    return "hefra-verify-fhe-crypto-contract";
  }
  StringRef getDescription() const final {
    return "Check the structural FHE crypto contract before FHE lowering";
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    // Replay the dialect verifiers even when pass-manager verification is off.
    // They own bit-exact scale/identity matching and the context-aware strict
    // basis subset test for mod_drop; do not maintain a second implementation.
    auto policy = module.walk<WalkOrder::PreOrder>(
        [&](Operation *op) { return checkContract(op, module); });
    if (policy.wasInterrupted() || failed(mlir::verify(module)))
      return signalPassFailure();
    markAllAnalysesPreserved();
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createVerifyFheCryptoContractPass() {
  return std::make_unique<VerifyFheCryptoContractPass>();
}

} // namespace hefra
