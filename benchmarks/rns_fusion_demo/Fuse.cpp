// Private, right-biased contraction for the RNS host and post-outline Flow.
#include "hefra/Extension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace {
// The extension uses registered operations, not private generated RNS headers.
// Stage 2 has one public, single-block host. Do not walk into executable
// symbols, private functions or nested regions, or guess an ambiguous entry.
Block *hostBlock(ModuleOp module) {
  if (module->getParentOp())
    return nullptr;
  Block *host = nullptr;
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (!fn.isPublic())
      continue;
    if (host || !fn.getBody().hasOneBlock())
      return nullptr;
    host = &fn.getBody().front();
  }
  return host;
}

bool binary(Operation *op, StringRef name) {
  return op && op->isRegistered() && op->getName().getStringRef() == name &&
         op->getAttrs().empty() && op->getNumOperands() == 2 &&
         op->getNumResults() == 1 && op->getNumRegions() == 0;
}

void rewrite(ModuleOp module, bool firstOnly) {
  Block *host = hostBlock(module);
  if (!host)
    return;

  Operation *boundary = nullptr;
  for (Operation &add : llvm::make_early_inc_range(*host)) {
    // Even in one host block, don't sink a multiply across a dispatch,
    // call, region or other non-RNS operation.
    if (add.getName().getDialectNamespace() != "rns" || !add.isRegistered() ||
        add.getNumRegions() ||
        add.getName().getStringRef() == "rns.opaque_call") {
      boundary = &add;
      continue;
    }
    if (!binary(&add, "rns.poly_add"))
      continue;
    Type type = add.getResult(0).getType();
    if (type.getAbstractType().getName() != "rns.poly" ||
        add.getOperand(0).getType() != type ||
        add.getOperand(1).getType() != type)
      continue;

    for (unsigned i : {1u, 0u}) {
      Value product = add.getOperand(i);
      Operation *mul = product.getDefiningOp();
      if (!binary(mul, "rns.poly_mul") || !product.hasOneUse() ||
          mul->getBlock() != host || !mul->isBeforeInBlock(&add) ||
          (boundary && mul->isBeforeInBlock(boundary)) ||
          mul->getOperand(0).getType() != type ||
          mul->getOperand(1).getType() != type)
        continue;

      // Insert at the consumer: the addend may be defined after the mul.
      OpBuilder builder(&add);
      OperationState state(add.getLoc(), "rns.poly_madd");
      state.addOperands(
          {mul->getOperand(0), mul->getOperand(1), add.getOperand(1 - i)});
      state.addTypes(type);
      add.getResult(0).replaceAllUsesWith(builder.create(state)->getResult(0));
      add.erase();
      mul->erase();
      if (firstOnly)
        return;
      break;
    }
  }
}

class Fuse final : public PassWrapper<Fuse, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Fuse)
  StringRef getArgument() const override {
    return "bench-rns-fusion-demo-contract";
  }
  StringRef getDescription() const override {
    return "Contract single-use host products into modular adds, right first";
  }
  void runOnOperation() override { rewrite(getOperation(), false); }
};

class First final : public PassWrapper<First, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(First)
  StringRef getArgument() const override {
    return "bench-rns-fusion-demo-first";
  }
  StringRef getDescription() const override {
    return "Contract only the first eligible host addition";
  }
  void runOnOperation() override { rewrite(getOperation(), true); }
};
} // namespace

HEFRA_REGISTER_PASSES(registry) {
  registry.add<Fuse>();
  registry.add<First>();
}
