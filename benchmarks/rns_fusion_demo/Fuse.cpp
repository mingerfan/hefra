// Private host contractions and naming of the outlined DOT2 executable.
#include "hefra/Extension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseSet.h"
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

bool plainOp(Operation *op, StringRef name, unsigned arity) {
  return op && op->isRegistered() && op->getName().getStringRef() == name &&
         op->getAttrs().empty() && op->getNumOperands() == arity &&
         op->getNumResults() == 1 && op->getNumRegions() == 0;
}

enum class Mode { All, First, Dot2 };

void rewrite(ModuleOp module, Mode mode) {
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
    if (!plainOp(&add, "rns.poly_add", 2))
      continue;
    Type type = add.getResult(0).getType();
    if (type.getAbstractType().getName() != "rns.poly" ||
        add.getOperand(0).getType() != type ||
        add.getOperand(1).getType() != type)
      continue;

    auto productAt = [&](unsigned i) -> Operation * {
      Value product = add.getOperand(i);
      Operation *mul = product.getDefiningOp();
      if (!plainOp(mul, "rns.poly_mul", 2) || !product.hasOneUse() ||
          mul->getBlock() != host || !mul->isBeforeInBlock(&add) ||
          (boundary && mul->isBeforeInBlock(boundary)) ||
          mul->getOperand(0).getType() != type ||
          mul->getOperand(1).getType() != type)
        return nullptr;
      return mul;
    };
    Operation *mul = productAt(1);
    Value addend = add.getOperand(0);
    if (!mul && mode != Mode::Dot2) {
      mul = productAt(0);
      addend = add.getOperand(1);
    }
    if (!mul)
      continue;
    if (mode == Mode::Dot2) {
      Operation *left = productAt(0);
      if (!left)
        continue;
      llvm::SmallDenseSet<Value, 8> inputs{
          left->getOperand(0), left->getOperand(1), mul->getOperand(0),
          mul->getOperand(1)};
      if (inputs.size() != 4)
        continue;
      // Flow grows an unpacked chain only across adjacent operations. Sink
      // the left product so captures are ordered x, A, y, B for each component.
      left->moveBefore(&add);
    }

    // Insert at the consumer: the addend may be defined after the mul.
    OpBuilder builder(&add);
    OperationState state(add.getLoc(), "rns.poly_madd");
    state.addOperands({mul->getOperand(0), mul->getOperand(1), addend});
    state.addTypes(type);
    add.getResult(0).replaceAllUsesWith(builder.create(state)->getResult(0));
    add.erase();
    mul->erase();
    if (mode == Mode::First)
      return;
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
  void runOnOperation() override { rewrite(getOperation(), Mode::All); }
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
  void runOnOperation() override { rewrite(getOperation(), Mode::First); }
};

class Dot2 final : public PassWrapper<Dot2, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Dot2)
  StringRef getArgument() const override {
    return "bench-rns-fusion-demo-dot2";
  }
  StringRef getDescription() const override {
    return "Make adjacent MUL/MADD pairs for four-input host dot products";
  }
  void runOnOperation() override { rewrite(getOperation(), Mode::Dot2); }
};

// Match exactly the private pointwise outline, including its boxing casts
// and ordered SSA edges. Neither a generated name nor arity identifies DOT2.
bool isDot2(Operation &exe, FlatSymbolRefAttr entry) {
  // Only sym_name and sym_visibility; exclude MAC and NTT-CRT annotations.
  if (!exe.isRegistered() ||
      exe.getName().getStringRef() != "flow.executable" ||
      SymbolTable::getSymbolVisibility(&exe) !=
          SymbolTable::Visibility::Private ||
      exe.getAttrs().size() != 2 || !exe.getRegion(0).hasOneBlock())
    return false;
  Block &symbols = exe.getRegion(0).front();
  if (!llvm::hasNItems(symbols, 2))
    return false;
  Operation &decl = symbols.front();
  auto fn = dyn_cast<func::FuncOp>(symbols.back());
  if (decl.getName().getStringRef() != "flow.executable_export" ||
      decl.getAttr("entry") != entry || decl.getAttrs().size() != 1 || !fn ||
      fn.getSymName() != entry.getValue() || fn->getAttrs().size() != 2 ||
      !fn.getBody().hasOneBlock() || fn.getNumArguments() != 4 ||
      fn.getNumResults() != 1 || !llvm::hasNItems(fn.front(), 8))
    return false;
  auto port = dyn_cast<RankedTensorType>(fn.getResultTypes().front());
  if (!port || port.getRank() != 0 || port.getEncoding() ||
      port.getElementType().getAbstractType().getName() != "rns.poly")
    return false;
  Type poly = port.getElementType();
  auto it = fn.front().begin();
  auto next = [&](StringRef name, ValueRange args, Type result) -> Value {
    Operation &op = *it++;
    if (!plainOp(&op, name, args.size()) ||
        op.getResult(0).getType() != result ||
        !llvm::equal(op.getOperands(), args))
      return {};
    return op.getResult(0);
  };
  StringRef bridge = UnrealizedConversionCastOp::getOperationName();
  SmallVector<Value, 4> inputs;
  for (BlockArgument arg : fn.getArguments()) {
    Value value = next(bridge, arg, poly);
    if (!value || arg.getType() != port)
      return false;
    inputs.push_back(value);
  }
  Value mul = next("rns.poly_mul", {inputs[0], inputs[1]}, poly);
  if (!mul)
    return false;
  Value madd = next("rns.poly_madd", {inputs[2], inputs[3], mul}, poly);
  if (!madd)
    return false;
  Value boxed = next(bridge, madd, port);
  return boxed && isa<func::ReturnOp>(*it) && it->getAttrs().empty() &&
         it->getNumOperands() == 1 && it->getOperand(0) == boxed;
}

class NameDot2 final : public PassWrapper<NameDot2, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NameDot2)
  StringRef getArgument() const override {
    return "bench-rns-fusion-demo-name-dot2";
  }
  StringRef getDescription() const override {
    return "Name the shared DOT2 executable and update its dispatches";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    Block *host = hostBlock(module);
    if (!host)
      return;
    SymbolTable symbols(module);
    StringRef name = "demo_dot2";
    if (symbols.lookup(name))
      return;
    auto entry = FlatSymbolRefAttr::get(&getContext(), "entry");
    Operation *candidate = nullptr;
    for (Operation &exe : *module.getBody()) {
      if (!isDot2(exe, entry))
        continue;
      auto users = SymbolTable::getSymbolUses(&exe, module);
      if (!users || users->empty())
        continue;
      auto ref = SymbolRefAttr::get(SymbolTable::getSymbolName(&exe), {entry});
      for (auto &use : *users) {
        Operation *op = use.getUser();
        if (op->getBlock() != host ||
            op->getName().getStringRef() != "flow.dispatch" ||
            op->getAttr("callee") != ref || use.getSymbolRef() != ref)
          return;
      }
      if (candidate) // No unique shared body; do not guess by module order.
        return;
      candidate = &exe;
    }
    if (candidate && failed(symbols.rename(candidate, name)))
      signalPassFailure();
  }
};
} // namespace

HEFRA_REGISTER_PASSES(registry) {
  registry.add<Fuse>();
  registry.add<First>();
  registry.add<Dot2>();
  registry.add<NameDot2>();
}
