// Derived from: benchmarks/rns_fusion_demo/model.py
// Move the encoding arithmetic and early/late schedules from the DSL to SSA.
#include "hefra/Extension.h"
#include "mlir-c/IR.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <string>

using namespace mlir;

namespace {
// Extension objects link into HefraPythonCAPI but do not get the generated
// FHE ODS headers. Use its existing type inspector
// (src/Bindings/RegistrationCAPI.h) and the registered type parser, not string
// matching on printed SSA.
extern "C" MlirAttribute hefraInspectType(MlirType type);

DictionaryAttr inspect(Type type) {
  auto record = hefraInspectType({type.getAsOpaquePointer()});
  return dyn_cast_or_null<DictionaryAttr>(
      Attribute::getFromOpaquePointer(record.ptr));
}

bool unresolved(DictionaryAttr port) {
  return port && port.getAs<UnitAttr>("level") && port.getAs<UnitAttr>("scale");
}

// A missing keyset denotes a plaintext. Never inherit a bootstrap input's
// level/scale as its output, even if the input was fully specified.
Type portType(StringAttr ctx, StringAttr keyset, int level = -1,
              FloatAttr scale = {}) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << (keyset ? "!fhe.ct<ctx=" : "!fhe.pt<ctx=")
     << FlatSymbolRefAttr::get(ctx);
  if (keyset)
    os << ", keyset=" << FlatSymbolRefAttr::get(keyset) << ", ncomp=2";
  if (level >= 0)
    os << ", level=" << level;
  if (scale)
    os << ", scale=" << scale;
  os << '>';
  return parseType(text, ctx.getContext());
}

DictionaryAttr planning(ModuleOp module) {
  auto view = module->getAttrOfType<DictionaryAttr>("hefra.planning");
  auto ladder = view ? view.getAs<ArrayAttr>("ladder") : ArrayAttr{};
  auto divisors = view ? view.getAs<ArrayAttr>("divisors") : ArrayAttr{};
  auto valid = [](Attribute a) {
    auto f = dyn_cast<FloatAttr>(a);
    return f && f.getType().isF64() && f.getValueAsDouble() > 0 &&
           std::isfinite(f.getValueAsDouble());
  };
  if (!ladder || !divisors || ladder.empty() ||
      ladder.size() != divisors.size() || !llvm::all_of(ladder, valid) ||
      !llvm::all_of(divisors, valid) ||
      cast<FloatAttr>(divisors[0]).getValueAsDouble() != 1.) {
    module.emitError("expected hefra.planning with f64 ladder and divisors");
    return {};
  }
  return view;
}

func::ReturnOp entryReturn(ModuleOp module) {
  auto functions = module.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return {};
  auto fn = *functions.begin();
  if (!fn.isPublic() || !fn.getBody().hasOneBlock())
    return {};
  return dyn_cast<func::ReturnOp>(fn.getBody().front().getTerminator());
}

void syncSignature(func::ReturnOp ret) {
  Builder b(ret.getContext());
  auto fn = ret->getParentOfType<func::FuncOp>();
  fn.setFunctionType(b.getFunctionType(ret->getBlock()->getArgumentTypes(),
                                       ret->getOperandTypes()));
}

Operation *producer(Value value, StringRef name) {
  auto *op = value.getDefiningOp();
  return op && op->isRegistered() && op->getName().getStringRef() == name
             ? op
             : nullptr;
}

// Rewrite only this use, including when two return operands share a producer.
void insertOnEdge(Operation *user, unsigned index, StringRef name, Type result,
                  int target = -1) {
  OpBuilder b(user);
  OperationState state(user->getLoc(), name);
  state.addOperands(user->getOperand(index));
  state.addTypes(result);
  if (target >= 0)
    state.addAttribute("target_level", b.getI32IntegerAttr(target));
  user->setOperand(index, b.create(state)->getResult(0));
}

class Scale final : public PassWrapper<Scale, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Scale)
  Scale() = default;
  Scale(const Scale &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "bench-planning-demo-scale"; }
  StringRef getDescription() const override {
    return "Plan a pair of plaintext products with branch or shared rescaling";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto view = planning(module);
    if (!view)
      return signalPassFailure();
    StringRef mode = policy.getValue();
    if (mode != "early" && mode != "late" && mode != "late_low" &&
        mode != "too_low") {
      module.emitError("expected policy=early, late, late_low or too_low");
      return signalPassFailure();
    }

    // Deliberately narrow: a closed, unmanaged reduction of two distinct
    // inputs. Don't retune an already scheduled or independently used edge.
    auto ret = entryReturn(module);
    if (!ret || ret->getNumOperands() != 1 ||
        ret->getBlock()->getNumArguments() != 2)
      return;
    Value output = ret->getOperand(0);
    Operation *sum = producer(output, "fhe.add");
    if (!sum || sum->getNumOperands() != 2 || !output.hasOneUse())
      return;
    Type bare = output.getType();
    auto ct = inspect(bare);
    if (!unresolved(ct) || ct.getAs<IntegerAttr>("ncomp").getInt() != 2)
      return;
    Operation *encodes[2];
    for (unsigned i : {0u, 1u}) {
      Value term = sum->getOperand(i);
      Operation *mul = producer(term, "fhe.mul_plain");
      if (!mul || mul->getNumOperands() != 2 || !term.hasOneUse() ||
          term.getType() != bare)
        return;
      auto arg = dyn_cast<BlockArgument>(mul->getOperand(0));
      Value pt = mul->getOperand(1);
      auto *encode = producer(pt, "fhe.encode");
      if (!arg || arg.getOwner() != ret->getBlock() || !arg.hasOneUse() ||
          arg.getType() != bare || !encode || !pt.hasOneUse() ||
          encode->hasAttr("level") || encode->hasAttr("scale") ||
          !unresolved(inspect(pt.getType())))
        return;
      encodes[i] = encode;
    }

    auto ladder = view.getAs<ArrayAttr>("ladder");
    auto divisors = view.getAs<ArrayAttr>("divisors");
    if (ladder.size() < 2) {
      module.emitError("a rescale requires at least two logical levels");
      return signalPassFailure();
    }
    int top = ladder.size() - 1;
    auto inputScale = cast<FloatAttr>(ladder[top]);
    double factor = mode == "too_low" ? 4. : mode == "late_low" ? 2. : 1.;
    double goal = cast<FloatAttr>(ladder[top - 1]).getValueAsDouble() / factor;
    double divisor = cast<FloatAttr>(divisors[top]).getValueAsDouble();
    Builder b(module.getContext());
    auto scale =
        b.getF64FloatAttr(divisor * goal / inputScale.getValueAsDouble());
    auto ctx = ct.getAs<StringAttr>("ctx");
    Type input = portType(ctx, ct.getAs<StringAttr>("keyset"), top, inputScale);
    Type plain = portType(ctx, {}, top, scale);
    if (!input || !plain)
      return signalPassFailure();
    for (auto arg : ret->getBlock()->getArguments())
      arg.setType(input);
    for (auto *encode : encodes) {
      encode->setAttr("level", b.getI32IntegerAttr(top));
      encode->setAttr("scale", scale);
      encode->getResult(0).setType(plain);
    }
    // The remaining port fields follow uniquely from mul/add/rescale.
    if (mode == "early") {
      for (unsigned i : {0u, 1u})
        insertOnEdge(sum, i, "fhe.rescale_next", bare);
    } else {
      insertOnEdge(ret, 0, "fhe.rescale_next", bare);
    }
    syncSignature(ret);
  }

private:
  Pass::Option<std::string> policy{
      *this, "policy", llvm::cl::init("late"),
      llvm::cl::desc("early, late, late_low or too_low")};
};

class Refresh final : public PassWrapper<Refresh, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Refresh)
  Refresh() = default;
  Refresh(const Refresh &other) : PassWrapper(other) {}
  StringRef getArgument() const override {
    return "bench-planning-demo-refresh";
  }
  StringRef getDescription() const override {
    return "Refresh just the final ciphertext return edge";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!planning(module))
      return signalPassFailure();
    if (target < -1) {
      module.emitError("expected a nonnegative target level or -1");
      return signalPassFailure();
    }
    auto ret = entryReturn(module);
    if (!ret || !ret->getNumOperands())
      return;
    unsigned i = ret->getNumOperands() - 1;
    Value value = ret->getOperand(i);
    if (value.getType().getAbstractType().getName() != "fhe.ct")
      return;
    auto ct = inspect(value.getType());
    bool product = ct.getAs<IntegerAttr>("ncomp").getInt() == 3;
    if (product && !producer(value, "fhe.square") &&
        !producer(value, "fhe.mul"))
      return;
    Type bare =
        portType(ct.getAs<StringAttr>("ctx"), ct.getAs<StringAttr>("keyset"));
    if (!bare)
      return signalPassFailure();
    // A terminal x**4 can still be a raw CT3. Match the DSL's ordinary
    // product use on this edge only; the bootstrap itself always sees CT2.
    if (product) {
      insertOnEdge(ret, i, "fhe.relin", bare);
      insertOnEdge(ret, i, "fhe.rescale_next", bare);
    }
    insertOnEdge(ret, i, "fhe.bootstrap", bare, target);
    syncSignature(ret);
  }

private:
  Pass::Option<int> target{
      *this, "target", llvm::cl::init(-1),
      llvm::cl::desc("Logical target level, -1 to leave unset")};
};
} // namespace

HEFRA_REGISTER_PASSES(registry) {
  registry.add<Scale>();
  registry.add<Refresh>();
}
