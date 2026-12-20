// Common logical Flow ABI. Physical bindings, lifetimes and launch geometry
// are deliberately left to Stream and the CUDA planner.
#ifndef HEFRA_STAGE2_OUTLINE_H
#define HEFRA_STAGE2_OUTLINE_H

#include "Fusion.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

namespace hefra::stage2 {
class Outliner {
  SymbolTable symbols;
  flow::DeviceAffinityAttr placement;
  // A recipe and its exact typed signature identify a reusable export, not
  // a dispatch. Never iterate this cache to assign symbols.
  DenseMap<std::pair<Attribute, Type>, SymbolRefAttr> entries;

  static Value bridge(OpBuilder &b, Location loc, Type type, Value value) {
    return UnrealizedConversionCastOp::create(b, loc, TypeRange{type},
                                              ValueRange{value})
        .getResult(0);
  }

public:
  Outliner(ModuleOp module, flow::DeviceAffinityAttr placement)
      : symbols(module), placement(placement) {}

  Value
  dispatch(Operation *anchor, StringRef name, NamedAttribute recipe,
           ValueRange captures,
           function_ref<Value(OpBuilder &, Location, ArrayRef<Value>)> body) {
    Location loc = anchor->getLoc();
    OpBuilder host(anchor);
    auto box = [](Value v) -> Type {
      return RankedTensorType::get({}, v.getType());
    };
    Value result = anchor->getResult(0);
    Type output = box(result);
    auto inputs = llvm::map_to_vector(captures, box);
    FunctionType signature = host.getFunctionType(inputs, {output});
    auto &ref = entries[{recipe.getValue(), signature}];
    if (!ref) {
      OpBuilder device(anchor->getContext());
      auto entry = FlatSymbolRefAttr::get(anchor->getContext(), "entry");
      auto exe = flow::ExecutableOp::create(device, loc, name);
      SymbolTable::setSymbolVisibility(exe, SymbolTable::Visibility::Private);
      exe->setAttr(recipe.getName(), recipe.getValue());
      device.createBlock(&exe.getBody());
      flow::ExecutableExportOp::create(device, loc, entry);
      auto fn = func::FuncOp::create(device, loc, entry.getValue(), signature);
      Block *block = fn.addEntryBlock();
      device.setInsertionPointToStart(block);
      SmallVector<Value> args;
      for (auto [arg, value] : llvm::zip_equal(block->getArguments(), captures))
        args.push_back(bridge(device, loc, value.getType(), arg));
      Value out = bridge(device, loc, output, body(device, loc, args));
      func::ReturnOp::create(device, loc, ValueRange{out});
      ref = SymbolRefAttr::get(symbols.insert(exe), {entry});
    }

    // Repeated captures are distinct ports even when their RO spans alias.
    SmallVector<Value> args;
    for (auto [type, value] : llvm::zip_equal(inputs, captures))
      args.push_back(bridge(host, loc, type, value));
    Value one = arith::ConstantIndexOp::create(host, loc, 1);
    Value zero = arith::ConstantIndexOp::create(host, loc, 0);
    auto call =
        flow::DispatchOp::create(host, loc, TypeRange{output}, ref, one, one,
                                 one, one, one, one, zero, args, placement);
    return bridge(host, loc, result.getType(), call.getResult(0));
  }
};
} // namespace hefra::stage2
#endif
