#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

namespace hefra {
namespace {
struct Chain {
  flow::DeviceAffinityAttr affinity;
  SmallVector<Operation *, 4> ops;
  bool packedComponent;
};

// Adjacent ciphertext components commonly implement the same expression. Reuse
// the entry (not the result): each dispatch retains its own operand bindings.
struct PreviousEntry {
  Operation *scope = nullptr;
  func::FuncOp fn;
  SymbolRefAttr callee;
};

// Use the innermost placement annotation, stopping at the owning module. An
// explicit but malformed placement must not turn into a launch on the default.
FailureOr<flow::DeviceAffinityAttr>
getAffinity(Operation *op, flow::DeviceAffinityAttr defaultAffinity) {
  for (; op; op = op->getParentOp()) {
    Attribute plain = op->getAttr("affinity");
    Attribute scoped = op->getAttr("flow.affinity");
    if (plain || scoped) {
      auto affinity =
          dyn_cast<flow::DeviceAffinityAttr>(plain ? plain : scoped);
      if (!affinity || (plain && scoped && plain != scoped)) {
        op->emitOpError(
            "expected an unambiguous #flow.device_affinity placement");
        return failure();
      }
      return affinity;
    }
    if (isa<ModuleOp>(op))
      break;
  }
  return defaultAffinity;
}

Value bridge(OpBuilder &b, Location loc, Type type, Value value) {
  return UnrealizedConversionCastOp::create(b, loc, TypeRange{type},
                                            ValueRange{value})
      .getResult(0);
}

void outline(const Chain &chain, SymbolTable &symbols, PreviousEntry &prev) {
  Operation *sink = chain.ops.back();
  Location loc = sink->getLoc();
  // Insert at the sink: all captures dominate it, including those defined
  // between computations of independent ciphertext components.
  OpBuilder host(sink), device(sink->getContext());
  llvm::SmallSetVector<Value, 4> captures;
  llvm::SmallPtrSet<Operation *, 8> internal(chain.ops.begin(),
                                             chain.ops.end());
  for (Operation *op : chain.ops)
    for (Value operand : op->getOperands())
      if (!internal.contains(operand.getDefiningOp()))
        captures.insert(operand);
  Value result = sink->getResult(0);

  // Dispatch only accepts tensor ports. Box *one logical polynomial* per
  // port rather than guessing a byte size or erasing its ctx/basis/domain.
  auto box = [](Value v) -> Type {
    return RankedTensorType::get({}, v.getType());
  };
  auto port = box(result);
  auto argTypes = llvm::map_to_vector(captures, box);
  auto entry = FlatSymbolRefAttr::get(sink->getContext(), "entry");
  auto fn = func::FuncOp::create(device, loc, entry.getValue(),
                                 device.getFunctionType(argTypes, {port}));
  Block *body = fn.addEntryBlock();
  device.setInsertionPointToStart(body);

  IRMapping mapping;
  SmallVector<Value> inputs;
  for (auto [capture, arg] : llvm::zip(captures, body->getArguments())) {
    inputs.push_back(bridge(host, loc, arg.getType(), capture));
    mapping.map(capture, bridge(device, loc, capture.getType(), arg));
  }
  for (Operation *op : chain.ops)
    device.clone(*op, mapping);
  Value output = bridge(device, loc, port, mapping.lookup(result));
  func::ReturnOp::create(device, loc, ValueRange{output});

  if (prev.scope == symbols.getOp() &&
      OperationEquivalence::isEquivalentTo(
          prev.fn, fn, OperationEquivalence::IgnoreLocations)) {
    fn.erase();
  } else {
    device.clearInsertionPoint();
    auto exe = flow::ExecutableOp::create(device, loc, "pointwise");
    StringAttr name = symbols.insert(exe);
    SymbolTable::setSymbolVisibility(exe, SymbolTable::Visibility::Private);
    device.createBlock(&exe.getBody());
    flow::ExecutableExportOp::create(device, loc, entry);
    device.insert(fn);
    prev = {symbols.getOp(), fn, SymbolRefAttr::get(name, {entry})};
  }

  // A single work item operates on whole polynomials. This conservative
  // geometry needs neither a target-specific tile size nor the ring degree.
  Value one = arith::ConstantIndexOp::create(host, loc, 1);
  Value zero = arith::ConstantIndexOp::create(host, loc, 0);
  auto dispatch = flow::DispatchOp::create(host, loc, TypeRange{port},
                                           prev.callee, one, one, one, one, one,
                                           one, zero, inputs, chain.affinity);
  auto dims = host.getDenseI32ArrayAttr({1, 1, 1});
  dispatch->setAttr("grid", dims);
  dispatch->setAttr("block", dims);
  result.replaceAllUsesWith(
      bridge(host, loc, result.getType(), dispatch.getResult(0)));
  for (Operation *op : llvm::reverse(chain.ops))
    op->erase();
}

struct FlowFusePointwisePass final
    : PassWrapper<FlowFusePointwisePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FlowFusePointwisePass)

  StringRef getArgument() const final { return "hefra-flow-fuse-pointwise"; }
  StringRef getDescription() const final {
    return "Outline RNS pointwise chains and packed component expressions "
           "into Flow dispatches";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, func::FuncDialect, flow::FlowDialect,
                    rns::RNSDialect>();
  }

  void runOnOperation() final {
    Builder b(&getContext());
    auto defaultAffinity = flow::DeviceAffinityAttr::get(
        &getContext(), FlatSymbolRefAttr::get(&getContext(), "gpu0"),
        b.getI64ArrayAttr({0}));
    SmallVector<std::pair<Operation *, flow::DeviceAffinityAttr>> candidates;
    SmallVector<Operation *> deadPacks;
    // Collect before inserting or erasing ops. In particular, never re-outline
    // the RNS implementation inside an existing flow.executable on a rerun.
    auto walk = getOperation().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op->hasTrait<OpTrait::SymbolTable>() && !isa<ModuleOp>(op))
        return WalkResult::skip();
      // Conversion bypasses intermediate packs when lowering the next op.
      // Drop unused packs so they do not masquerade as escaping poly uses.
      if (isa<rns::CtPackOp>(op) && op->use_empty())
        deadPacks.push_back(op);
      if (!isa<rns::PolyAddOp, rns::PolySubOp, rns::PolyNegOp, rns::PolyMulOp,
               rns::PolyMaddOp>(op))
        return WalkResult::advance();
      if (failed(mlir::verify(op, /*verifyRecursively=*/false)))
        return WalkResult::interrupt();
      auto affinity = getAffinity(op, defaultAffinity);
      if (failed(affinity))
        return WalkResult::interrupt();
      candidates.emplace_back(op, *affinity);
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return signalPassFailure();

    for (Operation *op : deadPacks)
      op->erase();

    // A live ct_pack identifies component sinks. Grow each expression from
    // its sink through same-block, single-use pure SSA edges, allowing the
    // other components' computations to be interleaved. Outside component
    // trees the original consecutive-chain fusion policy is unchanged.
    SmallVector<Chain> chains;
    DenseMap<Operation *, size_t> group;
    for (auto [op, affinity] : llvm::reverse(candidates)) {
      Value result = op->getResult(0);
      size_t index = chains.size();
      if (result.hasOneUse()) {
        Operation *user = *result.user_begin();
        auto it = group.find(user);
        if (it != group.end() && op->getBlock() == user->getBlock() &&
            (chains[it->second].packedComponent || op->getNextNode() == user) &&
            chains[it->second].affinity == affinity &&
            result.getType() == user->getResult(0).getType())
          index = it->second;
      }
      if (index == chains.size()) {
        bool packed = llvm::any_of(result.getUsers(), [](Operation *user) {
          return isa<rns::CtPackOp>(user);
        });
        chains.push_back({affinity, {}, packed});
      }
      chains[index].ops.push_back(op);
      group[op] = index;
    }

    SymbolTableCollection tables;
    PreviousEntry prev;
    for (Chain &chain : llvm::reverse(chains)) {
      if (!chain.packedComponent && chain.ops.size() < 2)
        continue;
      std::reverse(chain.ops.begin(), chain.ops.end());
      Operation *scope = SymbolTable::getNearestSymbolTable(chain.ops.front());
      if (!isa_and_nonnull<ModuleOp>(scope)) {
        chain.ops.front()->emitOpError(
            "cannot resolve a module for the Flow executable");
        return signalPassFailure();
      }
      outline(chain, tables.getSymbolTable(scope), prev);
    }
  }
};
} // namespace

std::unique_ptr<Pass> createFlowFusePointwisePass() {
  return std::make_unique<FlowFusePointwisePass>();
}
} // namespace hefra
