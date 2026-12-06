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

using namespace mlir;

namespace hefra {
namespace {
struct Chain {
  flow::DeviceAffinityAttr affinity;
  SmallVector<Operation *, 4> ops;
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

bool extendsChain(const Chain &chain, Operation *op,
                  flow::DeviceAffinityAttr affinity) {
  Operation *prev = chain.ops.back();
  Value result = prev->getResult(0);
  // Poly type equality checks context and *ordered* basis as well as domain.
  return prev->getNextNode() == op && chain.affinity == affinity &&
         result.getType() == op->getResult(0).getType() && result.hasOneUse() &&
         *result.user_begin() == op;
}

Value bridge(OpBuilder &b, Location loc, Type type, Value value) {
  return UnrealizedConversionCastOp::create(b, loc, TypeRange{type},
                                            ValueRange{value})
      .getResult(0);
}

void outline(const Chain &chain, SymbolTable &symbols) {
  Operation *first = chain.ops.front();
  Location loc = first->getLoc();
  OpBuilder host(first), device(first->getContext());

  // Only the immediately preceding result can be internal to a linear chain.
  // Keep captures in first-use order, including just one binding for x+x.
  llvm::SmallSetVector<Value, 4> captures;
  Value result;
  for (Operation *op : chain.ops) {
    for (Value operand : op->getOperands())
      if (operand != result)
        captures.insert(operand);
    result = op->getResult(0);
  }

  // Dispatch only accepts tensor ports. Box *one logical polynomial* per
  // port rather than guessing a byte size or erasing its ctx/basis/domain.
  auto box = [](Value v) -> Type {
    return RankedTensorType::get({}, v.getType());
  };
  auto port = box(result);
  auto argTypes = llvm::map_to_vector(captures, box);
  auto exe = flow::ExecutableOp::create(device, loc, "pointwise");
  StringAttr name = symbols.insert(exe); // uniquify in the dispatch's scope
  SymbolTable::setSymbolVisibility(exe, SymbolTable::Visibility::Private);
  device.createBlock(&exe.getBody());
  auto entry = FlatSymbolRefAttr::get(first->getContext(), "entry");
  flow::ExecutableExportOp::create(device, loc, entry);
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

  // A single work item operates on whole polynomials. This conservative
  // geometry needs neither a target-specific tile size nor the ring degree.
  Value one = arith::ConstantIndexOp::create(host, loc, 1);
  Value zero = arith::ConstantIndexOp::create(host, loc, 0);
  auto dispatch = flow::DispatchOp::create(
      host, loc, TypeRange{port}, SymbolRefAttr::get(name, {entry}), one, one,
      one, one, one, one, zero, inputs, chain.affinity);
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
    return "Outline consecutive single-use RNS pointwise chains into Flow "
           "dispatches";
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
    SmallVector<Chain> chains;
    // Collect before inserting or erasing ops. In particular, never re-outline
    // the RNS implementation inside an existing flow.executable on a rerun.
    auto walk = getOperation().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op->hasTrait<OpTrait::SymbolTable>() && !isa<ModuleOp>(op))
        return WalkResult::skip();
      if (!isa<rns::PolyAddOp, rns::PolySubOp, rns::PolyNegOp, rns::PolyMulOp,
               rns::PolyMaddOp>(op))
        return WalkResult::advance();
      if (failed(mlir::verify(op, /*verifyRecursively=*/false)))
        return WalkResult::interrupt();
      auto affinity = getAffinity(op, defaultAffinity);
      if (failed(affinity))
        return WalkResult::interrupt();
      if (chains.empty() || !extendsChain(chains.back(), op, *affinity))
        chains.push_back({*affinity, {}});
      chains.back().ops.push_back(op);
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return signalPassFailure();

    SymbolTableCollection tables;
    for (const Chain &chain : chains) {
      if (chain.ops.size() < 2)
        continue;
      Operation *scope = SymbolTable::getNearestSymbolTable(chain.ops.front());
      if (!isa_and_nonnull<ModuleOp>(scope)) {
        chain.ops.front()->emitOpError(
            "cannot resolve a module for the Flow executable");
        return signalPassFailure();
      }
      outline(chain, tables.getSymbolTable(scope));
    }
  }
};
} // namespace

std::unique_ptr<Pass> createFlowFusePointwisePass() {
  return std::make_unique<FlowFusePointwisePass>();
}
} // namespace hefra
