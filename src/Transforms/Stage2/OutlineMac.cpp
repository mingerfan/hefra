#include "hefra/Transforms/Passes.h"

#include "Outline.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include <deque>

using namespace mlir;

namespace hefra {
namespace {
// One node per successful merge, not one vector of terms per prefix. A part
// is either a child sum or the two factors of the node's own mul/madd.
struct Node;
struct Part {
  Operation *op;
  Node *child;
};
struct Node {
  Operation *op;
  flow::DeviceAffinityAttr placement;
  SmallVector<Part, 2> parts;
  Value residual;
  bool merged = false;
};
struct Tree {
  Operation *root;
  flow::DeviceAffinityAttr placement;
  Value residual;
  SmallVector<Operation *, 8> terms;
  SmallVector<Operation *, 8> ops;

  bool isBlocked(const DenseSet<Value> &blocked) const {
    if (blocked.empty())
      return false;
    if (residual && blocked.contains(residual))
      return true;
    return llvm::any_of(terms, [&](Operation *p) {
      return blocked.contains(p->getOperand(0)) ||
             blocked.contains(p->getOperand(1));
    });
  }
};

// Missing: capture the materialized value. Present but null: an exclusive
// arithmetic edge failed its proof and must not be laundered as a residual.
using SingleEdges = DenseMap<Value, Node *>;

Node *merge(Operation *op, std::deque<Node> &nodes, const SingleEdges &single,
            const DenseSet<Value> &available,
            const DenseSet<Value> *plaintext) {
  auto type = dyn_cast<rns::PolyType>(op->getResult(0).getType());
  if (!type || type.getDomain() != "ntt" || !stage2::onlyPlacement(op) ||
      !llvm::all_of(op->getOperands(), [&](Value v) {
        return v.getType() == type && available.contains(v);
      }))
    return nullptr;
  auto placement = stage2::affinity(op);
  if (failed(placement))
    return nullptr;
  Node node{op, *placement, {}, {}};
  auto addends = op->getOperands();
  if (!isa<rns::PolyAddOp>(op)) {
    if (plaintext &&
        plaintext->contains(addends[0]) == plaintext->contains(addends[1]))
      return nullptr;
    node.parts.push_back({op, nullptr}); // never descend into factors
    addends = addends.drop_front(2);
  }
  for (Value v : addends) {
    Value extra = v;
    auto it = single.find(v);
    if (it != single.end()) {
      Node *child = it->second;
      if (!child || child->placement != *placement)
        return nullptr;
      node.parts.push_back({child->op, child});
      extra = child->residual;
    }
    if (extra) {
      if (node.residual)
        return nullptr;
      node.residual = extra;
    }
  }
  // Running sum first, except that mul + mul preserves original LHS first,
  // even after contraction into a madd with a mul as its third operand.
  auto &parts = node.parts;
  if (parts.size() == 2 &&
      (!parts[0].child || isa<rns::PolyMulOp>(parts[0].op)) &&
      !isa<rns::PolyMulOp>(parts[1].op))
    std::swap(parts[0], parts[1]);
  for (Part part : parts)
    if (part.child)
      part.child->merged = true;
  nodes.push_back(std::move(node));
  return &nodes.back();
}

void collect(Block &block, bool requirePt, SmallVectorImpl<Tree> &trees) {
  DenseSet<Value> available(block.args_begin(), block.args_end()), plaintext;
  SingleEdges single;
  std::deque<Node> nodes; // stable child pointers, in root discovery order
  for (Operation &op : block) {
    if (requirePt &&
        (isa<rns::PtUnpackOp, rns::PtRefOp, rns::EncodeCkksOp>(op) ||
         (isa<rns::NttOp, rns::InttOp, rns::DropLimbsOp, rns::PolyNegOp>(op) &&
          plaintext.contains(op.getOperand(0)))))
      plaintext.insert(op.result_begin(), op.result_end());
    if (isa<rns::CtPackOp, rns::CtUnpackOp, rns::OpaqueCallOp,
            flow::BufferCallOp, rns::AutomorphismOp>(op)) {
      single.clear(); // prior roots remain materialized, not mergeable
    } else if (isa<rns::PolyMulOp, rns::PolyMaddOp>(op) ||
               (isa<rns::PolyAddOp>(op) &&
                llvm::any_of(op.getOperands(),
                             [&](Value v) { return single.count(v); }))) {
      Node *node = merge(&op, nodes, single, available,
                         requirePt ? &plaintext : nullptr);
      Value out = op.getResult(0);
      if (out.hasOneUse())
        single[out] = node;
    }
    available.insert(op.result_begin(), op.result_end());
  }

  // Flatten disjoint roots exactly once; no recursion on long running sums.
  SmallVector<Part> stack;
  for (Node &root : nodes) {
    if (root.merged)
      continue;
    Tree tree{root.op, root.placement, root.residual, {}, {}};
    stack.push_back({root.op, &root});
    while (!stack.empty()) {
      Part part = stack.pop_back_val();
      if (part.child) {
        tree.ops.push_back(part.op);
        for (Part p : llvm::reverse(part.child->parts))
          stack.push_back(p);
      } else {
        tree.terms.push_back(part.op);
      }
    }
    if (tree.terms.size() < 4)
      continue;
    llvm::sort(tree.ops, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    trees.push_back(std::move(tree));
  }
}

// Lexicographic cost: uncovered terms, exact launches, then widest first.
// Zero means that the remaining terms need the scalar fallback, not padding.
SmallVector<unsigned> planChunks(size_t count, unsigned width) {
  using Cost = std::pair<size_t, size_t>;
  SmallVector<Cost> best(count + 1);
  SmallVector<unsigned> first(count + 1, 0);
  for (size_t n = 1; n <= count; ++n) {
    best[n] = {n, 0};
    for (unsigned w : {8u, 4u}) {
      if (w > width || w > n)
        continue;
      auto [tail, launches] = best[n - w];
      Cost cost{tail, launches + 1};
      if (cost < best[n]) {
        best[n] = cost;
        first[n] = w;
      }
    }
  }
  return first;
}

void outline(const Tree &tree, unsigned width, bool splitTail,
             stage2::Outliner &outliner) {
  OpBuilder host(tree.root);
  Location loc = tree.root->getLoc();
  Value result = tree.root->getResult(0), acc = tree.residual;
  Type type = result.getType();
  ArrayRef<Operation *> remaining = tree.terms;
  auto first = planChunks(remaining.size(), width);
  while (unsigned w = first[remaining.size()]) {
    SmallVector<Value> captures;
    for (Operation *p : remaining.take_front(w)) {
      captures.push_back(p->getOperand(0));
      captures.push_back(p->getOperand(1));
    }
    if (acc)
      captures.push_back(acc);
    auto marker =
        host.getNamedAttr("hefra.mac_width", host.getI32IntegerAttr(w));
    acc = outliner.dispatch(
        tree.root, "hefra_mac", marker, captures,
        [&](OpBuilder &device, Location loc, ArrayRef<Value> args) {
          Value sum = args.size() == 2 * w ? Value() : args.back();
          for (unsigned i = 0; i < 2 * w; i += 2) {
            if (sum)
              sum = rns::PolyMaddOp::create(device, loc, type, args[i],
                                            args[i + 1], sum);
            else
              sum = rns::PolyMulOp::create(device, loc, type, args[i],
                                           args[i + 1]);
          }
          return sum;
        });
    remaining = remaining.drop_front(w);
  }
  // min_terms=4 and both supported widths include MAC4, so acc is live.
  for (Operation *p : remaining) {
    Value lhs = p->getOperand(0), rhs = p->getOperand(1);
    if (splitTail) {
      Value prod = rns::PolyMulOp::create(host, loc, type, lhs, rhs);
      acc = rns::PolyAddOp::create(host, loc, type, acc, prod);
    } else {
      acc = rns::PolyMaddOp::create(host, loc, type, lhs, rhs, acc);
    }
  }
  result.replaceAllUsesWith(acc);
  for (Operation *op : llvm::reverse(tree.ops))
    op->erase();
}

// The adapter borrows SSA values via one marked operand list per affected
// block. Drop these temporary uses *before* computing any single-use facts.
LogicalResult takeBlocked(ModuleOp module, unsigned count,
                          DenseSet<Value> &blocked) {
  SmallVector<Operation *> tables;
  for (auto fn : module.getOps<func::FuncOp>()) {
    for (Block &block : fn) {
      Operation *op = block.empty() ? nullptr : block.back().getPrevNode();
      if (!op || !op->hasAttr("hefra.c3_blocked_pt"))
        continue;
      if (!isa<UnrealizedConversionCastOp>(op) || !op->use_empty() ||
          op->getNumResults() != 1 || !op->getResult(0).getType().isIndex() ||
          !op->getNumOperands() ||
          !op->getAttrOfType<UnitAttr>("hefra.c3_blocked_pt"))
        return failure();
      for (Value v : op->getOperands())
        if (v.getParentBlock() != &block || !blocked.insert(v).second)
          return failure();
      tables.push_back(op);
    }
  }
  if (blocked.size() != count)
    return failure();
  for (Operation *op : tables)
    op->erase();
  return success();
}

struct OutlineMacPass final
    : PassWrapper<OutlineMacPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OutlineMacPass)
  OutlineMacPass() { width = 8; }
  OutlineMacPass(const OutlineMacPass &other) : PassWrapper(other) {}

  Pass::Option<int> width{*this, "width"};
  Pass::Option<bool> report{*this, "report"};
  Pass::Option<bool> splitTail{*this, "split-tail"};
  Pass::Option<bool> requirePt{*this, "require-pt-factor"};
  Pass::Option<unsigned> blockedCount{*this, "blocked-count"};

  StringRef getArgument() const final { return "hefra-flow-outline-mac"; }
  StringRef getDescription() const final {
    return "Outline ordered single-use MAC trees as exact MAC4/MAC8 chunks";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, func::FuncDialect, flow::FlowDialect,
                    rns::RNSDialect>();
  }

  LogicalResult initialize(MLIRContext *context) final {
    if (width != 0 && width != 4 && width != 8)
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid width " << width.getValue()
             << "; expected 0 (off), 4 or 8";
    return success();
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    DenseSet<Value> blocked;
    if (blockedCount && failed(takeBlocked(module, blockedCount, blocked))) {
      module.emitError("invalid Stage 2 blocked plaintext table");
      return signalPassFailure();
    }
    if (!width)
      return;
    SmallVector<Tree, 4> trees;
    for (auto fn : module.getOps<func::FuncOp>())
      for (Block &block : fn)
        collect(block, requirePt, trees);
    // The Python API requires a valid module placement iff the forest has
    // a candidate, before filtering by local placement or blocked captures.
    if (report)
      stage2::reportCounts(module, {static_cast<int64_t>(trees.size())});
    auto local = stage2::affinity(module);
    if (trees.empty() || failed(local) || !*local ||
        !module->hasAttr("flow.affinity"))
      return;
    stage2::Outliner outliner(module, *local);
    // Consumers first. Replacing an earlier tree then updates its captures
    // in already emitted dispatches without dereferencing stale plan values.
    for (const Tree &tree : llvm::reverse(trees))
      if (tree.placement == *local && !tree.isBlocked(blocked))
        outline(tree, width, splitTail, outliner);
  }
};
} // namespace

std::unique_ptr<Pass> createOutlineMacPass() {
  return std::make_unique<OutlineMacPass>();
}
} // namespace hefra
