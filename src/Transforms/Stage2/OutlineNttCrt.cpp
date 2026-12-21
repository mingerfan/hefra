#include "hefra/Transforms/Passes.h"

#include "Outline.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;

namespace hefra {
namespace {
// IDs, not prime values. The adapter supplies _catalog(ctx) once per call;
// a standalone pipeline can read the same IDs from a Gate 1B module.
struct Catalogue {
  bool present = false;
  DenseSet<int64_t> working;
  SmallVector<int64_t> special;

  LogicalResult read(ModuleOp module, bool supplied) {
    if (supplied) {
      auto ids = module->getAttrOfType<ArrayAttr>("hefra.c3_catalogue");
      if (!ids)
        return failure();
      if (ids.empty()) // ctx=None: a standalone dialect fragment.
        return success();
      if (ids.size() != 2 || !isa<DenseI64ArrayAttr>(ids[0]) ||
          !isa<DenseI64ArrayAttr>(ids[1]))
        return failure();
      auto q = cast<DenseI64ArrayAttr>(ids[0]).asArrayRef();
      working.insert(q.begin(), q.end());
      if (working.size() != q.size())
        return failure();
      DenseSet<int64_t> seen;
      for (int64_t id : cast<DenseI64ArrayAttr>(ids[1]).asArrayRef()) {
        if (working.contains(id) || !seen.insert(id).second)
          return failure();
        special.push_back(id);
      }
    } else {
      if (!module->hasAttr("rns.crypto_context"))
        return success();
      auto spec = module->getAttrOfType<DictionaryAttr>("rns.crypto_context");
      DenseSet<int64_t> seen;
      for (StringRef key : {"working_prime_universe", "ordered_P"}) {
        auto entries = spec ? spec.getAs<ArrayAttr>(key) : ArrayAttr();
        if (!entries)
          return failure();
        for (Attribute entry : entries) {
          if (auto record = dyn_cast<DictionaryAttr>(entry))
            entry = record.get("id");
          auto id = dyn_cast_if_present<IntegerAttr>(entry);
          if (!id || !id.getType().isSignlessInteger(64) ||
              !seen.insert(id.getInt()).second)
            return failure();
          if (key == "ordered_P")
            special.push_back(id.getInt());
          else
            working.insert(id.getInt());
        }
      }
    }
    present = true;
    return success();
  }

  bool accepts(ArrayRef<int64_t> src, ArrayRef<int64_t> dst, bool down) const {
    if (dst.empty() || dst.size() >= src.size() ||
        src.take_front(dst.size()) != dst)
      return false;
    auto removed = src.drop_front(dst.size());
    if (removed.size() > 64 || (!down && removed.size() != 1))
      return false;
    // BasisAttr enforces distinct IDs. With the proper prefix above, the
    // source-order set difference (_crt_indices) is exactly [B, B + D).
    if (!present)
      return true;
    if (!llvm::all_of(down ? dst : src,
                      [&](int64_t id) { return working.contains(id); }))
      return false;
    return !down ||
           ArrayRef<int64_t>(special).take_front(removed.size()) == removed;
  }
};

struct Site {
  rns::InttOp inv;
  Operation *crt;
  rns::NttOp fwd;
  rns::PolyAddOp tail;

  Operation *anchor() {
    return tail ? tail.getOperation() : fwd.getOperation();
  }

  void outline(stage2::Outliner &outliner) {
    SmallVector<Value, 2> captures{inv.getInput()};
    if (tail)
      captures.push_back(tail.getA() == fwd.getOut() ? tail.getB()
                                                     : tail.getA());
    bool down = isa<rns::ModDownOp>(crt);
    Builder b(crt->getContext());
    auto recipe = b.getNamedAttr(
        "hefra.ntt_crt", b.getStringAttr(down ? "mod_down" : "rescale_last"));
    Value result = outliner.dispatch(
        anchor(), "hefra_ntt_crt", recipe, captures,
        [&](OpBuilder &device, Location loc, ArrayRef<Value> args) -> Value {
          // Rebuild the scalar recipe without host placement annotations.
          Type coeff = crt->getResult(0).getType();
          Type output = fwd.getOut().getType();
          Value v =
              rns::InttOp::create(device, loc, inv.getOut().getType(), args[0]);
          if (down)
            v = rns::ModDownOp::create(device, loc, coeff, v);
          else
            v = rns::RescaleLastOp::create(device, loc, coeff, v);
          v = rns::NttOp::create(device, loc, output, v);
          if (tail)
            v = rns::PolyAddOp::create(device, loc, output, v, args[1]);
          return v;
        });
    anchor()->getResult(0).replaceAllUsesWith(result);
    if (tail)
      tail.erase();
    fwd.erase();
    crt->erase();
    inv.erase();
  }
};

void collect(Block &block, const Catalogue &catalogue,
             flow::DeviceAffinityAttr local, StringRef modDown,
             StringRef rescale, SmallVectorImpl<Site> &sites) {
  DenseSet<Value> available(block.args_begin(), block.args_end());
  DenseMap<Operation *, unsigned> segments;
  unsigned segment = 0;
  SmallVector<Operation *> candidates;
  for (Operation &op : block) {
    if (op.getName().getDialectNamespace() != "rns" ||
        isa<rns::CtPackOp, rns::CtUnpackOp, rns::OpaqueCallOp>(op))
      ++segment;
    segments[&op] = segment;
    // Also reject indirectly non-dominating late addends, not just backedges
    // between the three matched ops.
    if (llvm::all_of(op.getOperands(),
                     [&](Value v) { return available.contains(v); }))
      available.insert(op.result_begin(), op.result_end());
    if ((isa<rns::ModDownOp>(op) && modDown != "off") ||
        (isa<rns::RescaleLastOp>(op) && rescale != "off"))
      candidates.push_back(&op);
  }

  DenseMap<Operation *, Site> anchors;
  for (Operation *crt : candidates) {
    Value coeff = crt->getOperand(0), reduced = crt->getResult(0);
    auto inv = coeff.getDefiningOp<rns::InttOp>();
    if (!inv || !coeff.hasOneUse() || !reduced.hasOneUse())
      continue;
    auto fwd = dyn_cast<rns::NttOp>(*reduced.user_begin());
    if (!fwd)
      continue;
    auto eligible = [&](Operation *op) {
      auto placement = stage2::affinity(op);
      return op->getBlock() == &block &&
             segments.lookup(op) == segments.lookup(crt) &&
             available.contains(op->getResult(0)) &&
             stage2::onlyPlacement(op) && succeeded(placement) &&
             *placement == local;
    };
    if (!eligible(inv) || !eligible(crt) || !eligible(fwd))
      continue;
    auto src = dyn_cast<rns::PolyType>(coeff.getType());
    auto dst = dyn_cast<rns::PolyType>(reduced.getType());
    bool down = isa<rns::ModDownOp>(crt);
    Value output = fwd.getOut();
    if (!src || !dst || src.getCtx() != dst.getCtx() ||
        !stage2::transformTypes(src, inv.getInput().getType()) ||
        !stage2::transformTypes(dst, output.getType()) ||
        !catalogue.accepts(src.getBasis().getIds(), dst.getBasis().getIds(),
                           down))
      continue;

    // Cores are disjoint by single-use. Only an exclusive add can be
    // contested: the first eligible CRT in block order owns that add.
    Site site{inv, crt, fwd, {}};
    if ((!down || modDown != "plain") && output.hasOneUse()) {
      auto add = dyn_cast<rns::PolyAddOp>(*output.user_begin());
      if (add && !anchors.count(add) && eligible(add) &&
          add.getA().getType() == output.getType() &&
          add.getB().getType() == output.getType() &&
          add.getOut().getType() == output.getType())
        site.tail = add;
    }
    anchors.try_emplace(site.anchor(), site);
  }
  // A second branch may define the first branch's late addend. Commit by
  // output definition, not by CRT discovery or hash table iteration order.
  for (Operation &op : block) {
    auto it = anchors.find(&op);
    if (it != anchors.end())
      sites.push_back(it->second);
  }
}

struct OutlineNttCrtPass final
    : PassWrapper<OutlineNttCrtPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OutlineNttCrtPass)
  OutlineNttCrtPass() {
    modDown = "auto";
    rescale = "auto";
  }
  OutlineNttCrtPass(const OutlineNttCrtPass &other) : PassWrapper(other) {}

  Pass::Option<std::string> modDown{*this, "mod-down"};
  Pass::Option<std::string> rescale{*this, "rescale"};
  Pass::Option<bool> supplied{*this, "supplied-catalogue"};

  StringRef getArgument() const final { return "hefra-flow-outline-ntt-crt"; }
  StringRef getDescription() const final {
    return "Outline exclusive INTT -> ModDown/RescaleLast -> NTT windows";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, func::FuncDialect, flow::FlowDialect,
                    rns::RNSDialect>();
  }

  LogicalResult initialize(MLIRContext *context) final {
    StringRef down = modDown.getValue();
    if (down != "off" && down != "auto" && down != "plain" && down != "add")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid mod-down '" << down
             << "'; expected off, auto, plain or add";
    StringRef scale = rescale.getValue();
    if (scale != "off" && scale != "auto" && scale != "last")
      return emitError(UnknownLoc::get(context))
             << getArgument() << ": invalid rescale '" << scale
             << "'; expected off, auto or last";
    return success();
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto local = stage2::affinity(module);
    if ((modDown == "off" && rescale == "off") || failed(local) || !*local ||
        !module->hasAttr("flow.affinity"))
      return markAllAnalysesPreserved();
    Catalogue catalogue;
    if (failed(catalogue.read(module, supplied))) {
      module.emitError("invalid Stage 2 prime catalogue");
      return signalPassFailure();
    }
    SmallVector<Site> sites;
    for (auto fn : module.getOps<func::FuncOp>())
      for (Block &block : fn)
        collect(block, catalogue, *local, modDown.getValue(),
                rescale.getValue(), sites);
    if (sites.empty())
      return markAllAnalysesPreserved();
    stage2::Outliner outliner(module, *local);
    for (Site &site : llvm::reverse(sites))
      site.outline(outliner);
  }
};
} // namespace

std::unique_ptr<Pass> createOutlineNttCrtPass() {
  return std::make_unique<OutlineNttCrtPass>();
}
} // namespace hefra
