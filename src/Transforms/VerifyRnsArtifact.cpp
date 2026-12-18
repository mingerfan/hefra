#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

namespace hefra {
namespace {
// Deliberately not a Pass::Option or a flag on the input module. Only the
// conversion pipeline can request the intermediate postcondition.
enum class Mode { Converted, Portable };

bool isRegionName(StringRef name) {
  return name.consume_front("__hefra_region_") && !name.empty() &&
         llvm::all_of(name, [](char c) {
           return llvm::isLower(c) || llvm::isDigit(c) || c == '_';
         });
}

LogicalResult verifyRegion(func::FuncOp fn, DictionaryAttr spec) {
  auto id = fn->getAttrOfType<StringAttr>("hefra.region_id");
  auto policy = fn->getAttrOfType<StringAttr>("hefra.region_policy");
  if (!fn.isPrivate() || !isRegionName(fn.getSymName()) || !id ||
      (id.getValue() != "c2s.l0" && id.getValue() != "c2s.l1" &&
       id.getValue() != "c2s.l2") ||
      !policy || policy.getValue().empty())
    return fn.emitOpError("expected a private __hefra_region_ definition with "
                          "hefra.region_id and hefra.region_policy");

  // The implementation callback's extra PT and EVK formals must already
  // have been replaced by local references. Only the scale changes here;
  // the actual basis drop belongs to the caller.
  auto sig = fn.getFunctionType();
  if (sig.getNumInputs() != 1 || sig.getNumResults() != 1)
    return fn.emitOpError("expected a single !rns.ct input and output");
  auto in = dyn_cast<rns::CtType>(sig.getInput(0));
  auto out = dyn_cast<rns::CtType>(sig.getResult(0));
  if (!in || !out || in.getNcomp() != 2 || out.getNcomp() != 2 ||
      in.getDomain() != "ntt" || out.getDomain() != "ntt" ||
      in.getCtx() != out.getCtx() || in.getKeyset() != out.getKeyset() ||
      in.getBasis() != out.getBasis() ||
      !rns::isWorkingBasis(spec, in.getBasis()))
    return fn.emitOpError("expected two-component NTT !rns.ct ports with the "
                          "same context, keyset and working basis");

  Block &body = fn.getBody().front();
  auto unpack = dyn_cast<rns::CtUnpackOp>(body.front());
  if (!unpack || unpack.getCt() != body.getArgument(0) ||
      !body.getArgument(0).hasOneUse())
    return fn.emitOpError("must start with exclusive rns.ct_unpack(%arg0)");
  auto pack = dyn_cast_if_present<rns::CtPackOp>(body.back().getPrevNode());
  if (!pack || body.back().getNumOperands() != 1 ||
      body.back().getOperand(0) != pack.getCt() || !pack.getCt().hasOneUse())
    return fn.emitOpError(
        "must end with rns.ct_pack and func.return of that CT");

  bool seenPt = false, seenKey = false, computing = false;
  for (Operation &op : body.without_terminator()) {
    if (&op == unpack.getOperation() || &op == pack.getOperation())
      continue;
    if (op.getNumRegions() || op.getName().getDialectNamespace() != "rns" ||
        isa<rns::CtUnpackOp, rns::CtPackOp, rns::OpaqueCallOp, rns::ModRaiseOp,
            rns::RescaleLastOp, rns::RescaleBasisOp>(op))
      return op.emitOpError("not allowed inside a private RNS Region");
    if (auto ref = dyn_cast<rns::PtRefOp>(op)) {
      auto pt = ref.getPt().getType();
      if (computing || seenKey || pt.getCtx() != in.getCtx() ||
          pt.getDomain() != "ntt" ||
          !rns::isFullQPBasis(spec, in.getBasis(), pt.getBasis()))
        return op.emitOpError("expected a local NTT B || ordered_P plaintext "
                              "immediately after the Region unpack");
      seenPt = true;
    } else if (auto ref = dyn_cast<rns::EvkRefOp>(op)) {
      auto key = ref.getEvk().getType();
      if (computing || !seenPt || key.getCtx() != in.getCtx() ||
          key.getKeyset() != in.getKeyset() ||
          !rns::isFullQPBasis(spec, in.getBasis(), key.getBasis()))
        return op.emitOpError("expected a local B || ordered_P EVK after "
                              "the Region plaintexts");
      seenKey = true;
    } else {
      computing = true;
      if (auto embed = dyn_cast<rns::EmbedPOp>(op)) {
        auto src = embed.getInput().getType();
        if (src.getCtx() != in.getCtx() || src.getBasis() != in.getBasis())
          return op.emitOpError("expected the Region input working basis");
      }
    }
  }
  if (!seenPt || !seenKey)
    return fn.emitOpError("expected local rns.pt_ref and rns.evk_ref after "
                          "rns.ct_unpack");
  return success();
}

Operation *onlyUser(Value value) {
  return value.hasOneUse() ? *value.user_begin() : nullptr;
}

// Check the physical caller-side boundary. The manifest-aware gate also
// binds these edges to a specific site, layer, divisor and RN64 schedule.
LogicalResult verifyRegionCall(func::CallOp call, StringRef layer) {
  auto unpack =
      dyn_cast_if_present<rns::CtUnpackOp>(onlyUser(call.getResult(0)));
  if (!unpack || unpack.getParts().size() != 2)
    return call.emitOpError(
        "Region result requires an exclusive rns.ct_unpack");
  SmallVector<Value, 2> scaled;
  for (Value part : unpack.getParts()) {
    auto inv = dyn_cast_if_present<rns::InttOp>(onlyUser(part));
    auto *drop = inv ? onlyUser(inv.getOut()) : nullptr;
    if (!drop || !(layer == "c2s.l2" ? isa<rns::RescaleBasisOp>(drop)
                                     : isa<rns::RescaleLastOp>(drop)))
      return call.emitOpError("expected caller-side intt and layer rescale "
                              "on each unpacked Region component");
    auto ntt = dyn_cast_if_present<rns::NttOp>(onlyUser(drop->getResult(0)));
    if (!ntt)
      return call.emitOpError("expected ntt after each Region rescale");
    scaled.push_back(ntt.getOut());
  }
  // Only a final projection or the ordinary suffix of a one-layer
  // specialization may reuse components. An inter-Region handoff is closed.
  bool paired = false;
  for (Operation *user : scaled.front().getUsers()) {
    auto pack = dyn_cast<rns::CtPackOp>(user);
    if (!pack || !llvm::equal(pack.getParts(), scaled))
      continue;
    paired = true;
    if (llvm::any_of(pack.getCt().getUsers(),
                     [](Operation *op) { return isa<func::CallOp>(op); }) &&
        (!pack.getCt().hasOneUse() || !scaled[0].hasOneUse() ||
         !scaled[1].hasOneUse()))
      return call.emitOpError("inter-Region rescale must not escape");
  }
  if (!paired)
    return call.emitOpError("expected a paired ct_pack after the Region rescale");
  return success();
}

// Called after MLIR verification: symbol uniqueness, call/return type equality,
// ODS arities and SSA dominance have already been established.
LogicalResult verifyPortableLayout(ModuleOp module, DictionaryAttr spec) {
  auto binding = module->getAttr("hefra.region_binding");
  if (binding) {
    auto sha = dyn_cast<StringAttr>(binding);
    if (!sha || sha.getValue().size() != 64 ||
        !llvm::all_of(sha.getValue(), [](char c) {
          return llvm::isDigit(c) || (c >= 'a' && c <= 'f');
        }))
      return module.emitOpError("expected a 64-character lowercase hexadecimal "
                                "SHA-256 for hefra.region_binding");
  }

  struct RegionTarget {
    StringRef layer;
    bool called = false;
  };
  func::FuncOp main;
  llvm::StringMap<RegionTarget> targets;
  for (Operation &op : *module.getBody()) {
    auto fn = dyn_cast<func::FuncOp>(op);
    if (!fn || !fn.getBody().hasOneBlock() || fn.getBody().front().empty() ||
        !isa<func::ReturnOp>(fn.getBody().front().back()) ||
        !fn.getBody().front().back().getAttrs().empty())
      return op.emitOpError("expected a single-block func.func definition "
                            "ending in func.return");
    for (NamedAttribute attr : op.getAttrs()) {
      StringRef name = attr.getName().getValue();
      if (name != "sym_name" && name != "sym_visibility" &&
          name != "function_type" &&
          !(main &&
            (name == "hefra.region_id" || name == "hefra.region_policy")))
        return fn.emitOpError("unexpected portable function attribute: ")
               << name;
    }
    if (!main) {
      if (!fn.isPublic())
        return fn.emitOpError(
            "expected the public Stage 1 entry function first");
      main = fn;
      continue;
    }
    if (!binding)
      return fn.emitOpError("expected exactly one public func.func without "
                            "hefra.region_binding");
    if (failed(verifyRegion(fn, spec)))
      return failure();
    auto id = fn->getAttrOfType<StringAttr>("hefra.region_id");
    targets.try_emplace(fn.getSymName(), RegionTarget{id.getValue()});
  }
  if (!main)
    return module.emitOpError("expected one public Stage 1 entry function");
  if (binding && targets.empty())
    return module.emitOpError("hefra.region_binding requires private Regions");

  for (Operation &op : main.getBody().front().without_terminator()) {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto it = targets.find(call.getCallee());
      if (it == targets.end() || op.getAttrs().size() != 1 ||
          op.getNumOperands() != 1 || op.getNumResults() != 1)
        return call.emitOpError(
            "expected a direct call to a private RNS Region");
      it->second.called = true;
      if (failed(verifyRegionCall(call, it->second.layer)))
        return failure();
      continue;
    }
    if (op.getNumRegions() || op.getName().getDialectNamespace() != "rns" ||
        isa<rns::EmbedPOp>(op))
      return op.emitOpError("not allowed in the public Stage 1 function");
    if (auto ref = dyn_cast<rns::PtRefOp>(op);
        ref && !rns::isWorkingBasis(spec, ref.getPt().getType().getBasis()))
      return op.emitOpError("QP plaintexts require a private RNS Region");
  }
  for (const auto &entry : targets)
    if (!entry.second.called)
      return module.emitOpError("uncalled private RNS Region @")
             << entry.getKey();
  return success();
}

class VerifyRnsArtifactPass final
    : public mlir::PassWrapper<VerifyRnsArtifactPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyRnsArtifactPass)

  explicit VerifyRnsArtifactPass(Mode mode) : mode(mode) {}

  llvm::StringRef getArgument() const override {
    return "hefra-verify-rns-artifact";
  }
  llvm::StringRef getDescription() const override {
    return "Verify Stage 1 RNS operations and research authorization (Gate 1B)";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    auto spec = module->getAttrOfType<DictionaryAttr>("rns.crypto_context");
    auto research =
        module->getAttrOfType<mlir::BoolAttr>("hefra.research_opaque");
    auto policy = module.walk([&](mlir::Operation *op) {
      auto name = op->getName();
      auto dialect = name.getDialectNamespace();
      if (!name.isRegistered() ||
          (dialect != "builtin" && dialect != "func" && dialect != "rns")) {
        op->emitOpError("is not on the Stage 1 whitelist (registered builtin, "
                        "func and rns operations only)");
        return mlir::WalkResult::interrupt();
      }
      if (mlir::isa<rns::OpaqueCallOp>(op) &&
          !(research && research.getValue())) {
        op->emitOpError(
            "requires module authorization hefra.research_opaque = true");
        return mlir::WalkResult::interrupt();
      }
      // Signatures (even of declarations) and unused SSA values are part of
      // the artifact too. Ordered prime IDs need not be numerically sorted.
      mlir::AttrTypeWalker ports;
      ports.addWalk([&](mlir::Type t) -> mlir::WalkResult {
        auto ns = t.getDialect().getNamespace();
        if ((ns != "builtin" && ns != "rns") || mlir::isa<mlir::OpaqueType>(t))
          return op->emitOpError("non-Stage 1 type: ") << t;
        // A QP plaintext can only be introduced by a local pt_ref. Its
        // enclosing function and exact B || P are checked after ODS replay.
        if (auto pt = dyn_cast<rns::PtType>(t);
            mode == Mode::Portable && pt &&
            !(isa<rns::PtRefOp>(op) && op->getNumResults() == 1 &&
              op->getResult(0).getType() == pt) &&
            !rns::isWorkingBasis(spec, pt.getBasis()))
          return op->emitOpError("expected a working-basis plaintext outside "
                                 "a private Region rns.pt_ref");
        return mlir::WalkResult::advance();
      });
      ports.addWalk([&](rns::BasisAttr basis) -> mlir::WalkResult {
        return basis.verify([&] { return op->emitOpError(); }, basis.getIds());
      });
      ports.addWalk([&](rns::EvkType key) -> mlir::WalkResult {
        return key.verify([&] { return op->emitOpError(); }, key.getCtx(),
                          key.getKeyset(), key.getKind(), key.getGaloisElt(),
                          key.getSrc(), key.getDst(), key.getBasis(),
                          key.getActiveDigits());
      });
      for (mlir::Type type : op->getResultTypes())
        if (ports.walk(type).wasInterrupted())
          return mlir::WalkResult::interrupt();
      for (mlir::Region &region : op->getRegions())
        for (mlir::Block &block : region)
          for (mlir::Type type : block.getArgumentTypes())
            if (ports.walk(type).wasInterrupted())
              return mlir::WalkResult::interrupt();
      return ports.walk(op->getAttrDictionary());
    });

    // Replay ODS constraints and the RNS dialect's domain, ordered basis and
    // digit/EVK verifiers, even when pass-manager verification is disabled.
    if (policy.wasInterrupted() || mlir::failed(mlir::verify(module)) ||
        (mode == Mode::Portable && failed(verifyPortableLayout(module, spec))))
      return signalPassFailure();
    markAllAnalysesPreserved();
  }

private:
  const Mode mode;
};
} // namespace

std::unique_ptr<mlir::Pass> createVerifyConvertedRnsPass() {
  return std::make_unique<VerifyRnsArtifactPass>(Mode::Converted);
}

std::unique_ptr<mlir::Pass> createVerifyRnsArtifactPass() {
  return std::make_unique<VerifyRnsArtifactPass>(Mode::Portable);
}
} // namespace hefra
