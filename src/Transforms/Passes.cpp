#include "hefra/Transforms/Passes.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringSet.h"

#include "PassRegistration.inc"

using namespace mlir;

namespace hefra {
namespace {
// FHE ports have an implicit NTT domain. Resolve their level through the
// actual catalogue; a level is neither a prime ID nor a limb count.
struct PortConverter : TypeConverter {
  PortConverter(ArrayRef<rns::BasisAttr> bases) {
    addConversion([](Type t) { return t; });
    addConversion([bases](fhe::CtType t) -> Type {
      if (static_cast<size_t>(t.getLevel()) >= bases.size())
        return {};
      return rns::CtType::get(t.getContext(), t.getCtx(), t.getKeyset(),
                              bases[t.getLevel()], t.getNcomp(), "ntt",
                              t.getScale());
    });
    addConversion([bases](fhe::PtType t) -> Type {
      if (static_cast<size_t>(t.getLevel()) >= bases.size())
        return {};
      return rns::PtType::get(t.getContext(), t.getCtx(), bases[t.getLevel()],
                              "ntt", t.getScale());
    });
  }
};

struct LowerPrimitive : ConversionPattern {
  LowerPrimitive(const TypeConverter &types, StringRef name, MLIRContext *ctx)
      : ConversionPattern(types, name, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> args,
                                ConversionPatternRewriter &r) const override {
    Location loc = op->getLoc();
    Type out = getTypeConverter()->convertType(op->getResult(0).getType());
    if (!out)
      return op->emitOpError("result level is outside basis_at_level");
    if (auto raw = dyn_cast<fhe::ConstRawOp>(op)) {
      int64_t n = raw.getShape().front();
      if (n > INT64_MAX / 8)
        return raw.emitOpError("raw_ref byte_len exceeds i64");
      r.replaceOpWithNewOp<rns::RawRefOp>(op, out, raw.getRawId(),
                                          raw.getSha256(), raw.getShape(),
                                          "f64", n * 8);
      return success();
    }
    if (isa<fhe::EncodeOp>(op)) {
      r.replaceOpWithNewOp<rns::EncodeCkksOp>(op, out, args[0]);
      return success();
    }
    auto ct = cast<rns::CtType>(out);
    auto poly =
        rns::PolyType::get(r.getContext(), ct.getCtx(), ct.getBasis(), "ntt");
    auto unpack = [&](Value value) -> SmallVector<Value> {
      if (auto pack = value.getDefiningOp<rns::CtPackOp>())
        return llvm::to_vector(pack.getParts());
      auto ty = cast<rns::CtType>(value.getType());
      auto part =
          rns::PolyType::get(r.getContext(), ty.getCtx(), ty.getBasis(), "ntt");
      SmallVector<Type> types(ty.getNcomp(), part);
      ValueRange parts =
          rns::CtUnpackOp::create(r, loc, types, value).getParts();
      return llvm::to_vector(parts);
    };
    auto x = unpack(args[0]);
    if (isa<fhe::AddOp, fhe::SubOp>(op)) {
      auto y = unpack(args[1]);
      bool sub = isa<fhe::SubOp>(op);
      // Missing high components are zero. In particular a larger RHS
      // contributes *negated* high parts to a subtraction introduced by L2.
      for (auto [i, b] : llvm::enumerate(y)) {
        if (i == x.size())
          x.push_back(sub ? rns::PolyNegOp::create(r, loc, b).getOut() : b);
        else if (sub)
          x[i] = rns::PolySubOp::create(r, loc, x[i], b);
        else
          x[i] = rns::PolyAddOp::create(r, loc, x[i], b);
      }
    } else if (isa<fhe::NegOp>(op)) {
      for (Value &v : x)
        v = rns::PolyNegOp::create(r, loc, v);
    } else if (isa<fhe::AddPlainOp, fhe::SubPlainOp, fhe::MulPlainOp>(op)) {
      Value p = rns::PtUnpackOp::create(r, loc, poly, args[1]);
      if (isa<fhe::AddPlainOp>(op))
        x[0] = rns::PolyAddOp::create(r, loc, x[0], p);
      else if (isa<fhe::SubPlainOp>(op))
        x[0] = rns::PolySubOp::create(r, loc, x[0], p);
      else
        for (Value &v : x)
          v = rns::PolyMulOp::create(r, loc, v, p);
    } else if (isa<fhe::SquareOp, fhe::MulOp>(op)) {
      auto y = args.size() == 1 ? x : unpack(args[1]);
      Value cross = rns::PolyMulOp::create(r, loc, x[1], y[0]);
      x = {rns::PolyMulOp::create(r, loc, x[0], y[0]),
           rns::PolyMaddOp::create(r, loc, x[0], y[1], cross),
           rns::PolyMulOp::create(r, loc, x[1], y[1])};
    } else if (isa<fhe::ModDropOp>(op)) {
      for (Value &v : x)
        v = rns::DropLimbsOp::create(r, loc, poly, v, ct.getBasis());
    } else if (!isa<fhe::ReinterpretScaleOp>(op)) {
      return failure();
    }
    // reinterpret_scale takes this same pack path without polynomial
    // arithmetic.
    r.replaceOpWithNewOp<rns::CtPackOp>(op, out, x);
    return success();
  }
};

struct ConvertFheToRnsPass final
    : PassWrapper<ConvertFheToRnsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertFheToRnsPass)
  StringRef getArgument() const final { return "convert-fhe-to-rns"; }
  StringRef getDescription() const final {
    return "Lower basic CKKS arithmetic and encodes to component-wise RNS SSA";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<rns::RNSDialect>();
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto context =
        module->getAttrOfType<fhe::CryptoContextAttr>("fhe.crypto_context");
    if (!context) {
      module.emitError("basic conversion requires module fhe.crypto_context "
                       "with basis_at_level");
      return signalPassFailure();
    }
    if (failed(context.verify([&] { return module.emitError(); },
                              context.getSpec())) ||
        failed(mlir::verify(module)))
      return signalPassFailure();
    SmallVector<rns::BasisAttr> bases;
    for (auto row : context.getSpec().getAs<ArrayAttr>("basis_at_level")) {
      auto ids = llvm::map_to_vector(cast<ArrayAttr>(row), [](Attribute id) {
        return cast<IntegerAttr>(id).getInt();
      });
      bases.push_back(rns::BasisAttr::get(&getContext(), ids));
    }
    PortConverter types(bases);
    RewritePatternSet patterns(&getContext());
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                   types);
    populateCallOpTypeConversionPattern(patterns, types);
    populateReturnOpTypeConversionPattern(patterns, types);
    for (StringRef name :
         {"fhe.const_raw", "fhe.encode", "fhe.add", "fhe.sub", "fhe.neg",
          "fhe.add_plain", "fhe.sub_plain", "fhe.mul_plain", "fhe.mul",
          "fhe.square", "fhe.mod_drop", "fhe.reinterpret_scale"})
      patterns.add<LowerPrimitive>(types, name, &getContext());
    ConversionTarget target(getContext());
    // A single mathematical catalogue, no guessed bases, opaque fallbacks or
    // mixed-stage ops. Unimplemented primitives (e.g. relin) fail legalization.
    target.addDynamicallyLegalOp<ModuleOp>(
        [&](ModuleOp m) { return m == module; });
    target.addLegalDialect<rns::RNSDialect>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp f) {
      return types.isSignatureLegal(f.getFunctionType()) &&
             types.isLegal(&f.getBody());
    });
    target.addDynamicallyLegalOp<func::ReturnOp, func::CallOp>(
        [&](Operation *op) { return types.isLegal(op); });
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      return signalPassFailure();
    module->setAttr("rns.crypto_context", context.getSpec());
    module->removeAttr("fhe.crypto_context");
  }
};
} // namespace

std::unique_ptr<Pass> createConvertFheToRnsPass() {
  return std::make_unique<ConvertFheToRnsPass>();
}

llvm::Error registerPasses() {
  static const std::string registrationError = []() -> std::string {
    auto passes = llvm::to_vector(generated::upstreamPasses);
    passes.append({{"hefra-verify-fhe-crypto-contract",
                    createVerifyFheCryptoContractPass},
                   {"convert-fhe-to-rns", createConvertFheToRnsPass},
                   {"hefra-verify-rns-artifact", createVerifyRnsArtifactPass},
                   {"hefra-flow-fuse-pointwise", createFlowFusePointwisePass}});
    llvm::StringSet<> seen;
    for (const auto &entry : passes) {
      if (entry.create()->getArgument() != entry.name)
        return std::string("Pass registration mismatch: ") + entry.name;
      if (!seen.insert(entry.name).second || PassInfo::lookup(entry.name) ||
          PassPipelineInfo::lookup(entry.name))
        return std::string("Pass registration conflict: ") + entry.name;
    }
    // Accept the hefra-prefixed pipeline spelling without registering the
    // same Pass TypeID twice. Existing pipelines keep convert-fhe-to-rns.
    constexpr StringLiteral lower = "hefra-convert-fhe-to-rns";
    if (!seen.insert(lower).second || PassInfo::lookup(lower) ||
        PassPipelineInfo::lookup(lower))
      return std::string("Pass registration conflict: ") + lower.str();
    for (const auto &entry : passes)
      mlir::registerPass(entry.create);
    PassPipelineRegistration<>(
        lower, "Lower CKKS arithmetic to RNS SSA",
        [](OpPassManager &pm) { pm.addPass(createConvertFheToRnsPass()); });
    return {};
  }();
  if (!registrationError.empty())
    return llvm::createStringError(std::make_error_code(std::errc::io_error),
                                   registrationError);
  return llvm::Error::success();
}

} // namespace hefra
