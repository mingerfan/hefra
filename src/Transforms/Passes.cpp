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
#include "llvm/ADT/DenseSet.h"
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
    auto basisFor = [bases](auto t) -> rns::BasisAttr {
      auto level = t.getLevel();
      if (!t.getScale() || !level ||
          static_cast<size_t>(*level) >= bases.size())
        return {};
      return bases[*level];
    };
    addConversion([basisFor](fhe::CtType t) -> Type {
      if (auto b = basisFor(t))
        return rns::CtType::get(t.getContext(), t.getCtx(), t.getKeyset(), b,
                                t.getNcomp(), "ntt", t.getScale());
      return {};
    });
    addConversion([basisFor](fhe::PtType t) -> Type {
      if (auto b = basisFor(t))
        return rns::PtType::get(t.getContext(), t.getCtx(), b, "ntt",
                                t.getScale());
      return {};
    });
  }
};

// The order of 5 modulo 2N is N/2 (N a power of two, N >= 4).
int64_t rotationElement(int64_t n, int64_t step) {
  uint64_t mask = 2 * static_cast<uint64_t>(n) - 1;
  int64_t exponent = step % (n / 2);
  if (exponent < 0)
    exponent += n / 2;
  uint64_t g = 1;
  for (uint64_t p = 5; exponent; exponent >>= 1, p = (p * p) & mask)
    if (exponent & 1)
      g = (g * p) & mask;
  return g;
}

LogicalResult lowerKeySwitch(Operation *op, rns::CtType ct, DictionaryAttr spec,
                             SmallVectorImpl<Value> &x,
                             ConversionPatternRewriter &r) {
  bool relin = isa<fhe::RelinOp>(op);
  StringRef kind = relin ? "relin" : "conj";
  std::optional<int64_t> g;
  if (!relin) {
    int64_t n =
        spec.getAs<DictionaryAttr>("ring").getAs<IntegerAttr>("N").getInt();
    if (auto rot = dyn_cast<fhe::RotateOp>(op)) {
      if (n < 4)
        return rot.emitOpError("rotate requires N >= 4");
      kind = "rot";
      g = rotationElement(n, rot.getStepAttr().getInt());
      if (*g == 1)
        return success(); // Includes nonzero multiples of the slot count.
    } else {
      g = 2 * n - 1;
    }
  }

  auto b = ct.getBasis();
  auto ids = llvm::to_vector(b.getIds());
  llvm::SmallDenseSet<int64_t> working(ids.begin(), ids.end());
  for (Attribute entry : spec.getAs<ArrayAttr>("ordered_P")) {
    if (auto record = dyn_cast<DictionaryAttr>(entry))
      entry = record.get("id");
    ids.push_back(cast<IntegerAttr>(entry).getInt());
  }
  auto bp = rns::BasisAttr::get(r.getContext(), ids);
  auto poly = [&](rns::BasisAttr basis, StringRef domain) {
    return rns::PolyType::get(r.getContext(), ct.getCtx(), basis, domain);
  };
  Location loc = op->getLoc();
  auto coeffB = poly(b, "coeff"), nttB = poly(b, "ntt");
  auto coeffBP = poly(bp, "coeff"), nttBP = poly(bp, "ntt");
  Value coeff = rns::InttOp::create(r, loc, coeffB, x.back());
  SmallVector<int32_t> active;
  SmallVector<Value> digits;
  for (auto [idx, row] :
       llvm::enumerate(spec.getAs<ArrayAttr>("digit_partition"))) {
    if (!llvm::any_of(cast<ArrayAttr>(row), [&](Attribute a) {
          return working.contains(cast<IntegerAttr>(a).getInt());
        }))
      continue;
    active.push_back(idx); // EVK row in the full partition, not digits.size().
    Value up = rns::ModUpOp::create(r, loc, coeffBP, coeff, idx);
    digits.push_back(rns::NttOp::create(r, loc, nttBP, up));
  }
  auto src = r.getStringAttr(relin ? "s^2" : "s");
  auto dst = r.getStringAttr(relin ? "s" : "inv_sigma_s");
  auto keyTy = rns::EvkType::get(r.getContext(), ct.getCtx(), ct.getKeyset(),
                                 kind, g, src, dst, bp, active);
  // stage1.passes._key_name: keyset.kind[.galois_elt], not the signed step.
  std::string key = (ct.getKeyset().getValue() + "." + kind).str();
  if (g)
    key += "." + std::to_string(*g);
  Value evk = rns::EvkRefOp::create(
      r, loc, keyTy, key, kind, relin ? "s^2->s" : "s->inv_sigma_s",
      g ? r.getI64IntegerAttr(*g) : IntegerAttr(), active, bp);
  auto sw = rns::KeySwitchInnerOp::create(r, loc, nttBP, nttBP, digits, evk,
                                          r.getI32TensorAttr(active));
  auto project = [&](Value u) -> Value {
    Value c = rns::InttOp::create(r, loc, coeffBP, u);
    Value down = rns::ModDownOp::create(r, loc, coeffB, c);
    return rns::NttOp::create(r, loc, nttB, down);
  };
  Value u0 = project(sw.getU0()), u1 = project(sw.getU1());
  x[0] = rns::PolyAddOp::create(r, loc, x[0], u0);
  if (relin) {
    x[1] = rns::PolyAddOp::create(r, loc, x[1], u1);
    x.pop_back();
  } else {
    // Switch first; only the switched pair is in the automorphism's key.
    x[0] = rns::AutomorphismOp::create(r, loc, x[0], *g);
    x[1] = rns::AutomorphismOp::create(r, loc, u1, *g);
  }
  return success();
}

struct LowerPrimitive : ConversionPattern {
  DictionaryAttr spec;
  LowerPrimitive(const TypeConverter &types, StringRef name,
                 DictionaryAttr spec)
      : ConversionPattern(types, name, 1, spec.getContext()), spec(spec) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> args,
                                ConversionPatternRewriter &r) const override {
    Location loc = op->getLoc();
    if (auto call = dyn_cast<fhe::CustomCallOp>(op)) {
      if (failed(call.verifyRouteB(op->getParentOfType<ModuleOp>())))
        return failure();
      SmallVector<Type> outputs;
      if (failed(
              getTypeConverter()->convertTypes(op->getResultTypes(), outputs)))
        return call.emitOpError(
            "cannot convert unplanned or out-of-range result");
      auto callee = call.getCallee();
      std::string name = callee.getRootReference().getValue().str();
      for (auto nested : callee.getNestedReferences())
        name += ("::" + nested.getValue()).str();
      r.replaceOpWithNewOp<rns::OpaqueCallOp>(
          op, outputs, args, r.getStringAttr(name),
          op->getAttrOfType<StringAttr>("contract_sha256"),
          call.getParamsAttr());
      return success();
    }
    Type out = getTypeConverter()->convertType(op->getResult(0).getType());
    if (!out)
      return op->emitOpError(
          "result is unplanned or its level is outside basis_at_level");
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
    } else if (isa<fhe::RelinOp, fhe::RotateOp, fhe::ConjugateOp>(op)) {
      if (failed(lowerKeySwitch(op, ct, spec, x, r)))
        return failure();
    } else if (isa<fhe::RescaleNextOp>(op)) {
      auto src = cast<rns::CtType>(args[0].getType()).getBasis();
      auto dst = ct.getBasis();
      bool last = src.getIds().drop_back() == dst.getIds();
      auto srcCoeff =
          rns::PolyType::get(r.getContext(), ct.getCtx(), src, "coeff");
      auto dstCoeff =
          rns::PolyType::get(r.getContext(), ct.getCtx(), dst, "coeff");
      for (Value &v : x) {
        v = rns::InttOp::create(r, loc, srcCoeff, v);
        if (last)
          v = rns::RescaleLastOp::create(r, loc, dstCoeff, v);
        else
          v = rns::RescaleBasisOp::create(r, loc, dstCoeff, v);
        v = rns::NttOp::create(r, loc, poly, v);
      }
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
    return "Lower planned CKKS primitives to component-wise RNS SSA";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<rns::RNSDialect>();
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto context =
        module->getAttrOfType<fhe::CryptoContextAttr>("fhe.crypto_context");
    if (!context) {
      module.emitError("conversion requires module fhe.crypto_context "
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
          "fhe.square", "fhe.mod_drop", "fhe.reinterpret_scale", "fhe.relin",
          "fhe.rotate", "fhe.conjugate", "fhe.rescale_next", "fhe.custom_call"})
      patterns.add<LowerPrimitive>(types, name, context.getSpec());
    ConversionTarget target(getContext());
    // A single mathematical catalogue, no guessed bases, opaque fallbacks or
    // mixed-stage ops. Residual high-level ops fail legalization.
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

    // Dialect conversion legalizes SSA ports, not arbitrary nested type attrs
    // (e.g. custom_call params). Never report success for an artifact the
    // independent reload gate would reject.
    OpPassManager post(ModuleOp::getOperationName());
    post.addPass(createVerifyRnsArtifactPass());
    if (failed(runPipeline(post, module)))
      signalPassFailure();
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
