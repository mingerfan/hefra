#include "RegistrationCAPI.h"

#ifdef HEFRA_ENABLE_NVPTX_CODEGEN
#include "hefra/Codegen/NvptxEmit.h"
#endif

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "hefra/Dialect/Registration.h"
#include "hefra/Dialect/Stream/StreamDialect.h"
#include "hefra/Dialect/VM/VMDialect.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"
#include "mlir/IR/Builders.h"
#include "llvm/Config/llvm-config.h"

#include <string>

void hefraRegisterDialects(MlirDialectRegistry registry) {
  hefra::registerDialects(*unwrap(registry));
}

const char *hefraRegisterPasses() {
  static const std::string error = llvm::toString(hefra::registerPasses());
  return error.empty() ? nullptr : error.c_str();
}

const char *hefraMLIRVersion() { return LLVM_VERSION_STRING; }

using namespace mlir;
using namespace hefra;

int hefraHasNvptxCodegen() {
#ifdef HEFRA_ENABLE_NVPTX_CODEGEN
  return 1;
#else
  return 0;
#endif
}

MlirAttribute hefraCompileFlowPointwisePtx(MlirModule module, int sm,
                                           int wordBytes, intptr_t count,
                                           const MlirStringRef *entries,
                                           MlirStringCallback emit,
                                           void *data) {
  auto fail = [&](StringRef message) -> MlirAttribute {
    emit(wrap(message), data);
    return {};
  };
#ifdef HEFRA_ENABLE_NVPTX_CODEGEN
  if (count < -1 || (count > 0 && !entries))
    return fail("invalid NVPTX entry list");
  SmallVector<StringRef> names;
  for (intptr_t i = 0; i < count; ++i)
    names.push_back(unwrap(entries[i]));
  auto image =
      compileFlowPointwisePtx(unwrap(module), sm, wordBytes,
                              count < 0 ? NvptxEntries{} : NvptxEntries(names));
  if (!image)
    return fail(llvm::toString(image.takeError()));
  Builder b(unwrap(module).getContext());
  SmallVector<Attribute> kernels;
  for (auto &k : image->kernels)
    kernels.push_back(b.getArrayAttr(
        {b.getStringAttr(k.entryName), b.getI32IntegerAttr(k.bindingCount)}));
  emit(wrap(StringRef(image->ptx)), data);
  return wrap(b.getArrayAttr(kernels));
#else
  return fail("NVPTX codegen requires HEFRA_PROFILE=aot-cuda");
#endif
}

MlirAttribute hefraInspectType(MlirType type) {
  Type t = unwrap(type);
  if (!t)
    return {};
  Builder b(t.getContext());
  NamedAttrList fields;
  auto ctx = [&](auto port) { fields.set("ctx", port.getCtx().getAttr()); };
  auto key = [&](auto port) {
    fields.set("keyset", port.getKeyset().getAttr());
  };
  auto ncomp = [&](auto ct) {
    fields.set("ncomp", b.getI32IntegerAttr(ct.getNcomp()));
  };
  auto level = [&](auto port) {
    auto l = port.getLevel();
    fields.set("level",
               l ? Attribute(b.getI32IntegerAttr(*l)) : b.getUnitAttr());
  };
  auto scale = [&](FloatAttr s) {
    fields.set("scale", s ? Attribute(s) : b.getUnitAttr());
    fields.set("scale_bits",
               s ? Attribute(b.getIntegerAttr(b.getI64Type(),
                                              s.getValue().bitcastToAPInt()))
                 : b.getUnitAttr());
  };
  auto basis = [&](auto port) {
    fields.set("basis", b.getI64ArrayAttr(port.getBasis().getIds()));
  };
  auto poly = [&](auto port) {
    ctx(port);
    basis(port);
    fields.set("domain", b.getStringAttr(port.getDomain()));
  };
  if (auto ct = dyn_cast<fhe::CtType>(t)) {
    ctx(ct);
    key(ct);
    level(ct);
    ncomp(ct);
    scale(ct.getScale());
  } else if (auto pt = dyn_cast<fhe::PtType>(t)) {
    ctx(pt);
    level(pt);
    scale(pt.getScale());
  } else if (auto p = dyn_cast<rns::PolyType>(t)) {
    poly(p);
  } else if (auto ct = dyn_cast<rns::CtType>(t)) {
    poly(ct);
    key(ct);
    ncomp(ct);
    scale(ct.getScale());
  } else if (auto pt = dyn_cast<rns::PtType>(t)) {
    poly(pt);
    scale(pt.getScale());
  } else if (auto evk = dyn_cast<rns::EvkType>(t)) {
    ctx(evk);
    key(evk);
    basis(evk);
    fields.set("evk_kind", b.getStringAttr(evk.getKind()));
    fields.set("src", evk.getSrc());
    fields.set("dst", evk.getDst());
    auto g = evk.getGaloisElt();
    fields.set("galois_elt",
               g ? Attribute(b.getI64IntegerAttr(*g)) : b.getUnitAttr());
    fields.set("active_digits", b.getI32ArrayAttr(evk.getActiveDigits()));
  } else if (auto resource = dyn_cast<stream::ResourceType>(t)) {
    fields.set("resource_kind", b.getStringAttr(resource.getKind()));
  } else if (auto ref = dyn_cast<vm::RefType>(t)) {
    fields.set("type_id", b.getI32IntegerAttr(ref.getTypeId()));
  } else {
    return {};
  }
  fields.set("kind", b.getStringAttr(t.getAbstractType().getName()));
  return wrap(fields.getDictionary(t.getContext()));
}

MlirAttribute hefraInspectAttr(MlirAttribute attr) {
  Attribute a = unwrap(attr);
  if (!a)
    return {};
  Builder b(a.getContext());
  NamedAttrList fields;
  if (auto basis = dyn_cast<rns::BasisAttr>(a)) {
    fields.set("ids", b.getI64ArrayAttr(basis.getIds()));
  } else if (auto ctx = dyn_cast<fhe::CryptoContextAttr>(a)) {
    fields.set("spec", ctx.getSpec());
  } else if (auto affinity = dyn_cast<flow::DeviceAffinityAttr>(a)) {
    fields.set("device", affinity.getDevice().getAttr());
    fields.set("queues", affinity.getQueues());
  } else {
    return {};
  }
  fields.set("kind", b.getStringAttr(a.getAbstractAttribute().getName()));
  return wrap(fields.getDictionary(a.getContext()));
}
