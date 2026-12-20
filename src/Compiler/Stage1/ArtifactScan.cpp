// Gate 1B: validate the borrowed, unsimplified portable RNS program. The
// manifest, provider policy and publication remain in _native_artifact.py.
#include "ArtifactScan.h"
#include "hefra/Compiler/Stage1.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/CAPI/IR.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <cmath>
#include <cstring>
#include <limits>

namespace hefra::compiler::artifact {
namespace {
bool integer(const json::Value &v, int64_t &out) {
  auto n = v.getAsUINT64();
  if (!n || *n > INT64_MAX)
    return false;
  out = *n;
  return true;
}

bool row(const json::Value &v, Row &out) {
  auto *a = v.getAsArray();
  if (!a)
    return false;
  for (const auto &item : *a) {
    int64_t n;
    if (!integer(item, n))
      return false;
    out.push_back(n);
  }
  return true;
}

bool rows(const json::Value &v, std::vector<Row> &out) {
  auto *a = v.getAsArray();
  if (!a || a->empty())
    return false;
  for (const auto &item : *a) {
    out.emplace_back();
    if (!row(item, out.back()) || out.back().empty())
      return false;
  }
  return true;
}

bool logicalId(StringRef s) {
  if (s.empty() || !(llvm::isAlpha(s.front()) || s.front() == '_') ||
      !llvm::all_of(s, [](char c) {
        return llvm::isAlnum(c) || StringRef("_.@-").contains(c);
      }))
    return false;
  for (StringRef suffix : {".py", ".cubin", ".so", ".dll", ".bin", ".cpp"})
    if (s.ends_with_insensitive(suffix))
      return false;
  return true;
}

bool attrs(Operation *op, ArrayRef<StringRef> names) {
  return llvm::all_of(op->getAttrs(), [&](NamedAttribute a) {
    return llvm::is_contained(names, a.getName().getValue());
  });
}

bool portable(Operation *op) {
  // The ODS verifier has already checked the mandatory fields and types.
  // Reject additional properties, including discardable dialect attributes.
  if (isa<rns::PolyAddOp, rns::PolySubOp, rns::PolyNegOp, rns::PolyMulOp,
          rns::PolyMaddOp, rns::NttOp, rns::InttOp, rns::RescaleBasisOp,
          rns::RescaleLastOp, rns::ModRaiseOp, rns::ModDownOp, rns::CtPackOp,
          rns::CtUnpackOp, rns::PtUnpackOp, rns::EncodeCkksOp, rns::EmbedPOp>(
          op))
    return op->getAttrs().empty();
  if (isa<rns::DropLimbsOp>(op))
    return attrs(op, {"target_basis"});
  if (isa<rns::ModUpOp>(op))
    return attrs(op, {"digit_idx", "hefra.digit_width"});
  if (isa<rns::KeySwitchInnerOp>(op))
    return attrs(op, {"active_digit_ids"});
  if (isa<rns::AutomorphismOp>(op))
    return attrs(op, {"galois_elt"});
  if (isa<rns::ModReduceOp>(op))
    return attrs(op, {"basis"});
  if (isa<rns::EvkRefOp>(op))
    return attrs(op, {"key_name", "kind", "dir", "basis", "active_digits",
                      "galois_elt"});
  if (isa<rns::RawRefOp>(op))
    return attrs(op, {"raw_id", "shape", "dtype", "sha256", "byte_len"});
  if (isa<rns::PtRefOp>(op))
    return attrs(op, {"pt_id", "sha256", "byte_len"});
  if (isa<rns::OpaqueCallOp>(op))
    return attrs(op, {"callee", "contract_sha256", "params"});
  return isa<func::CallOp>(op) && attrs(op, {"callee"});
}

// Check an exact positive product without allowing an overflowing intermediate
// tensor dimension or reference length to alias a smaller payload.
bool sizeIs(ArrayRef<int64_t> shape, int64_t n, size_t limbs) {
  if (limbs > uint64_t(INT64_MAX / n))
    return false;
  int64_t size = n * int64_t(limbs);
  for (int64_t dim : shape) {
    if (size % dim)
      return false;
    size /= dim;
  }
  return size == 1;
}
} // namespace

std::string bits(double value) {
  uint64_t raw;
  std::memcpy(&raw, &value, sizeof(raw));
  return llvm::utohexstr(raw, true, 16);
}

// Internal v1 control: positional, canonical JSON. The only numbers on the
// wire are nonnegative integers. RN64 divisors are passed by bit pattern.
bool Control::read(const json::Value &v) {
  const auto *a = v.getAsArray();
  if (!a || a->size() != 13 || (*a)[0].getAsUINT64() != 1 ||
      !(*a)[1].getAsBoolean() || !(*a)[2].getAsBoolean() ||
      !(*a)[3].getAsBoolean())
    return false;
  research = *(*a)[1].getAsBoolean();
  compact = *(*a)[2].getAsBoolean();
  variable = *(*a)[3].getAsBoolean();
  if (!integer((*a)[4], n) || n < 2 || n > INT64_MAX / 2 || !row((*a)[5], q) ||
      q.empty() || q.size() > INT32_MAX || !row((*a)[6], p) ||
      !rows((*a)[7], levels) || !rows((*a)[8], partition) ||
      partition.size() > INT32_MAX || !(*a)[9].getAsArray())
    return false;
  for (const auto &region : *(*a)[9].getAsArray()) {
    const auto *r = region.getAsArray();
    int64_t level;
    if (!r || r->size() != 4 || !integer((*r)[0], level) || !level ||
        size_t(level) >= levels.size())
      return false;
    for (unsigned i = 1; i <= 3; ++i) {
      auto bits = (*r)[i].getAsString();
      if (!bits || bits->size() != 16 || !llvm::all_of(*bits, llvm::isHexDigit))
        return false;
    }
    regions.push_back({level, *(*r)[1].getAsString(), *(*r)[2].getAsString(),
                       *(*r)[3].getAsString()});
  }
  switches = !(*a)[10].getAsNull();
  if (switches) {
    auto *s = (*a)[10].getAsArray();
    if (!replay || !s)
      return false;
    for (auto &source : *s) {
      if (source.getAsNull()) {
        sources.push_back(std::nullopt);
        continue;
      }
      const auto *request = source.getAsArray();
      int64_t j, level;
      if (!request || request->size() != 3 || !integer((*request)[0], j) ||
          !integer((*request)[1], level) || size_t(level) >= levels.size() ||
          !(*request)[2].getAsString())
        return false;
      sources.push_back(
          SwitchSource{size_t(j), level, *(*request)[2].getAsString()});
    }
  }
  bootstrap = !(*a)[11].getAsNull();
  if (bootstrap) {
    auto *b = (*a)[11].getAsArray();
    if (!replay || !b || b->empty())
      return false;
    for (auto &item : *b) {
      Row plan;
      if (!row(item, plan) || plan.size() != 6 ||
          size_t(plan[1]) >= levels.size() ||
          size_t(plan[2]) >= levels.size() || plan[4] > 1 || plan[5] > 1 ||
          (plan[2] && (levels.size() < 4 || !plan[3])))
        return false;
      plans.push_back({size_t(plan[0]), size_t(plan[1]), size_t(plan[2]),
                       size_t(plan[3]), bool(plan[4]), bool(plan[5])});
    }
  }
  auto *d = (*a)[12].getAsArray();
  if (!d || (!d->empty() && d->size() != levels.size() - 1))
    return false;
  divisors.push_back(0);
  for (auto &item : *d) {
    auto s = item.getAsString();
    uint64_t raw;
    if (!s || s->size() != 16 || s->getAsInteger(16, raw))
      return false;
    double x;
    std::memcpy(&x, &raw, sizeof(x));
    if (!(x > 0 && std::isfinite(x)))
      return false;
    divisors.push_back(x);
  }
  return divisors.size() == levels.size() ||
         llvm::none_of(plans, [](Plan p) { return p.recoveryLevel; });
}

Scan::Scan(const BatchInput &input)
    : module(unwrap(input.module)), remaining(input.limits.memoryBytes) {
  c.replay = input.phase == HEFRA_COMPILER_STAGE1_REPLAY;
}

bool Scan::reject(const llvm::Twine &message) {
  if (result.status == HEFRA_COMPILER_OK)
    result = BatchResult::failure(HEFRA_COMPILER_DIAGNOSTIC, message.str());
  return false;
}

bool Scan::charge(uint64_t count, uint64_t bytes) {
  if (bytes && count > remaining / bytes) {
    result =
        BatchResult::failure(HEFRA_COMPILER_MEMORY_LIMIT,
                             "Gate 1B scan exceeds compiler memory budget");
    return false;
  }
  remaining -= count * bytes;
  return true;
}

bool Scan::classify(rns::BasisAttr attr) {
  if (bases.count(attr))
    return true;
  auto ids = attr.getIds();
  size_t cursor = 0;
  auto match = [&](ArrayRef<int64_t> universe) {
    for (int64_t id : universe)
      if (cursor < ids.size() && ids[cursor] == id)
        ++cursor;
  };
  match(c.q);
  size_t work = cursor;
  match(c.p);
  if (ids.empty() || cursor != ids.size())
    return reject("invalid ordered RNS basis");
  Basis basis;
  basis.aux = ids.size() - work;
  if (basis.aux <= c.p.size() &&
      ids.drop_front(work) == ArrayRef<int64_t>(c.p).take_front(basis.aux)) {
    for (auto [i, level] : llvm::enumerate(c.levels))
      if (ids.take_front(work) == ArrayRef<int64_t>(level)) {
        basis.level = i;
        break;
      }
  }
  bases.try_emplace(attr, basis);
  return true;
}

bool Scan::port(Value value, size_t index) {
  Type ty = value.getType();
  // QP introduction and sparse identities are per-value, not per-type.
  if (!types.count(ty)) {
    size_t id = ports.size();
    if (auto tensor = dyn_cast<RankedTensorType>(ty)) {
      auto dims = tensor.getShape();
      Type e = tensor.getElementType();
      if (dims.empty() ||
          llvm::any_of(dims, [](int64_t i) { return i <= 0; }) ||
          tensor.getEncoding())
        return reject("expected plain static tensor");
      StringRef dtype;
      if (e.isF64()) {
        if (dims.size() != 1 || dims.front() > c.n / 2)
          return reject("raw tensor exceeds slot capacity");
        dtype = "f64";
      } else if (e.isSignlessInteger(32))
        dtype = "i32";
      else if (e.isSignlessInteger(64))
        dtype = "i64";
      else if (e.isUnsignedInteger(32))
        dtype = "ui32";
      else if (e.isUnsignedInteger(64))
        dtype = "ui64";
      else
        return reject("unsupported RNS tensor type");
      ports.push_back(json::Object{
          {"kind", "tensor"}, {"shape", json::Array(dims)}, {"dtype", dtype}});
    } else {
      rns::BasisAttr attr;
      StringRef ctx, keyset, domain;
      FloatAttr scale;
      auto common = [&](auto t) {
        attr = t.getBasis();
        ctx = t.getCtx().getValue();
      };
      if (auto t = dyn_cast<rns::PolyType>(ty))
        common(t);
      else if (auto t = dyn_cast<rns::CtType>(ty)) {
        common(t);
        keyset = t.getKeyset().getValue();
        domain = t.getDomain();
        scale = t.getScale();
      } else if (auto t = dyn_cast<rns::PtType>(ty)) {
        common(t);
        domain = t.getDomain();
        scale = t.getScale();
      } else if (auto t = dyn_cast<rns::EvkType>(ty)) {
        common(t);
        keyset = t.getKeyset().getValue();
      }
      if (!attr || ctx != "ctx0")
        return reject("unexpected RNS port type or context");
      if (!classify(attr))
        return false;
      Basis basis = bases.lookup(attr);
      if (isa<rns::CtType, rns::EvkType>(ty) && !logicalId(keyset))
        return reject("invalid RNS keyset");
      if (auto evk = dyn_cast<rns::EvkType>(ty)) {
        if (!basis.extended())
          return reject("invalid B || P transition");
        // The portable ODS pass already checked direction and parity.
        auto g = evk.getGaloisElt();
        if ((evk.getKind() == "cross" && !logicalId(evk.getDst().getValue())) ||
            (g && (*g <= 0 || *g >= 2 * c.n ||
                   (evk.getKind() == "conj" && *g != 2 * c.n - 1))))
          return reject("invalid EVK kind, direction or Galois element");
      } else if (isa<rns::CtType, rns::PtType>(ty)) {
        bool qp = index && isa<rns::PtType>(ty) && basis.extended() &&
                  size_t(basis.level) + 3 >= c.levels.size() &&
                  basis.aux == c.p.size();
        if (domain != "ntt" || (!basis.working() && !qp))
          return reject("invalid aggregate domain or working level");
        if (!scale || !scale.getType().isF64() ||
            !scale.getValue().isFinite() || !(scale.getValueAsDouble() > 0))
          return reject("scale must be a positive finite binary64");
        if (!charge(attr.getIds().size(), 128))
          return false;
        json::Object port{{"ctx", ctx},
                          {"basis", json::Array(attr.getIds())},
                          {"domain", domain},
                          {"scale_bits", bits(scale.getValueAsDouble())}};
        if (auto t = dyn_cast<rns::CtType>(ty)) {
          port["kind"] = "rns.ct";
          port["ncomp"] = t.getNcomp();
          port["keyset"] = keyset;
        } else
          port["kind"] = "rns.pt";
        ports.push_back(std::move(port));
      }
    }
    types.try_emplace(ty, id);
  }
  if (auto pt = dyn_cast<rns::PtType>(ty)) {
    Basis b = bases.lookup(pt.getBasis());
    if (!b.working() &&
        (!index || b.level != c.regions[index - 1].level ||
         b.aux != c.p.size() || !value.getDefiningOp<rns::PtRefOp>()))
      return reject("uncontrolled QP PT");
  }
  if (!c.replay)
    return true;
  StringRef key;
  if (auto t = dyn_cast<rns::CtType>(ty)) {
    key = t.getKeyset().getValue();
    if (!index && c.switches) {
      ctIndex.try_emplace(value, cts.size());
      cts.push_back(value);
    }
  } else if (auto t = dyn_cast<rns::EvkType>(ty))
    key = t.getKeyset().getValue();
  if (key.starts_with("boot_sparse_"))
    sparse.insert(value);
  else if (!key.empty() && key != "ks0")
    unrelated = true;
  return true;
}

bool Scan::operation(Operation *op, size_t index, size_t position) {
  if (!portable(op) || op->getNumRegions() || !op->getNumResults())
    return reject("unexpected Stage 1 operation or attributes: " +
                  op->getName().getStringRef());
  for (Value y : op->getResults())
    if (!port(y, index))
      return false;
  Value out = op->getResult(0);
  if (auto ref = dyn_cast<rns::RawRefOp>(op)) {
    if (!logicalId(ref.getRawId()))
      return reject("raw reference type mismatch");
    if (rawIds.try_emplace(ref.getRawId(), op->getAttrDictionary())
            .first->second != op->getAttrDictionary())
      return reject("conflicting raw_id references");
    if (!charge(ref.getRawId().size(), 8) || !charge(1, 1536))
      return false;
    raw.push_back(json::Object{{"raw_id", ref.getRawId()},
                               {"sha256", ref.getSha256()},
                               {"shape", json::Array(ref.getShape())},
                               {"dtype", ref.getDtype()},
                               {"byte_len", ref.getByteLenAttr().getInt()}});
  } else if (auto ref = dyn_cast<rns::PtRefOp>(op)) {
    auto ids = ref.getPt().getType().getBasis().getIds();
    auto bytes = ref.getByteLenAttr().getInt();
    if (!logicalId(ref.getPtId()) || bytes % c.n ||
        !(uint64_t(bytes / c.n) == 8 * ids.size() ||
          (uint64_t(bytes / c.n) == 4 * ids.size() &&
           llvm::all_of(ids,
                        [](int64_t m) { return m < (int64_t(1) << 32); }))))
      return reject("pt reference type mismatch");
    if (!charge(ref.getPtId().size(), 8) || !charge(1, 1536))
      return false;
    pt.push_back(json::Object{{"pt_id", ref.getPtId()},
                              {"sha256", ref.getSha256()},
                              {"byte_len", bytes},
                              {"port", types.lookup(out.getType())}});
  } else if (auto ref = dyn_cast<rns::EvkRefOp>(op)) {
    if (!reference(ref))
      return false;
    if (!index && ref.getKind() == "cross")
      crosses.push_back(position);
  } else if (isa<rns::OpaqueCallOp>(op)) {
    if (!c.research)
      return reject("opaque call requires research opt-in");
    for (Value x : op->getOperands())
      if (isa<rns::EvkType>(x.getType())) {
        auto key = x.getDefiningOp<rns::EvkRefOp>();
        if (!key)
          return reject("opaque EVK requirement mismatch");
        coverage[layoutIndex.lookup(key.getKeyName())].opaque = true;
      }
    opaques.push_back(json::Array{position, json::Array()});
    events.push_back(op);
  } else if (auto reduce = dyn_cast<rns::ModReduceOp>(op)) {
    if (!sizeIs(reduce.getInAcc().getType().getShape(), c.n,
                reduce.getBasis().getIds().size()))
      return reject("mod_reduce accumulator size mismatch");
  } else if (isa<rns::ModRaiseOp, rns::EmbedPOp, rns::RescaleBasisOp,
                 rns::RescaleLastOp>(op)) {
    auto a = cast<rns::PolyType>(op->getOperand(0).getType()).getBasis();
    auto b = cast<rns::PolyType>(out.getType()).getBasis();
    Basis x = bases.lookup(a), y = bases.lookup(b);
    if (isa<rns::ModRaiseOp>(op)) {
      if (!x.working() || !y.working() || x.level ||
          size_t(y.level) + 1 != c.levels.size())
        return reject("mod_raise requires bottom to top working basis");
      raises.push_back(position);
    } else if (isa<rns::EmbedPOp>(op)) {
      if (!index || !x.working() || x.level != c.regions[index - 1].level ||
          y.level != x.level || y.aux != c.p.size())
        return reject("unplanned or invalid C2S EmbedP");
    } else {
      auto src = a.getIds(), dst = b.getIds();
      if (!x.working() || !y.working() || x.level != y.level + 1 ||
          src.size() <= dst.size() || src.size() - dst.size() > 2 ||
          !llvm::all_of(dst,
                        [&](auto m) { return llvm::is_contained(src, m); }))
        return reject("unsupported RNS rescale transition");
    }
  }
  if (!switching(op))
    return false;
  if (!opaques.empty()) {
    SmallVector<size_t, 2> dep;
    for (Value x : op->getOperands()) {
      auto it = dependencies.find(x);
      if (it != dependencies.end())
        llvm::append_range(dep, it->second);
    }
    if (isa<rns::OpaqueCallOp>(op))
      dep.push_back(opaques.size() - 1);
    if (!dep.empty()) {
      llvm::sort(dep);
      dep.erase(std::unique(dep.begin(), dep.end()), dep.end());
      if (!charge(op->getNumResults(), dep.size() * sizeof(size_t)))
        return false;
      for (Value y : op->getResults())
        dependencies.try_emplace(y, dep);
    }
  }
  return true;
}

bool Scan::function(func::FuncOp fn, size_t index) {
  if (!isa<UnknownLoc>(fn.getLoc()))
    return reject(index ? "nonportable C2S function location"
                        : "nonportable debug locations in bytecode");
  if (!index && (!logicalId(fn.getSymName()) ||
                 !attrs(fn, {"sym_name", "function_type"})))
    return reject("invalid function metadata");
  Block &block = fn.getBody().front();
  Values live;
  for (auto arg : block.getArguments()) {
    if (!isa<UnknownLoc>(arg.getLoc()))
      return reject(index ? "nonportable C2S function location"
                          : "nonportable debug locations in bytecode");
    if (!charge(1, 512) || !port(arg, index))
      return false;
    live.insert(arg);
    if (!index) {
      if (!isa<rns::CtType, rns::PtType, RankedTensorType>(arg.getType()))
        return reject("invalid function input type");
      inputs.push_back(types.lookup(arg.getType()));
    }
  }
  size_t position = 0;
  for (Operation &op : block) {
    if (!isa<UnknownLoc>(op.getLoc()))
      return reject(index ? "invalid function-local RNS SSA"
                          : "nonportable debug locations in bytecode");
    if (!llvm::all_of(op.getOperands(),
                      [&](Value x) { return live.contains(x); }))
      return reject("invalid function-local RNS SSA");
    if (!charge(1, 160) || !charge(op.getNumResults(), 352))
      return false;
    if (!index)
      body.push_back(&op);
    if (isa<func::ReturnOp>(op))
      continue;
    if (!operation(&op, index, position++))
      return false;
    live.insert(op.result_begin(), op.result_end());
  }
  return true;
}

bool Scan::run() {
  std::string error;
  {
    ScopedDiagnosticHandler handler(module.getContext(), [&](Diagnostic &d) {
      if (error.empty() && d.getSeverity() == DiagnosticSeverity::Error)
        error = d.str();
    });
    auto pm = PassManager::on<ModuleOp>(module.getContext());
    pm.addPass(createVerifyRnsArtifactPass());
    // Portable mode unconditionally invokes mlir::verify itself.
    pm.enableVerifier(false);
    if (failed(pm.run(module)))
      return reject("native Gate 1B rejected the RNS module: " + error);
  }
  if (!attrs(module, {"rns.crypto_context", "hefra.handoff_sha256",
                      "hefra.research_opaque", "hefra.bootstrap_plan_sha256",
                      "hefra.keyswitch_plan_sha256", "hefra.region_binding"}) ||
      !module->hasAttr("rns.crypto_context"))
    return reject("module crypto context or attributes mismatch");
  if (!isa<UnknownLoc>(module.getLoc()))
    return reject("nonportable debug locations in bytecode");
  if (module->hasAttr("hefra.research_opaque") &&
      !module->getAttrOfType<BoolAttr>("hefra.research_opaque"))
    return reject("invalid module research authorization");
  for (auto fn : module.getOps<func::FuncOp>())
    functions.push_back(fn);
  if (functions.size() != c.regions.size() + 1)
    return reject("C2S Region function layout");
  if (!c.regions.empty() && !c.research)
    return reject("C2S requires research opt-in");
  for (auto [index, fn] : llvm::enumerate(functions))
    if (!function(fn, index))
      return false;
  if (!checkVariable())
    return false;
  // A wrong private port also invalidates its caller's rescale. Diagnose
  // the definition first, before replaying calls, just like the oracle.
  definitions = regionEvidence(*this);
  if ((c.replay && !replayBootstrap()) || (c.switches && !replaySwitches()))
    return false;
  auto returns = body.back()->getOperands();
  if (returns.empty())
    return reject("expected nonempty static returns");
  for (auto [j, value] : llvm::enumerate(returns)) {
    if (!isa<rns::CtType, rns::PtType>(value.getType()))
      return reject("invalid function output type");
    outputs.push_back(types.lookup(value.getType()));
    for (size_t i : dependencies.lookup(value)) {
      if (!charge(1, 128))
        return false;
      (*opaques[i].getAsArray())[1].getAsArray()->push_back(j);
    }
  }
  auto research = module->getAttrOfType<BoolAttr>("hefra.research_opaque");
  if (bool(research && research.getValue()) != !opaques.empty())
    return reject("opaque import declarations or research authorization do not "
                  "match bytecode");
  return report();
}

bool Scan::report() {
  json::Array layouts, ctTypes;
  if (c.compact)
    for (const Coverage &key : coverage) {
      if (key.opaque)
        continue;
      json::Array work;
      for (auto q : c.q)
        if (key.primes.contains(q))
          work.push_back(q);
      layouts.push_back(
          json::Array{key.name, key.count, key.width, std::move(work)});
    }
  for (Value value : cts)
    ctTypes.push_back(types.lookup(value.getType()));
  json::Object out{{"version", 1},
                   {"function", functions.front().getSymName()},
                   {"definitions", std::move(definitions)},
                   {"ports", std::move(ports)},
                   {"inputs", std::move(inputs)},
                   {"outputs", std::move(outputs)},
                   {"raw_blobs", std::move(raw)},
                   {"pt_blobs", std::move(pt)},
                   {"evks", std::move(evks)},
                   {"layouts", std::move(layouts)},
                   {"opaques", std::move(opaques)},
                   {"cts", std::move(ctTypes)},
                   {"events", std::move(switchEvents)},
                   {"raises", raises.size()},
                   {"sse", std::move(weights)},
                   {"bootstrap", std::move(observations)}};
  llvm::raw_string_ostream(result.report) << json::Value(std::move(out));
  return charge(result.report.size(), 1);
}
} // namespace hefra::compiler::artifact

namespace hefra::compiler {
BatchResult scanArtifact(const BatchInput &input) {
  if (!input.inputs.empty() || !input.outputs.empty() || !input.module.ptr ||
      (input.phase != HEFRA_COMPILER_STAGE1_DERIVE &&
       input.phase != HEFRA_COMPILER_STAGE1_REPLAY))
    return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT,
                                "invalid Gate 1B batch");
  artifact::Scan scan(input);
  if (!scan.charge(input.control.size(), 12))
    return std::move(scan.result);
  auto parsed = llvm::json::parse(input.control);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT,
                                "invalid Gate 1B JSON");
  }
  std::string canonical;
  llvm::raw_string_ostream(canonical) << *parsed;
  if (canonical != input.control || !scan.c.read(*parsed))
    return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT,
                                "invalid Gate 1B v1 control");
  if (!scan.run() && scan.result.status == HEFRA_COMPILER_OK)
    return BatchResult::failure(HEFRA_COMPILER_INTERNAL_ERROR,
                                "missing Gate 1B diagnostic");
  return std::move(scan.result);
}
} // namespace hefra::compiler
