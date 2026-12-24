#include "Logical.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include <set>

namespace hefra::compiler::physical {
namespace {
Type unbox(Type t) {
  auto tensor = dyn_cast<RankedTensorType>(t);
  return tensor && !tensor.getRank() ? tensor.getElementType() : t;
}
ArrayRef<int64_t> basis(Type t) {
  t = unbox(t);
  if (auto poly = dyn_cast<rns::PolyType>(t))
    return poly.getBasis().getIds();
  if (auto ct = dyn_cast<rns::CtType>(t))
    return ct.getBasis().getIds();
  if (auto pt = dyn_cast<rns::PtType>(t))
    return pt.getBasis().getIds();
  return {};
}
uint64_t extent(Type t, uint64_t row) {
  if (auto tensor = dyn_cast<RankedTensorType>(t); tensor && tensor.getRank()) {
    auto word = dyn_cast<IntegerType>(tensor.getElementType());
    if (!word || !tensor.hasStaticShape() ||
        (word.getWidth() != 32 && word.getWidth() != 64))
      return 0;
    uint64_t size = word.getWidth() / 8;
    for (int64_t dim : tensor.getShape()) {
      if (!dim || size > uint64_t(INT64_MAX / dim))
        return 0;
      size *= dim;
    }
    return size;
  }
  if (auto ct = dyn_cast<rns::CtType>(unbox(t))) {
    if (ct.getNcomp() <= 0 || row > uint64_t(INT64_MAX / ct.getNcomp()))
      return 0;
    row *= ct.getNcomp();
  }
  auto count = basis(t).size();
  return count <= INT64_MAX / row ? count * row : 0;
}

bool reader(StringRef name) {
  return llvm::StringSwitch<bool>(name)
      .Cases({"rns.poly_add", "rns.poly_sub", "rns.poly_neg", "rns.poly_mul",
              "rns.poly_madd", "rns.automorphism", "rns.drop_limbs", "rns.intt",
              "rns.ct_pack", "flow.dispatch"},
             true)
      .Default(false);
}
bool primitive(StringRef name) {
  return reader(name) ||
         llvm::StringSwitch<bool>(name)
             .Cases({"rns.ntt", "rns.mod_up", "rns.mod_raise", "rns.mod_down",
                     "rns.key_switch_inner", "rns.embed_p", "rns.rescale_last",
                     "rns.rescale_basis", "rns.ct_unpack", "rns.pt_unpack",
                     "rns.mod_reduce", "rns.encode_ckks"},
                    true)
             .Default(false);
}
// A repeated capture counts once per logical consumer, even when two
// independent boxing casts lead to the same dispatch.
unsigned ptReaders(Value src, Value out) {
  auto pt = dyn_cast<rns::PtType>(unbox(src.getType()));
  auto poly = dyn_cast<rns::PolyType>(unbox(out.getType()));
  if (!pt || !poly || pt.getCtx() != poly.getCtx() ||
      pt.getBasis() != poly.getBasis() || pt.getDomain() != "ntt" ||
      poly.getDomain() != "ntt")
    return 0;
  SmallVector<Value> pending{out};
  llvm::SmallPtrSet<Operation *, 8> seen;
  while (!pending.empty())
    for (Operation *user : pending.pop_back_val().getUsers()) {
      if (isa<UnrealizedConversionCastOp>(user) && user->getNumResults() == 1)
        pending.push_back(user->getResult(0));
      else if (reader(user->getName().getStringRef()))
        seen.insert(user);
      else
        return 0;
    }
  return seen.size();
}

struct Config {
  uint32_t n, width, units, view, ks, limit;
  SmallVector<int64_t> working;
  std::vector<SmallVector<int64_t>> partition;
};
// Same ordered working catalogue as _crt_indices; a custom digit width
// partitions the global catalogue, NOT the active prefix.
int scratch(Operation *op, const Config &cfg) {
  auto name = op->getName().getStringRef();
  if (name != "rns.mod_up" && name != "rns.mod_raise" &&
      name != "rns.mod_down" && name != "rns.rescale_last" &&
      name != "rns.rescale_basis")
    return 0;
  auto src = basis(op->getOperand(0).getType());
  if (name == "rns.mod_raise")
    return src.size();
  if (name == "rns.mod_up") {
    auto digit = op->getAttrOfType<IntegerAttr>("digit_idx");
    if (!digit || digit.getInt() < 0)
      return -1;
    uint64_t i = digit.getInt();
    ArrayRef<int64_t> ids;
    if (auto attr = op->getAttrOfType<IntegerAttr>("hefra.digit_width")) {
      if (attr.getInt() <= 0 || cfg.working.empty() ||
          i > (cfg.working.size() - 1) / attr.getInt())
        return -1;
      ids = ArrayRef<int64_t>(cfg.working)
                .drop_front(i * attr.getInt())
                .take_front(attr.getInt());
    } else {
      if (i >= cfg.partition.size())
        return -1;
      ids = cfg.partition[i];
    }
    int count = llvm::count_if(
        ids, [&](auto id) { return llvm::is_contained(src, id); });
    return count ? count : -1;
  }
  auto dst = basis(op->getResult(0).getType());
  if (src.size() <= dst.size() ||
      !llvm::all_of(dst, [&](auto id) { return llvm::is_contained(src, id); }))
    return -1;
  return src.size() - dst.size();
}

bool readIds(Reader &in, SmallVectorImpl<int64_t> &ids) {
  auto count = in.u32();
  if (!in.ok || count > in.data.size() / 8)
    return false;
  for (uint32_t i = 0; i < count; ++i)
    ids.push_back(in.u64());
  return true;
}
bool readParams(Reader &in, Index &index, Builder &b) {
  uint32_t count = in.u32();
  if (!in.ok || count > in.data.size() / 20)
    return false;
  for (uint32_t i = 0; i < count; ++i) {
    Parameter p{in.text(), in.text(), in.u64(), {}};
    auto scheme = in.text();
    if (!in.ok ||
        (p.scope != "evk" && p.scope != "pt" && p.scope != "coeff" &&
         p.scope != "raw") ||
        p.key.empty() || !p.size || p.size > INT64_MAX)
      return false;
    if (!scheme.empty()) {
      SmallVector<int64_t> ids;
      if (p.scope != "evk" || scheme.size() != 64 || !readIds(in, ids))
        return false;
      uint32_t n = in.u32();
      if (!in.ok || n > in.data.size() / 4)
        return false;
      SmallVector<int32_t> digits;
      for (uint32_t d = 0; d < n; ++d)
        digits.push_back(in.u32());
      p.source = b.getDictionaryAttr(
          {b.getNamedAttr("basis", b.getDenseI64ArrayAttr(ids)),
           b.getNamedAttr("digits", b.getDenseI32ArrayAttr(digits)),
           b.getNamedAttr("scheme_id", b.getStringAttr(scheme))});
    }
    index.parameters.push_back(p);
  }
  return true;
}

bool geometry(ValueRange args) {
  if (args.size() < 7)
    return false;
  uint64_t product = 1;
  for (unsigned i = 0; i < 7; ++i) {
    auto *op = args[i].getDefiningOp();
    if (!op || op->getName().getStringRef() != "arith.constant")
      return false;
    auto a = op->getAttrOfType<IntegerAttr>("value");
    if (!a || !a.getValue().isIntN(32))
      return false;
    uint64_t dim = a.getValue().getZExtValue();
    if (i == 6)
      return dim == 0;
    if (i == 3)
      product = 1;
    if (!dim || product > UINT64_MAX / dim)
      return false;
    product *= dim;
  }
  return false;
}

bool outline(OpBuilder &b, Index &idx, const Config &cfg, Operation *impl,
             FunctionType sig, DictionaryAttr attrs, StringRef route) {
  auto name = impl->getName().getStringRef();
  auto loc = b.getUnknownLoc();
  auto symbol = b.getStringAttr("m0_k" + std::to_string(idx.kernels.size()));
  auto entry = FlatSymbolRefAttr::get(b.getContext(), "entry");
  auto rows = basis(sig.getResult(0)).size();
  int digits = scratch(impl, cfg);
  if (!rows || rows > UINT32_MAX || digits < 0 || digits >= (1 << 29))
    return false;
  flow::ExecutableOp exe;
  if (auto original = dyn_cast<flow::ExecutableOp>(impl)) {
    if (impl->hasAttr("hefra.ntt_crt")) {
      auto fn = original.lookupSymbol<func::FuncOp>("entry");
      if (!fn || fn.getFunctionType() != sig)
        return false;
    }
    exe = cast<flow::ExecutableOp>(b.clone(*impl));
    exe->setAttr("hefra.flow_symbol", impl->getAttr("sym_name"));
    exe->setAttr("sym_name", symbol);
  } else {
    exe = flow::ExecutableOp::create(b, loc, symbol);
    exe->setAttr("hefra.primitive",
                 b.getStringAttr(route.empty() ? name : route));
    OpBuilder::InsertionGuard guard(b);
    b.createBlock(&exe.getBody());
    flow::ExecutableExportOp::create(b, loc, entry);
    auto fn = func::FuncOp::create(b, loc, "entry", sig);
    Block *block = fn.addEntryBlock();
    b.setInsertionPointToStart(block);
    OperationState state(loc, name);
    state.addOperands(block->getArguments());
    state.addTypes(sig.getResults());
    state.addAttributes(attrs.getValue());
    auto *op = b.create(state);
    func::ReturnOp::create(b, loc, op->getResults());
  }
  uint32_t lanes = std::clamp(cfg.units, 2u, 16u);
  auto target =
      std::clamp(cfg.n / lanes, 256u, std::min(1024u, 4096u / cfg.width));
  uint32_t tile = std::min(cfg.n, target >= 1024  ? 1024u
                                  : target >= 512 ? 512u
                                                  : 256u);
  if (cfg.n >= 256)
    tile = std::min(tile, cfg.n / 2);
  if (name == "rns.encode_ckks" || name == "rns.ntt" || name == "rns.intt")
    tile = cfg.n;
  exe->setAttr("hefra.tile_n", b.getI64IntegerAttr(tile));
  exe->setAttr("hefra.local_scratch_bytes", b.getI64IntegerAttr(8LL * digits));
  exe->setAttr("hefra.local_scratch_align",
               b.getI64IntegerAttr(digits ? 8 : 0));
  idx.kernels.push_back({SymbolRefAttr::get(symbol, {entry}),
                         (cfg.n - 1) / tile + 1,
                         digits || !route.empty() ? 1 : int64_t(rows),
                         route == "raw" ? 40ULL * cfg.n : 0});
  idx.caps[1] = std::max(idx.caps[1], idx.kernels.back().workspace);
  return true;
}

// Pin the entire distinct read set before eviction. Insertion sequence is
// the Python resident dict tie-break for equally recent occupants.
bool schedule(Index &index, uint32_t limit) {
  using Key = std::tuple<uint32_t, uint32_t, uint32_t>;
  struct Resident {
    uint32_t slot = UINT32_MAX, touch = 0, sequence = 0;
  };
  std::vector<Resident> live(index.parameters.size());
  std::set<Key> lru;
  uint32_t sequence = 0;
  bool evict = limit < index.parameters.size();
  for (auto [i, site] : llvm::enumerate(index.sites)) {
    llvm::SmallSetVector<uint32_t, 4> needed;
    for (auto port : site.ports)
      if (port.root >= 2)
        needed.insert(port.root - 2);
    if (needed.size() > limit)
      return false;
    if (evict)
      for (auto p : needed)
        lru.erase({live[p].touch, live[p].sequence, p});
    for (auto p : needed) {
      auto &row = live[p];
      if (row.slot == UINT32_MAX) {
        if (index.caps.size() - 2 < limit) {
          row.slot = index.caps.size() - 2;
          index.caps.push_back(0);
        } else {
          auto victim = std::get<2>(*lru.begin());
          lru.erase(lru.begin());
          row.slot = std::exchange(live[victim].slot, UINT32_MAX);
        }
        row.sequence = sequence++;
        auto &cap = index.caps[2 + row.slot];
        cap = std::max(cap, index.parameters[p].size);
        site.loads.emplace_back(p, row.slot);
      }
      row.touch = i;
    }
    if (evict)
      for (auto p : needed)
        lru.emplace(live[p].touch, live[p].sequence, p);
    for (auto &port : site.ports)
      if (port.root >= 2)
        port.root = 2 + live[port.root - 2].slot;
  }
  return true;
}
} // namespace

BatchResult logical(const BatchInput &input, Reader in) {
  ModuleOp flow = unwrap(input.module);
  auto *ctx = flow.getContext();
  OpBuilder b(ctx);
  Config cfg{in.u32(), in.u32(), in.u32(), in.u32(), in.u32(), in.u32()};
  uint32_t evidence = in.u32();
  if (evidence > 1 || !cfg.n || (cfg.width != 4 && cfg.width != 8) ||
      cfg.view > 3 || !cfg.ks || cfg.ks > 4 || !cfg.limit ||
      !readIds(in, cfg.working))
    return invalid("invalid physical configuration");
  uint32_t digits = in.u32();
  if (!in.ok || digits > in.data.size() / 4)
    return invalid("invalid physical digit partition");
  for (unsigned i = 0; i < digits; ++i)
    if (!readIds(in, cfg.partition.emplace_back()))
      return invalid("invalid physical digit partition");
  Index idx;
  if (!readParams(in, idx, b))
    return invalid("invalid logical parameter catalogue");
  uint32_t refs = in.u32();
  if (!in.ok || in.data.size() != 8ULL * refs)
    return invalid("invalid physical parameter references");
  bool sole = cfg.view == 3 && refs == 1;
  idx.caps.resize(2);
  idx.host = hostOf(flow);
  idx.affinity = flow->getAttrOfType<flow::DeviceAffinityAttr>("flow.affinity");
  auto crypto = flow->getAttr("rns.crypto_context");
  if (!idx.host || !crypto || !idx.affinity ||
      idx.affinity.getQueues().size() != 1 ||
      !isa<IntegerAttr>(idx.affinity.getQueues()[0]) ||
      !cast<IntegerAttr>(idx.affinity.getQueues()[0]).getValue().isZero())
    return invalid("CPU dispatch requires a single queue");
  OwningOpRef<ModuleOp> module(ModuleOp::create(b.getUnknownLoc()));
  (*module)->setAttr("rns.crypto_context", crypto);
  b.setInsertionPointToEnd(module->getBody());
  SymbolTable symbols(flow);
  using Signature = std::pair<std::pair<StringAttr, FunctionType>,
                              std::pair<DictionaryAttr, StringAttr>>;
  DenseMap<Signature, uint32_t> entries;
  struct Definition {
    uint32_t id;
    bool external, canonical;
    Value source;
  };
  DenseMap<Value, Definition> definitions;
  auto define = [&](Value v, int64_t t) {
    auto size = extent(v.getType(), uint64_t(cfg.width) * cfg.n);
    if (!size || size > INT64_MAX - idx.naive ||
        idx.values.size() >= UINT32_MAX)
      return false;
    idx.naive += size;
    definitions[v] = {uint32_t(idx.values.size()), false, false, v};
    idx.values.push_back({t, t, size});
    return true;
  };
  for (auto arg : idx.host.getArguments())
    if (!define(arg, -1))
      return invalid("invalid arena input extent");
  int8_t fmt = cfg.width == 4 ? 1 : 2;
  uint64_t budget = input.limits.memoryBytes;
  for (Operation &op : idx.host.front()) {
    uint64_t estimate =
        256 + uint64_t(op.getNumOperands() + op.getNumResults()) * 64;
    if (estimate > budget)
      return exhausted();
    budget -= estimate;
    auto name = op.getName().getStringRef();
    ValueRange args = op.getOperands();
    int64_t time = idx.sites.size();
    if (isa<func::ReturnOp>(op)) {
      for (auto v : args) {
        auto def = definitions.lookup(v);
        if (!def.source || def.external ||
            !isa<rns::CtType>(unbox(v.getType())))
          return invalid("expected one or more returned ciphertexts");
        idx.returned.push_back(def.id);
        idx.values[def.id].end = time;
      }
      continue;
    }
    if (name == "arith.constant" || name == "rns.raw_ref")
      continue;
    if (isa<UnrealizedConversionCastOp>(op)) {
      if (args.size() != 1 || op.getNumResults() != 1 ||
          !definitions.count(args[0]) ||
          unbox(args[0].getType()) != unbox(op.getResult(0).getType()))
        return invalid("invalid polynomial boxing cast");
      definitions[op.getResult(0)] = definitions.lookup(args[0]);
      continue;
    }
    StringRef route;
    uint32_t param = 0;
    if (name == "rns.pt_ref" || name == "rns.evk_ref" ||
        name == "rns.encode_ckks") {
      param = in.u32();
      auto canonical = in.u32();
      if (!in.ok || param >= idx.parameters.size() || canonical > 1 ||
          op.getNumResults() != 1)
        return invalid("invalid logical parameter reference");
      auto scope = idx.parameters[param].scope;
      if (name == "rns.evk_ref"  ? scope != "evk"
          : name == "rns.pt_ref" ? scope != "pt"
                                 : scope == "evk")
        return invalid("invalid logical parameter scope");
      if (scope == "evk" || scope == "pt") {
        auto v = op.getResult(0);
        definitions[v] = {param, true, bool(canonical), v};
        continue;
      }
      route = scope;
    }
    if (!primitive(name) || !op.getNumResults() || time >= INT32_MAX)
      return invalid("unsupported logical CPU instruction or site count");
    Operation *impl = &op;
    if (auto dispatch = dyn_cast<flow::DispatchOp>(op)) {
      auto ref = dispatch.getCallee();
      if (!geometry(args) || dispatch.getAffinity() != idx.affinity)
        return invalid(
            "invalid static launch dimensions or nonlocal CPU dispatch");
      if (ref.getNestedReferences().size() != 1 ||
          ref.getLeafReference().getValue() != "entry" ||
          !(impl = symbols.lookup(ref.getRootReference())) ||
          !isa<flow::ExecutableOp>(impl))
        return invalid("unknown pointwise export");
      args = args.drop_front(7);
    }
    NamedAttrList attrs(impl->getAttrs());
    // Physical reader counts and EVK coordinates belong to this plan only.
    if (name == "rns.pt_unpack")
      attrs.erase("hefra.pt_readers");
    if (name == "rns.pt_unpack" && cfg.view) {
      auto def = definitions.lookup(args.front());
      if (!def.source)
        return invalid("missing PT source");
      auto count = ptReaders(def.source, op.getResult(0));
      if (count && !def.external &&
          def.source.getDefiningOp<rns::EncodeCkksOp>()) {
        definitions[op.getResult(0)] = def;
        continue;
      }
      if (count && cfg.view >= 2 && def.external && def.canonical) {
        if (sole) {
          definitions[op.getResult(0)] = def;
          continue;
        }
        attrs.set("hefra.pt_readers", b.getI32IntegerAttr(count));
      }
    }
    if (name == "rns.key_switch_inner") {
      auto def = definitions.lookup(args.back());
      if (!def.external || idx.parameters[def.id].scope != "evk")
        return invalid("missing logical EVK reference");
      attrs.erase("hefra.ks_digits");
      attrs.erase("hefra.evk_source");
      if (cfg.ks > 1)
        attrs.set("hefra.ks_digits", b.getI32IntegerAttr(cfg.ks));
      if (auto source = idx.parameters[def.id].source)
        attrs.set("hefra.evk_source", source);
    }
    auto signature = b.getFunctionType(args.getTypes(), op.getResultTypes());
    auto dict = attrs.getDictionary(ctx);
    Signature key{{impl->getName().getIdentifier(), signature},
                  {dict, b.getStringAttr(route)}};
    auto [it, inserted] = entries.try_emplace(key, idx.kernels.size());
    if (inserted && !outline(b, idx, cfg, impl, signature, dict, route))
      return invalid("invalid NTT-CRT dispatch placement or capture types, or "
                     "CRT scratch size");
    auto &site = idx.sites.emplace_back();
    site.ordinal = it->second;
    site.reads = args.size();
    for (auto arg : args) {
      auto def = definitions.lookup(arg);
      if (!route.empty() || def.external) {
        uint32_t p = route.empty() ? def.id : param;
        auto &rec = idx.parameters[p];
        int8_t form = rec.scope == "coeff" ? 3 : rec.scope == "raw" ? 4 : fmt;
        site.ports.push_back({p + 2, form, rec.size});
      } else {
        if (!def.source)
          return invalid("undefined logical operand");
        idx.values[def.id].end = time;
        site.ports.push_back(
            {0, int8_t(name == "rns.mod_reduce" ? 0 : fmt), def.id});
      }
    }
    for (auto v : op.getResults()) {
      if (!define(v, time))
        return invalid("invalid arena interval");
      site.ports.push_back({0, fmt, idx.values.size() - 1});
    }
    if (auto work = idx.kernels[site.ordinal].workspace)
      site.ports.push_back({1, 0, work});
  }
  if (!in.done() || idx.returned.empty())
    return invalid("incomplete logical parameter or return table");
  if (!schedule(idx, cfg.limit))
    return invalid("simultaneous parameter operands exceed slot budget");
  auto result = buildStream(*module, idx, input.limits.memoryBytes);
  if (evidence && result.status == HEFRA_COMPILER_OK) {
    Writer w{result.report};
    for (auto &v : idx.values) {
      w.u64(v.begin);
      w.u64(v.end);
      w.u64(v.size);
      w.u64(v.offset);
    }
  }
  return result;
}
} // namespace hefra::compiler::physical
