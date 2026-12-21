// Same-source digit and component proofs on pre-CSE RNS. Scheme policy and
// canonical site digests are independently reconstructed on the Python side.
#include "ArtifactScan.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

namespace hefra::compiler::artifact {

bool Scan::active(Basis basis, int64_t width, SmallVectorImpl<int32_t> &ids) {
  if (width < 0 || uint64_t(width) > c.q.size())
    return reject("invalid KeySwitch scheme dimensions");
  auto &work = c.levels[basis.level];
  auto intersects = [&](ArrayRef<int64_t> row) {
    return llvm::any_of(row,
                        [&](int64_t q) { return llvm::is_contained(work, q); });
  };
  if (!width) {
    if (basis.aux != c.p.size())
      return reject("invalid fixed KeySwitch P");
    for (auto [i, row] : llvm::enumerate(c.partition))
      if (intersects(row))
        ids.push_back(i);
    return true;
  }
  bool fixed = basis.aux == c.p.size();
  size_t digit = 0;
  for (size_t start = 0; start < c.q.size(); start += width, ++digit) {
    auto row = ArrayRef<int64_t>(c.q).drop_front(start).take_front(width);
    fixed &= digit < c.partition.size() &&
             row == ArrayRef<int64_t>(c.partition[digit]);
    if (intersects(row))
      ids.push_back(digit);
  }
  if (fixed && digit == c.partition.size())
    return reject("fixed KeySwitch scheme must use its canonical identity");
  return true;
}

bool Scan::reference(rns::EvkRefOp ref) {
  auto key = ref.getEvk().getType();
  auto name = ref.getKeyName(), kind = key.getKind(),
       keyset = key.getKeyset().getValue();
  auto src = key.getSrc().getValue(), dst = key.getDst().getValue();
  auto g = key.getGaloisElt();
  std::string base = (keyset + "." + kind).str();
  if (g)
    base += "." + std::to_string(*g);
  if (kind == "cross") {
    if (!c.research || !c.compact || !c.variable)
      return reject("SSE requires research opt-in and compact v2");
    base += "." + dst.str();
  }
  Basis b = bases.lookup(key.getBasis());
  int64_t width = 0;
  if (name != base) {
    auto suffix = name;
    if (!c.variable || !suffix.consume_front(base) ||
        !suffix.consume_front(".p" + std::to_string(b.aux) + ".w") ||
        suffix.empty() || suffix.front() == '0' ||
        !llvm::all_of(suffix, llvm::isDigit) || suffix.getAsInteger(10, width))
      return reject("EVK logical key name mismatch");
  }
  SmallVector<int32_t> expected;
  if (!active(b, width, expected))
    return false;
  if (key.getActiveDigits() != ArrayRef<int32_t>(expected))
    return reject("EVK basis/active digit mismatch");
  auto [it, inserted] = layoutIndex.try_emplace(name, coverage.size());
  if (inserted)
    coverage.push_back({name, b.aux, width, {}, false});
  auto &layout = coverage[it->second];
  if (layout.count != b.aux || layout.width != width)
    return reject("conflicting EVK scheme");
  for (int64_t q : c.levels[b.level])
    layout.primes.insert(q);
  keyIndex.try_emplace(ref.getEvk(), refs.size());
  refs.push_back(ref.getEvk());
  if (!charge(1, 2560) || !charge(name.size(), 16) ||
      !charge(key.getBasis().getIds().size() + expected.size(), 128))
    return false;
  evks.push_back(
      json::Object{{"ctx", "ctx0"},
                   {"keyset", keyset},
                   {"key_name", name},
                   {"kind", kind},
                   {"galois_elt", g ? json::Value(*g) : json::Value(nullptr)},
                   {"basis", json::Array(key.getBasis().getIds())},
                   {"active_digits", json::Array(expected)},
                   {"src", src},
                   {"dst", dst},
                   {"dir", ref.getDir()}});
  return true;
}

bool Scan::switching(Operation *op) {
  auto xs = op->getOperands();
  Value out = op->getResult(0);
  if (isa<rns::ModUpOp, rns::ModDownOp>(op)) {
    auto up = dyn_cast<rns::ModUpOp>(op);
    auto a = bases.lookup(
        cast<rns::PolyType>((up ? xs.front() : out).getType()).getBasis());
    auto b = bases.lookup(
        cast<rns::PolyType>((up ? out : xs.front()).getType()).getBasis());
    if (!a.working() || !b.extended() || a.level != b.level ||
        (b.aux != c.p.size() && !c.variable))
      return reject("invalid B || P transition");
    if (up) {
      int64_t width = 0;
      if (auto attr = op->getAttr("hefra.digit_width")) {
        auto i = dyn_cast<IntegerAttr>(attr);
        if (!c.variable || !i || !i.getType().isSignlessInteger(64) ||
            (width = i.getInt()) <= 0)
          return reject("invalid KeySwitch ModUp digit width");
      }
      if (width || b.aux != c.p.size()) {
        if (!width)
          return reject("missing KeySwitch ModUp scheme");
        ups.push_back(out);
      }
      SmallVector<int32_t> ids;
      if (!active(b, width, ids))
        return false;
      auto j = up.getDigitIdxAttr().getInt();
      if (!llvm::is_contained(ids, j))
        return reject("inactive mod_up digit");
      digits.try_emplace(out, Digit{xs.front(), j, width});
    } else if (b.aux != c.p.size())
      downs.push_back(xs.front());
  } else if (auto sw = dyn_cast<rns::KeySwitchInnerOp>(op)) {
    auto key = sw.getEvk().getType();
    auto ref = sw.getEvk().getDefiningOp<rns::EvkRefOp>();
    if (!ref)
      return reject("KeySwitch missing EVK reference");
    auto width = coverage[layoutIndex.lookup(ref.getKeyName())].width;
    Value src;
    for (auto [i, d] : llvm::enumerate(sw.getDigits())) {
      auto it = digits.find(d);
      if (it == digits.end() || it->second.index != key.getActiveDigits()[i] ||
          (src && it->second.source != src))
        return reject("key switch digit source/order mismatch");
      if (it->second.width != width)
        return reject("KeySwitch digit partition mismatch");
      src = it->second.source;
    }
    auto role = roles.find(src);
    if (role != roles.end() &&
        !llvm::is_contained(role->second,
                            std::make_pair(key.getKeyset().getValue(),
                                           key.getKind() == "relin" ? 2u : 1u)))
      return reject("EVK source component or keyset mismatch");
    if (auto g = key.getGaloisElt())
      for (Value y : op->getResults())
        switched.try_emplace(y, *g);
    events.push_back(op);
  }
  if (isa<rns::NttOp>(op)) {
    auto it = digits.find(xs.front());
    if (it != digits.end()) {
      Digit digit = it->second;
      digits.try_emplace(out, digit);
    }
  }
  if (isa<rns::CtPackOp, rns::CtUnpackOp>(op)) {
    bool pack = isa<rns::CtPackOp>(op);
    auto key = ct(pack ? out : xs.front()).getKeyset().getValue();
    unsigned count = pack ? op->getNumOperands() : op->getNumResults();
    for (unsigned i = 0; i < count; ++i) {
      auto &r = roles[pack ? op->getOperand(i) : Value(op->getResult(i))];
      // A previously packed component can acquire another index, but not a
      // different keyset. Propagation takes a snapshot, never a mutable alias.
      if (pack && !r.empty() && r.front().first != key)
        return reject("ct_pack cannot change a ciphertext keyset");
      auto role = std::make_pair(key, i);
      if (!llvm::is_contained(r, role))
        r.push_back(role);
    }
  } else if (isa<rns::NttOp, rns::InttOp, rns::DropLimbsOp, rns::ModRaiseOp>(
                 op)) {
    auto it = roles.find(xs.front());
    if (it != roles.end()) {
      auto copy = it->second;
      roles.try_emplace(out, std::move(copy));
    }
  }
  int64_t label = 0;
  for (Value x : xs) {
    int64_t g = switched.lookup(x);
    if (g && label && g != label)
      return reject("unresolved EVK direction");
    if (g)
      label = g;
  }
  if (auto automorphism = dyn_cast<rns::AutomorphismOp>(op)) {
    auto g = automorphism.getGaloisEltAttr().getInt();
    if (g <= 0 || g >= 2 * c.n || (label && label != g))
      return reject("invalid switch-first automorphism");
  } else if (label) {
    if (!isa<rns::NttOp, rns::InttOp, rns::ModDownOp, rns::PolyAddOp>(op))
      return reject("unresolved EVK direction");
    switched.try_emplace(out, label);
  }
  return true;
}

bool Scan::checkVariable() {
  if (ups.empty() && downs.empty())
    return true;
  if (!c.research)
    return reject("experimental KeySwitch strategy requires research opt-in");
  if (!ups.empty() && refs.empty())
    return reject("missing KeySwitch ModUp scheme");
  for (Value value : ups) {
    auto fwd = value.hasOneUse() ? dyn_cast<rns::NttOp>(*value.user_begin())
                                 : rns::NttOp();
    if (!fwd || fwd.getOut().use_empty() ||
        !llvm::all_of(fwd.getOut().getUses(), [](OpOperand &use) {
          return isa<rns::KeySwitchInnerOp>(use.getOwner()) &&
                 use.getOperandNumber() + 1 < use.getOwner()->getNumOperands();
        }))
      return reject("unbound variable KeySwitch ModUp");
  }
  for (Value value : downs) {
    auto inv = value.getDefiningOp<rns::InttOp>();
    if (!inv || !inv.getInput().getDefiningOp<rns::KeySwitchInnerOp>())
      return reject("unbound variable KeySwitch ModDown");
  }
  return true;
}

bool Scan::primitive(rns::KeySwitchInnerOp sw, Value source, Ops &owned) {
  auto key = sw.getEvk().getType();
  bool relin = key.getKind() == "relin";
  auto part = [&](Value v, unsigned i) {
    if (auto unpack = v.getDefiningOp<rns::CtUnpackOp>())
      if (unpack.getCt() == source && unpack.getParts()[i] == v)
        return true;
    auto pack = source.getDefiningOp<rns::CtPackOp>();
    return pack && pack.getParts()[i] == v;
  };
  auto inv =
      digits.lookup(sw.getDigits().front()).source.getDefiningOp<rns::InttOp>();
  if (ct(source).getNcomp() != (relin ? 3 : 2) || !inv ||
      !part(inv.getInput(), relin ? 2 : 1))
    return reject("KeySwitch source SSA mismatch");
  bool exclusive = !c.regions.empty();
  if (exclusive) {
    for (Value d : sw.getDigits()) {
      auto ntt = d.getDefiningOp<rns::NttOp>();
      auto up =
          ntt ? ntt.getInput().getDefiningOp<rns::ModUpOp>() : rns::ModUpOp();
      if (!up || up.getInput() != inv.getOut() || !owned.insert(up).second)
        return reject("ambiguous ordinary ModUp ownership");
    }
    owned.insert(sw);
  }
  Operation *cursor = sw;
  auto take = [&](StringRef name, ArrayRef<Value> args) -> Value {
    cursor = cursor->getNextNode();
    if (!cursor || cursor->getName().getStringRef() != name ||
        !llvm::equal(cursor->getOperands(), args)) {
      reject(cursor ? "KeySwitch projection wiring mismatch"
                    : "truncated KeySwitch projection");
      return {};
    }
    if (exclusive && isa<rns::ModDownOp, rns::AutomorphismOp>(cursor) &&
        !owned.insert(cursor).second) {
      reject("ambiguous ordinary KeySwitch ownership");
      return {};
    }
    return cursor->getResult(0);
  };
  Value projected[2] = {sw.getU0(), sw.getU1()};
  for (Value &u : projected)
    for (StringRef name : {"rns.intt", "rns.mod_down", "rns.ntt"}) {
      u = take(name, {u});
      if (!u)
        return false;
    }
  for (unsigned i = 0; i < (relin ? 2u : 1u); ++i) {
    auto add = dyn_cast_if_present<rns::PolyAddOp>(cursor->getNextNode());
    if (!add || !part(add.getA(), i))
      return reject("KeySwitch residual source mismatch");
    projected[i] = take("rns.poly_add", {add.getA(), projected[i]});
    if (!projected[i])
      return false;
  }
  if (auto g = key.getGaloisElt())
    for (Value &u : projected) {
      u = take("rns.automorphism", {u});
      if (!u)
        return false;
      if (cast<rns::AutomorphismOp>(cursor).getGaloisEltAttr().getInt() != *g)
        return reject("KeySwitch Galois mismatch");
    }
  Value y = take("rns.ct_pack", projected);
  if (!y)
    return false;
  auto dst = key.getKind() == "cross" ? key.getDst().getValue()
                                      : key.getKeyset().getValue();
  if (ct(y).getNcomp() != 2 || ct(y).getKeyset().getValue() != dst ||
      ct(y).getBasis() != ct(source).getBasis() ||
      ct(y).getScale() != ct(source).getScale())
    return reject("KeySwitch changed output port");
  return true;
}

bool Scan::replaySwitches() {
  size_t n = 0, opaque = 0, privateIndex = 0;
  Ops owned;
  for (Operation *op : events) {
    if (isa<rns::OpaqueCallOp>(op)) {
      // Each argument is numbered in its own CT or EVK space. Non-CT/PT
      // confusion is rejected independently by the actual provider ABI.
      json::Array args;
      for (Value v : op->getOperands()) {
        if (isa<rns::CtType>(v.getType()))
          args.push_back(ctIndex.lookup(v));
        else if (isa<rns::EvkType>(v.getType()))
          args.push_back(keyIndex.lookup(v));
        else
          args.push_back(nullptr);
      }
      switchEvents.push_back(json::Array{nullptr, opaque++, std::move(args)});
      continue;
    }
    if (n >= c.sources.size())
      return reject("unplanned KeySwitch inner product");
    auto sw = cast<rns::KeySwitchInnerOp>(op);
    auto source = c.sources[n++];
    if (op->getParentOp() == functions.front().getOperation()) {
      if (source) {
        if (source->ordinal >= cts.size())
          return reject("invalid KeySwitch site or source");
        Value value = cts[source->ordinal];
        auto port = ct(value);
        if (port.getKeyset().getValue() != source->keyset ||
            bases.lookup(port.getBasis()).level != source->level)
          return reject("KeySwitch plan mismatch");
        auto key = sw.getEvk().getType();
        if (key.getKeyset() != port.getKeyset() ||
            bases.lookup(key.getBasis()).level != source->level)
          return reject("KeySwitch site binding mismatch");
        if (!primitive(sw, value, owned))
          return false;
      }
    } else {
      while (privateIndex < functions.size() &&
             op->getParentOp() != functions[privateIndex].getOperation())
        ++privateIndex;
      if (privateIndex == functions.size())
        return reject("C2S static definition order");
    }
    switchEvents.push_back(json::Array{keyIndex.lookup(sw.getEvk()),
                                       scopes.lookup(op), privateIndex});
  }
  if (n != c.sources.size())
    return reject("KeySwitch count or order mismatch");
  if (!c.regions.empty()) {
    // All private operations are subsequently covered by RegionEvidence;
    // only main may contain ordinary switches, and no SSA crosses functions.
    for (Operation *op : body)
      if (isa<rns::ModUpOp, rns::ModDownOp, rns::AutomorphismOp,
              rns::KeySwitchInnerOp, rns::EmbedPOp>(op) &&
          !owned.contains(op))
        return reject("unowned or overlapping KeySwitch/CRT operation");
    for (Value ref : refs)
      if (!ref.hasOneUse())
        return reject("unowned or shared EVK ref");
  }
  return true;
}
} // namespace hefra::compiler::artifact
