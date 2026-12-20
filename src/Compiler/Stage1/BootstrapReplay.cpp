// Recover actual bootstrap boundaries from the two centered lifts. In
// particular, no offset, source identity or successful match comes from disk.
#include "ArtifactScan.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>

namespace hefra::compiler::artifact {
namespace {
struct Lift {
  size_t start, end, weight;
  Operation *enter, *leave;
};
struct Pair {
  rns::CtPackOp pack;
  Value source;
};
using Pairs = SmallVector<Pair>;

bool only(Value v, Operation *user) {
  return v.hasOneUse() && *v.user_begin() == user;
}
size_t limbs(Value value) { return ct(value).getBasis().getIds().size(); }

// ct_unpack can be bypassed after a pack. If multiple aggregates alias the
// two parts, only a pack preceding *both* reads is a provenance witness.
Value componentSource(Value a, Value b, Operation *left, Operation *right,
                      llvm::function_ref<bool(Value)> matches) {
  if (a == b)
    return {};
  auto u = a.getDefiningOp<rns::CtUnpackOp>();
  auto v = b.getDefiningOp<rns::CtUnpackOp>();
  if (u && v && u.getParts().size() == 2 && u.getCt() == v.getCt() &&
      u.getParts()[0] == a && v.getParts()[1] == b && matches(u.getCt()))
    return u.getCt();
  for (Operation *user : a.getUsers()) {
    auto pack = dyn_cast<rns::CtPackOp>(user);
    if (pack && pack.getParts().size() == 2 && pack.getParts()[0] == a &&
        pack.getParts()[1] == b && user->isBeforeInBlock(left) &&
        user->isBeforeInBlock(right) && matches(pack.getCt()))
      return pack.getCt();
  }
  return {};
}

struct Replay {
  explicit Replay(Scan &s) : s(s), c(s.c), ops(s.body) {}
  Scan &s;
  const Control &c;
  Body ops;
  llvm::DenseMap<size_t, Lift> lifts;
  size_t end = 0, calls = 0;

  int64_t level(Value v) { return s.bases.lookup(ct(v).getBasis()).level; }
  bool reject(StringRef why) { return s.reject(why); }
  bool run();
  bool site(size_t i);
  bool lift(size_t pos, bool sparse);
  bool sparse();
  bool closed(Body segment, Value source, const Values &refs);
  bool rescale(Body segment, Pairs &pairs);
  bool chain(ArrayRef<Operation *> calls, Value value, Pairs &pairs);
  bool suffix(Body segment, Value raised, const Values &refs, Plan plan,
              json::Object &obs);
  bool real(Body segment, Pairs &pairs, Value product, json::Object &obs);
};

bool Replay::lift(size_t pos, bool sparse) {
  if (pos > ops.size() || ops.size() - pos < 8 ||
      !isa<rns::CtUnpackOp>(ops[pos]) || !isa<rns::CtPackOp>(ops[pos + 7]))
    return reject(sparse ? "invalid SSE lift source"
                         : "invalid bootstrap lift");
  for (unsigned j = 0; j < 2; ++j) {
    auto inv = dyn_cast<rns::InttOp>(ops[pos + 1 + 3 * j]);
    auto raise = dyn_cast<rns::ModRaiseOp>(ops[pos + 2 + 3 * j]);
    auto fwd = dyn_cast<rns::NttOp>(ops[pos + 3 + 3 * j]);
    if (!inv || !raise || !fwd)
      return reject(sparse ? "invalid SSE lift wiring"
                           : "invalid bootstrap lift");
    if (inv.getInput() != ops[pos]->getResult(j) ||
        raise.getInput() != inv.getOut() || fwd.getInput() != raise.getOut() ||
        ops[pos + 7]->getOperand(j) != fwd.getOut())
      return reject(sparse ? "invalid SSE lift wiring"
                           : "bootstrap lift wiring mismatch");
  }
  return true;
}

bool Replay::sparse() {
  if (s.crosses.empty())
    return s.sparse.empty() || reject("unbound sparse keyset");
  if (!c.research || !c.compact || !c.variable || s.crosses.size() % 2 ||
      c.q.size() <= 2 || c.p.size() <= 2)
    return reject("invalid SSE handoff");
  if (s.unrelated)
    return reject("unrelated SSE keyset");
  size_t previous = 0;
  for (size_t i = 0; i < s.crosses.size(); i += 2) {
    size_t left = s.crosses[i], right = s.crosses[i + 1];
    auto a = cast<rns::EvkRefOp>(ops[left]).getEvk().getType();
    auto b = cast<rns::EvkRefOp>(ops[right]).getEvk().getType();
    auto temp = a.getDst().getValue();
    auto digits = temp;
    unsigned weight;
    if (!digits.consume_front("boot_sparse_h") || digits.empty() ||
        digits.size() > 2 || !llvm::all_of(digits, llvm::isDigit) ||
        digits.getAsInteger(10, weight) || digits != std::to_string(weight))
      return reject("invalid SSE temporary keyset");
    auto lowBasis = s.bases.lookup(a.getBasis()),
         topBasis = s.bases.lookup(b.getBasis());
    if (a.getSrc().getValue() != "ks0" || b.getSrc().getValue() != temp ||
        b.getDst().getValue() != "ks0" || lowBasis.level != 0 ||
        lowBasis.aux != 2 || size_t(topBasis.level) + 1 != c.levels.size() ||
        topBasis.aux != c.p.size() ||
        ArrayRef<int64_t>(c.levels.front()) !=
            ArrayRef<int64_t>(c.q).take_front(2) ||
        c.levels.back() != c.q)
      return reject("invalid SSE directions or bases");
    if (left < 4 || left - 4 < previous || ops.size() - right <= 10 ||
        right - left != 20 + 2 * c.partition.size())
      return reject("invalid SSE region extent");
    size_t first = left - 4, pos = left + 10, finish = right + 10;
    previous = finish;
    auto low = dyn_cast<rns::CtPackOp>(ops[pos - 1]);
    auto high = dyn_cast<rns::CtPackOp>(ops[pos + 7]);
    auto out = dyn_cast<rns::CtPackOp>(ops[finish - 1]);
    auto unpack = dyn_cast<rns::CtUnpackOp>(ops[first]);
    if (!low || !high || !out || !unpack)
      return reject("invalid SSE ciphertext ports");
    Value src = unpack.getCt();
    auto same = [&](Value v, StringRef key, size_t l) {
      return ct(v).getKeyset().getValue() == key && ct(v).getNcomp() == 2 &&
             size_t(level(v)) == l && ct(v).getScale() == ct(src).getScale();
    };
    if (!same(src, "ks0", 0) || !same(low.getCt(), temp, 0) ||
        !same(high.getCt(), temp, c.levels.size() - 1) ||
        !same(out.getCt(), "ks0", c.levels.size() - 1))
      return reject("SSE changed scale, keyset or basis");
    for (bool enter : {true, false}) {
      size_t start = enter ? first : pos + 8, ref = enter ? left : right;
      auto u = dyn_cast<rns::CtUnpackOp>(ops[start]);
      auto inv = dyn_cast<rns::InttOp>(ops[start + 1]);
      auto sw = dyn_cast<rns::KeySwitchInnerOp>(ops[ref + 1]);
      if (!u || !inv || !sw ||
          u.getCt() != (enter ? src : Value(high.getCt())) ||
          inv.getInput() != u.getParts()[1] ||
          sw.getEvk() != ops[ref]->getResult(0))
        return reject("invalid SSE switch source");
      for (auto [j, value] : llvm::enumerate(sw.getDigits())) {
        if (start + 3 + 2 * j >= ref)
          return reject("invalid SSE decomposition");
        auto up = dyn_cast<rns::ModUpOp>(ops[start + 2 + 2 * j]);
        auto fwd = dyn_cast<rns::NttOp>(ops[start + 3 + 2 * j]);
        if (!up || !fwd || up.getInput() != inv.getOut() ||
            fwd.getInput() != up.getOut() || fwd.getOut() != value)
          return reject("invalid SSE decomposition");
      }
    }
    if (!lift(pos, true) || ops[pos]->getOperand(0) != low.getCt())
      return reject("invalid SSE lift source");
    Body region = ops.slice(first, finish - first);
    Ops inside(region.begin(), region.end());
    for (Operation *op : region.drop_back())
      for (Value v : op->getResults())
        if (llvm::any_of(v.getUsers(), [&](Operation *reader) {
              return !inside.contains(reader);
            }))
          return reject("SSE intermediate escaped");
    if (out.getCt().use_empty())
      return reject("unused SSE exit");
    s.sparse.erase(low.getCt());
    s.sparse.erase(high.getCt());
    s.sparse.erase(ops[right]->getResult(0));
    lifts.try_emplace(
        pos, Lift{first, finish, weight, ops[left + 1], ops[right + 1]});
    s.weights.push_back(weight);
    if (!c.bootstrap &&
        (s.crosses.size() != 2 || first || finish != ops.size() - 1 ||
         ops.back()->getNumOperands() != 1 ||
         ops.back()->getOperand(0) != out.getCt()))
      return reject("invalid standalone SSE boundary");
  }
  return s.sparse.empty() || reject("unbound sparse keyset");
}

bool Replay::closed(Body segment, Value source, const Values &refs) {
  Values live(refs);
  live.insert(source);
  Ops inside(segment.begin(), segment.end());
  for (Operation *op : segment) {
    if (isa<rns::OpaqueCallOp, rns::RawRefOp, rns::EncodeCkksOp, rns::PtRefOp>(
            op) ||
        !llvm::all_of(op->getOperands(),
                      [&](Value x) { return live.contains(x); }))
      return reject("S2C-first bypassed lift boundary");
    if (auto unpack = dyn_cast<rns::PtUnpackOp>(op)) {
      auto ref = unpack.getPt().getDefiningOp<rns::PtRefOp>();
      if (!ref || !refs.contains(unpack.getPt()))
        return reject("unexpected S2C-first plaintext");
      auto bytes = ref.getByteLenAttr().getInt();
      if (ref.getPtId() != ("planner_pt_" + ref.getSha256()).str() ||
          bytes % c.n ||
          uint64_t(bytes / c.n) !=
              8 * ref.getPt().getType().getBasis().getIds().size())
        return reject("invalid S2C-first plaintext binding");
    }
    for (Value v : op->getResults()) {
      live.insert(v);
      if (op != segment.back() && llvm::any_of(v.getUsers(), [&](Operation *r) {
            return !inside.contains(r);
          }))
        return reject("S2C-first intermediate escaped");
    }
  }
  if (!isa<rns::CtPackOp>(segment.back()) ||
      !llvm::any_of(source.getUsers(),
                    [&](Operation *r) { return inside.contains(r); }))
    return reject("S2C-first half is disconnected");
  return true;
}

bool Replay::rescale(Body segment, Pairs &pairs) {
  Ops drops, matched;
  for (Operation *op : segment)
    if (isa<rns::RescaleLastOp, rns::RescaleBasisOp>(op))
      drops.insert(op);
  for (Operation *op : segment) {
    auto pack = dyn_cast<rns::CtPackOp>(op);
    if (!pack || pack.getParts().size() != 2)
      continue;
    auto f = pack.getParts()[0].getDefiningOp<rns::NttOp>();
    auto g = pack.getParts()[1].getDefiningOp<rns::NttOp>();
    if (!f || !g)
      continue;
    auto *a = f.getInput().getDefiningOp(), *b = g.getInput().getDefiningOp();
    if (!drops.contains(a) || !drops.contains(b))
      continue;
    auto x = a->getOperand(0).getDefiningOp<rns::InttOp>();
    auto y = b->getOperand(0).getDefiningOp<rns::InttOp>();
    if (!x || !y || !matched.insert(a).second || !matched.insert(b).second ||
        a->getName() != b->getName())
      return reject("invalid S2C-first paired rescale");
    Value out = pack.getCt();
    size_t srcLevel = level(out) + 1;
    if (srcLevel >= c.divisors.size())
      return reject("invalid S2C-first paired rescale");
    bool invalidScale = false;
    Value source =
        componentSource(x.getInput(), y.getInput(), x, y, [&](Value v) {
          if (ct(v).getKeyset() != ct(out).getKeyset())
            return false;
          // As in scale_bits, underflow/overflow is a rejection, not a failed
          // match that could be hidden by another pack aliasing these parts.
          double quotient = scale(v) / c.divisors[srcLevel];
          invalidScale = !(quotient > 0 && std::isfinite(quotient));
          return invalidScale || quotient == scale(out);
        });
    if (invalidScale)
      return reject("scale must be a positive finite binary64");
    if (!source)
      return reject("invalid S2C-first rescale component provenance or scale");
    pairs.push_back({pack, source});
  }
  return matched.size() == drops.size() || reject("unpaired S2C-first rescale");
}

bool Replay::chain(ArrayRef<Operation *> actual, Value source, Pairs &pairs) {
  if (actual.size() != c.regions.size() || pairs.size() < actual.size())
    return reject("C2S call count mismatch");
  for (auto [i, op] : llvm::enumerate(actual)) {
    auto call = cast<func::CallOp>(op);
    auto tail = pairs[i].pack;
    if (!only(source, op) || call.getOperand(0) != source ||
        call.getCallee() != s.functions[i + 1].getSymName())
      return reject("C2S call source or definition mismatch");
    auto l = c.regions[i].level;
    Value result = call.getResult(0), scaled = tail.getCt();
    if (pairs[i].source != result || level(scaled) != l - 1 ||
        ct(scaled).getKeyset().getValue() != "ks0" ||
        ct(scaled).getNcomp() != 2 ||
        scale(scaled) != scale(result) / c.divisors[l])
      return reject("C2S real rescale port or source");
    auto u = result.hasOneUse()
                 ? dyn_cast<rns::CtUnpackOp>(*result.user_begin())
                 : rns::CtUnpackOp();
    if (!u)
      return reject("C2S fresh downstream unpack required");
    for (auto [v, fwd] : llvm::zip_equal(u.getParts(), tail.getParts())) {
      auto ntt = fwd.getDefiningOp<rns::NttOp>();
      Operation *drop = ntt ? ntt.getInput().getDefiningOp() : nullptr;
      if (!drop || !(i == 2 ? isa<rns::RescaleBasisOp>(drop)
                            : isa<rns::RescaleLastOp>(drop)))
        return reject("C2S expected caller-side rescale");
      auto inv = drop->getOperand(0).getDefiningOp<rns::InttOp>();
      if (!inv || inv.getInput() != v || !only(v, inv) ||
          !only(inv.getOut(), drop) || !only(drop->getResult(0), ntt) ||
          (i + 1 != actual.size() && !only(fwd, tail)))
        return reject("C2S rescale component escape or polarity");
    }
    source = scaled;
    ++calls;
  }
  return true;
}

bool Replay::real(Body segment, Pairs &pairs, Value product,
                  json::Object &obs) {
  SmallVector<rns::CtPackOp> packs, conjugates;
  for (Operation *op : segment) {
    auto pack = dyn_cast<rns::CtPackOp>(op);
    if (!pack)
      continue;
    packs.push_back(pack);
    if (pack.getParts().size() == 2 &&
        llvm::all_of(pack.getParts(), [&](Value v) {
          auto a = v.getDefiningOp<rns::AutomorphismOp>();
          return a && a.getGaloisEltAttr().getInt() == 2 * c.n - 1;
        }))
      conjugates.push_back(pack);
  }
  if (conjugates.size() != 2)
    return reject("missing real S2C-first conjugation");
  auto projection = [&](size_t count, StringRef name, rns::CtPackOp &out) {
    rns::CtPackOp src, conj;
    for (auto &pair : pairs)
      if (limbs(pair.pack.getCt()) == count) {
        if (src)
          return reject("missing real S2C-first projection basis");
        src = pair.pack;
      }
    for (auto p : conjugates)
      if (!conj && limbs(p.getCt()) == count)
        conj = p;
    if (!src || !conj)
      return reject("missing real S2C-first projection basis");
    auto residual = conj.getParts()[0]
                        .getDefiningOp()
                        ->getOperand(0)
                        .getDefiningOp<rns::PolyAddOp>();
    if (!residual || residual.getA() != src.getParts()[0] ||
        src.getCt().getType() != conj.getCt().getType())
      return reject("invalid real S2C-first projection source");
    for (auto pack : packs) {
      if (pack.getCt().getType() != src.getCt().getType())
        continue;
      bool match = true;
      for (auto [j, v] : llvm::enumerate(pack.getParts())) {
        auto *p = v.getDefiningOp();
        if (!p || p->getName().getStringRef() != name ||
            p->getOperand(0) != src.getParts()[j] ||
            p->getOperand(1) != conj.getParts()[j])
          match = false;
      }
      if (match) {
        out = pack;
        return true;
      }
    }
    return reject("invalid real S2C-first projection wiring");
  };
  rns::CtPackOp split, sine;
  if (!projection(39, "rns.poly_add", split) ||
      !projection(25, "rns.poly_sub", sine))
    return false;
  Values live;
  for (Value v : split.getParts())
    live.insert(v);
  Values upstream(live);
  auto inCut = [&](Value v) { return upstream.contains(v); };
  for (Operation *op : llvm::reverse(segment))
    if (llvm::any_of(op->getResults(), inCut))
      upstream.insert(op->operand_begin(), op->operand_end());
  for (Operation *op : segment) {
    if (isa<rns::PtUnpackOp>(op) ||
        llvm::all_of(op->getOperands(),
                     [&](Value x) { return live.contains(x); }))
      live.insert(op->result_begin(), op->result_end());
    else if (!llvm::any_of(op->getResults(), inCut) &&
             !(isa<rns::CtPackOp>(op) &&
               llvm::all_of(op->getOperands(), inCut)))
      return reject("bypassed real S2C-first projection");
  }
  if (!live.contains(sine.getCt()))
    return reject("disconnected real S2C-first projection");
  auto muls = product.getDefiningOp<rns::CtPackOp>();
  if (!muls || muls.getParts().size() != 2)
    return reject("missing real recovery product");
  rns::PtRefOp unit;
  for (auto [j, part] : llvm::enumerate(muls.getParts())) {
    auto mul = part.getDefiningOp<rns::PolyMulOp>();
    if (!mul || mul.getA() != sine.getParts()[j])
      return reject("invalid real recovery multiplication");
    auto pt = mul.getB().getDefiningOp<rns::PtUnpackOp>();
    if (!pt || !pt.getPt().getDefiningOp<rns::PtRefOp>())
      return reject("invalid real recovery multiplication");
    if (!j)
      unit = pt.getPt().getDefiningOp<rns::PtRefOp>();
    if (pt.getPt() != unit.getPt())
      return reject("mismatched real recovery plaintext");
  }
  obs["real"] =
      json::Array{bits(scale(split.getCt())), bits(scale(sine.getCt())),
                  bits(unit.getPt().getType().getScale().getValueAsDouble()),
                  unit.getSha256()};
  return true;
}

bool Replay::suffix(Body segment, Value raised, const Values &refs, Plan plan,
                    json::Object &obs) {
  if (segment.empty() || !isa<rns::CtPackOp>(segment.back()))
    return reject("missing S2C-first suffix");
  if (!closed(segment, raised, refs))
    return false;
  Ops inside(segment.begin(), segment.end());
  if (llvm::any_of(raised.getUsers(),
                   [&](Operation *op) { return !inside.contains(op); }))
    return reject("S2C-first lifted ciphertext escaped");
  Pairs pairs;
  if (!rescale(segment, pairs))
    return false;
  SmallVector<Operation *> actual, projections;
  for (Operation *op : segment) {
    if (isa<func::CallOp>(op))
      actual.push_back(op);
    if (isa<rns::DropLimbsOp>(op))
      projections.push_back(op);
  }
  if (!chain(actual, raised, pairs))
    return false;
  if (pairs.size() < 3 || projections.size() != (plan.project ? 2 : 0))
    return reject("invalid S2C-first inverse transform or final drop");
  for (size_t j = 0; j < 3; ++j)
    if (limbs(pairs[j].pack.getCt()) !=
        c.levels[c.levels.size() - j - 2].size())
      return reject("invalid S2C-first inverse transform or final drop");
  Pair *recovery = nullptr;
  for (auto &pair : pairs)
    if (limbs(pair.pack.getCt()) == c.levels[plan.recoveryLevel].size()) {
      if (recovery)
        return reject("invalid S2C-first inverse transform or final drop");
      recovery = &pair;
    }
  if (!recovery)
    return reject("invalid S2C-first inverse transform or final drop");
  auto result = cast<rns::CtPackOp>(segment.back());
  if (plan.project) {
    if (result.getParts().size() != 2)
      return reject("invalid S2C-first recovery projection");
    for (auto [j, v] : llvm::enumerate(result.getParts())) {
      auto *p = v.getDefiningOp();
      if (!llvm::is_contained(projections, p) ||
          p->getOperand(0) != recovery->pack.getParts()[j])
        return reject("invalid S2C-first recovery projection");
    }
  } else if (result != recovery->pack)
    return reject("invalid S2C-first recovery output");
  if (scale(result.getCt()) != scale(recovery->pack.getCt()))
    return reject("S2C-first output scale mismatch");
  obs["output"] = bits(scale(result.getCt()));
  return !plan.real || real(segment, pairs, recovery->source, obs);
}

bool Replay::site(size_t i) {
  Plan plan = c.plans[i];
  size_t raise = s.raises[2 * i];
  if (raise < 2 || raise - 2 < end || s.raises[2 * i + 1] != raise + 3)
    return reject("invalid bootstrap lift");
  size_t pos = raise - 2, first = pos, finish = pos + 8;
  if (!lift(pos, false))
    return false;
  if (plan.weight) {
    auto it = lifts.find(pos);
    if (it == lifts.end())
      return reject("missing bootstrap SSE lift");
    auto &sse = it->second;
    if (sse.start < end || sse.weight != plan.weight)
      return reject("bootstrap SSE contract mismatch");
    first = sse.start;
    finish = sse.end;
    s.scopes[sse.enter] = s.scopes[sse.leave] = i + 1;
    lifts.erase(it);
  }
  Value src = ops[first]->getOperand(0), raised = ops[finish - 1]->getResult(0);
  double lifted = scale(src);
  Body prefix;
  Values refs;
  json::Object obs;
  if (plan.recoveryLevel) {
    size_t start = first;
    while (start > end && !isa<rns::PtRefOp>(ops[start - 1]))
      --start;
    if (start == end || start == first || !isa<rns::CtUnpackOp>(ops[start]) ||
        !isa<rns::CtPackOp>(ops[first - 1]) ||
        ops[first - 1]->getResult(0) != src)
      return reject("missing S2C-first transform");
    for (size_t j = start; j > end && isa<rns::PtRefOp>(ops[j - 1]); --j)
      refs.insert(ops[j - 1]->getResult(0));
    if (!only(src, ops[first]))
      return reject("S2C-first bottom ciphertext escaped");
    prefix = ops.slice(start, first - start);
    size_t count = 0;
    for (Operation *op : prefix) {
      if (isa<rns::DropLimbsOp>(op))
        return reject("invalid S2C-first prefix schedule");
      count += isa<rns::CtPackOp>(op);
    }
    Pairs pairs;
    if (!rescale(prefix, pairs))
      return false;
    if (pairs.size() != 3 || limbs(pairs[0].pack.getCt()) != 5 ||
        limbs(pairs[1].pack.getCt()) != 4 ||
        limbs(pairs[2].pack.getCt()) != 2 ||
        pairs.back().pack.getOperation() != prefix.back())
      return reject("S2C-first requires three real paired component rescales");
    src = ops[start]->getOperand(0);
    if (!closed(prefix, src, refs))
      return false;
    obs["pre_steps"] = count;
    json::Array scales;
    for (auto &pair : pairs)
      scales.push_back(bits(scale(pair.pack.getCt())));
    obs["prefix"] = std::move(scales);
  } else if (plan.inputLevel) {
    auto pack = src.getDefiningOp<rns::CtPackOp>();
    if (!pack || pack.getParts().size() != 2)
      return reject("missing bootstrap pre-raise projection");
    auto a = pack.getParts()[0].getDefiningOp<rns::DropLimbsOp>();
    auto b = pack.getParts()[1].getDefiningOp<rns::DropLimbsOp>();
    if (!a || !b)
      return reject("missing bootstrap pre-raise drop");
    if (!componentSource(a.getInput(), b.getInput(), a, b, [&](Value v) {
          return size_t(level(v)) == plan.inputLevel &&
                 ct(v).getKeyset() == ct(src).getKeyset() &&
                 ct(v).getNcomp() == 2 && scale(v) == scale(src);
        }))
      return reject("bootstrap pre-raise projection mismatch");
  }
  auto keyset = ct(src).getKeyset();
  if (ct(raised).getKeyset() != keyset ||
      size_t(level(raised)) + 1 != c.levels.size() ||
      ct(raised).getNcomp() != 2 || scale(raised) != lifted)
    return reject("bootstrap raised type mismatch");
  obs["source"] = s.types.lookup(src.getType());
  json::Array schedule, keys;
  auto collect = [&](Operation *op) {
    if (isa<rns::CtPackOp, func::CallOp>(op)) {
      Value out = op->getResult(0);
      if (ct(out).getKeyset() != keyset)
        return reject("bootstrap changed keyset");
      schedule.push_back(
          json::Array{level(out), bits(scale(out)), ct(out).getNcomp()});
      if (auto call = dyn_cast<func::CallOp>(op)) {
        size_t j = 1;
        while (j < s.functions.size() &&
               call.getCallee() != s.functions[j].getSymName())
          ++j;
        if (j == s.functions.size())
          return reject("C2S call source or definition mismatch");
        // Negative ordinals identify a dynamic region call. Its separately
        // validated static witness contributes the logical rotation sequence.
        keys.push_back(-int64_t(j));
      }
    } else if (isa<rns::KeySwitchInnerOp>(op))
      s.scopes[op] = i + 1;
    else if (auto ref = dyn_cast<rns::EvkRefOp>(op)) {
      auto key = ref.getEvk().getType();
      if (key.getKeyset() != keyset)
        return reject("bootstrap EVK keyset mismatch");
      keys.push_back(json::Array{key.getKind(),
                                 key.getGaloisElt()
                                     ? json::Value(*key.getGaloisElt())
                                     : json::Value(nullptr),
                                 s.bases.lookup(key.getBasis()).level});
    }
    return true;
  };
  for (Operation *op : prefix)
    if (!collect(op))
      return false;
  end = finish;
  while (end < ops.size() && schedule.size() < plan.count)
    if (!collect(ops[end++]))
      return false;
  if (plan.recoveryLevel &&
      !suffix(ops.slice(finish, end - finish), raised, refs, plan, obs))
    return false;
  obs["schedule"] = std::move(schedule);
  obs["keys"] = std::move(keys);
  s.observations.push_back(std::move(obs));
  return true;
}

bool Replay::run() {
  if (!sparse())
    return false;
  if (!c.bootstrap)
    return true;
  if (s.raises.size() != 2 * c.plans.size())
    return reject("bootstrap expansion binding mismatch");
  for (size_t i = 0; i < c.plans.size(); ++i)
    if (!site(i))
      return false;
  if (!lifts.empty())
    return reject("unplanned bootstrap SSE lift");
  if (calls != size_t(llvm::count_if(
                   ops, [](Operation *op) { return isa<func::CallOp>(op); })))
    return reject("unplanned C2S call");
  return true;
}
} // namespace

bool Scan::replayBootstrap() { return Replay(*this).run(); }
} // namespace hefra::compiler::artifact
