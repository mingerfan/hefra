// Recover the private C2S expression from the actual component SSA. The
// catalogue (and only the catalogue) chooses the signed rotation schedule,
// scales, ordered QP payload roots and implementation identity to compare.
#include "ArtifactScan.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

namespace hefra::compiler::artifact {
namespace {
void check(bool ok, const Twine &message) {
  if (!ok)
    throw BatchResult::failure(HEFRA_COMPILER_DIAGNOSTIC, message.str());
}
struct Switch {
  int64_t g;
  Value residual, high;
  rns::KeySwitchInnerOp inner;
};

class Region {
  Scan &scan;
  Block &block;
  SmallVector<Operation *> body;
  SmallVector<Value> pts, keys;
  llvm::DenseMap<Value, unsigned> identities;
  llvm::DenseMap<int64_t, std::pair<Value, Value>> babies;
  llvm::DenseMap<Operation *, int64_t> switches;
  Ops seen;
  Values literals;
  Value residual, c0, c1;
  SmallVector<Value> shared;
  json::Array terms;

  // Reproduce implementation_digest(body, [src, *pts, *keys]). Local refs
  // occupy the original formal parameter slots, not positions in the body.
  std::string fingerprint() {
    llvm::DenseMap<Value, size_t> ids;
    llvm::DenseMap<Type, std::string> names;
    auto define = [&](Value v) { ids.try_emplace(v, ids.size()); };
    define(block.getArgument(0));
    for (Value v : pts)
      define(v);
    for (Value v : keys)
      define(v);
    llvm::SHA256 hash;
    hash.update("[");
    for (auto *op : body) {
      if (op != body.front())
        hash.update(",");
      json::Array operands, results, attrs;
      for (Value v : op->getOperands()) {
        auto it = ids.find(v);
        check(it != ids.end(), "C2S external operand");
        operands.push_back(it->second);
      }
      for (Value v : op->getResults()) {
        auto [it, fresh] = names.try_emplace(v.getType());
        if (fresh) {
          llvm::raw_string_ostream stream(it->second);
          v.getType().print(stream);
        }
        results.push_back(it->second);
        define(v);
      }
      for (auto a : op->getAttrs()) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        a.getValue().print(stream);
        attrs.push_back(json::Array{a.getName().getValue(), std::move(text)});
      }
      std::string row;
      llvm::raw_string_ostream(row) << json::Value(
          json::Array{op->getName().getStringRef(), std::move(operands),
                      std::move(results), std::move(attrs)});
      hash.update(row);
    }
    hash.update("]");
    return llvm::toHex(hash.final(), true);
  }

  template <class Op> Op read(Value v, unsigned index = 0) {
    auto op = v.getDefiningOp<Op>();
    if (!op || index >= op->getNumResults() || op->getResult(index) != v)
      check(false, Twine("C2S expected ") +
                       Op::getOperationName().drop_front(4) + " component " +
                       Twine(index));
    if constexpr (std::is_same_v<Op, rns::ModUpOp>)
      check(!op->hasAttr("hefra.digit_width"), "invalid C2S mod_up attributes");
    seen.insert(op);
    return op;
  }
  Value project(Value v) {
    return read<rns::InttOp>(read<rns::ModDownOp>(v).getInput()).getInput();
  }
  SmallVector<Value> summands(Value v, unsigned count) {
    SmallVector<Value> result(count);
    while (--count) {
      auto pair = read<rns::PolyAddOp>(v);
      result[count] = pair.getB();
      v = pair.getA();
    }
    result[0] = v;
    return result;
  }
  Switch switchPair(Value a, Value b) {
    auto left = read<rns::AutomorphismOp>(a),
         right = read<rns::AutomorphismOp>(b);
    int64_t g = left.getGaloisEltAttr().getInt();
    check(g == right.getGaloisEltAttr().getInt(), "C2S Galois orientation");
    auto add = read<rns::PolyAddOp>(left->getOperand(0));
    auto sw = read<rns::KeySwitchInnerOp>(add.getB());
    check(read<rns::KeySwitchInnerOp>(right->getOperand(0), 1) == sw,
          "C2S mixed inner components");
    check(llvm::is_contained(keys, sw.getEvk()), "C2S external EVK");
    auto key = sw.getEvk().getType();
    check(key.getKind() == "rot" && key.getKeyset().getValue() == "ks0" &&
              key.getGaloisElt() == g &&
              key.getBasis() ==
                  cast<rns::PtType>(pts.front().getType()).getBasis(),
          "C2S EVK direction or basis");
    check(sw.getDigits().size() == scan.c.partition.size(),
          "C2S mixed digit sources");
    Value high;
    for (auto [j, d] : llvm::enumerate(sw.getDigits())) {
      auto up = read<rns::ModUpOp>(read<rns::NttOp>(d).getInput());
      auto t = up.getInput().getType();
      check(up.getDigitIdx() == j &&
                t.getBasis() == ct(block.getArgument(0)).getBasis() &&
                t.getDomain() == "coeff",
            "C2S digit order or working basis");
      if (!high)
        high = up.getInput();
      check(high == up.getInput(), "C2S mixed digit sources");
    }
    switches[sw] = g;
    return {g, add.getA(), high, sw};
  }
  void term(Value x, Value y, int64_t giant) {
    auto left = read<rns::PolyMulOp>(x), right = read<rns::PolyMulOp>(y);
    Value u = left->getOperand(0), v = right->getOperand(0),
          p = left->getOperand(1);
    Value literal = read<rns::PtUnpackOp>(p).getPt();
    auto id = identities.find(literal);
    check(right->getOperand(1) == p && id != identities.end(),
          "C2S different PT on two components");
    int64_t baby = 1; // identity Galois element
    Value low = u;
    if (u.getDefiningOp<rns::AutomorphismOp>()) {
      auto sw = switchPair(u, v);
      low = sw.residual;
      baby = sw.g;
      auto ds = sw.inner.getDigits();
      if (shared.empty())
        llvm::append_range(shared, ds);
      check(read<rns::InttOp>(sw.high).getInput() == c1 &&
                llvm::equal(shared, ds),
            "C2S baby source/decomposition");
    } else
      check(read<rns::EmbedPOp>(v).getInput() == c1, "C2S zero c1 embedding");
    if (!residual)
      residual = low;
    check(read<rns::EmbedPOp>(low).getInput() == c0 && residual == low,
          "C2S residual embedding");
    auto pair = std::make_pair(u, v);
    check(babies.try_emplace(baby, pair).first->second == pair,
          "C2S inconsistent baby pair");
    // Every canonical term has a distinct PT ordinal. A duplicated term
    // also leaves a dead unpack; diagnose the reference error first.
    check(literals.insert(literal).second, "C2S Reference terms differ");
    terms.push_back(json::Array{baby, giant, id->second});
  }

public:
  Region(Scan &s, Block &block) : scan(s), block(block) {}
  json::Array recover(size_t ordinal) {
    Value src = block.getArgument(0), result = block.back().getOperand(0);
    auto t = ct(src);
    const auto &spec = scan.c.regions[ordinal];
    check(t.getKeyset().getValue() == "ks0" &&
              scan.bases.lookup(t.getBasis()).level == spec.level &&
              bits(scale(src)) == spec.inputScale &&
              bits(scale(result)) == spec.outputScale,
          "C2S CT port/scale");
    // The portable pass has checked that every ref is in this single prefix,
    // with the same working basis as the input, before all arithmetic.
    for (auto &op : block.without_terminator()) {
      if (auto pt = dyn_cast<rns::PtRefOp>(op)) {
        check(pts.empty()
                  ? bits(pt.getPt().getType().getScale().getValueAsDouble()) ==
                        spec.ptScale
                  : pts.front().getType() == pt.getPt().getType(),
              "C2S QP PT type/scale");
        identities.try_emplace(pt.getPt(), pts.size());
        pts.push_back(pt.getPt());
      } else if (auto ref = dyn_cast<rns::EvkRefOp>(op))
        keys.push_back(ref.getEvk());
      else
        body.push_back(&op);
    }
    check(pts.size() == (ordinal ? 63 : 32) &&
              keys.size() == (ordinal ? 14 : 10),
          "C2S local reference order");
    auto unpack = cast<rns::CtUnpackOp>(body.front());
    c0 = unpack.getParts()[0];
    c1 = unpack.getParts()[1];
    seen.insert(unpack);
    auto pack = read<rns::CtPackOp>(result);
    unsigned groups = ordinal ? 8 : 4;
    auto totals = [&](Value v) {
      return summands(project(read<rns::NttOp>(v).getInput()), groups);
    };
    auto left = totals(pack.getParts()[0]), right = totals(pack.getParts()[1]);
    for (unsigned i = 0; i < groups; ++i) {
      Value a = left[i], b = right[i];
      int64_t giant = 1;
      if (a.getDefiningOp<rns::AutomorphismOp>()) {
        auto sw = switchPair(a, b);
        giant = sw.g;
        a = sw.residual;
        b = project(sw.high);
      }
      // The first negative signed bucket omits diagonal -32.
      unsigned size = i == 4 ? 7 : 8;
      auto x = summands(a, size), y = summands(b, size);
      for (unsigned j = 0; j < size; ++j)
        term(x[j], y[j], giant);
    }
    json::Array order;
    bool ordered = true;
    for (auto *op : body) {
      check(seen.contains(op) &&
                llvm::all_of(op->getResults(),
                             [](Value v) { return !v.use_empty(); }),
            "dead or external C2S operation");
      if (auto sw = dyn_cast<rns::KeySwitchInnerOp>(op)) {
        ordered &=
            order.size() < keys.size() && sw.getEvk() == keys[order.size()];
        order.push_back(switches.lookup(op));
      }
    }
    return json::Array{std::move(terms), std::move(order), ordered,
                       fingerprint()};
  }
};
} // namespace

json::Array regionEvidence(Scan &s) {
  json::Array definitions;
  if (s.c.replay)
    for (size_t i = 0; i < s.c.regions.size(); ++i)
      definitions.push_back(
          Region(s, s.functions[i + 1].getBody().front()).recover(i));
  return definitions;
}
} // namespace hefra::compiler::artifact
