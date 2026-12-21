// Phase-local bootstrap evidence. Fingerprints use exactly the compact UTF-8
// JSON arrays of nonlinear.digest; no symbol, SSA or Context is cached across
// calls.
#include "hefra/Compiler/Stage1.h"
#include "hefra/Dialect/FHE/FHEDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;
namespace hefra::compiler {
namespace {
namespace json = llvm::json;
void require(bool ok, StringRef message) {
  if (!ok)
    throw BatchResult::failure(HEFRA_COMPILER_DIAGNOSTIC, message);
}
std::string dump(json::Array value) {
  std::string text;
  llvm::raw_string_ostream(text) << json::Value(std::move(value));
  return text;
}
std::string digest(json::Array value) {
  std::string text = dump(std::move(value));
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)),
                     true);
}
template <typename T> std::string print(T value) {
  std::string text;
  llvm::raw_string_ostream os(text);
  value.print(os);
  return text;
}
struct Label {
  std::string hash;
  int64_t shift = 0;
  json::Array jsonValue() const { return json::Array{hash, shift}; }
};
class Evidence {
  llvm::DenseMap<Type, std::string> types;
  llvm::DenseMap<Value, Label> labels;
  Block &block;
  int64_t n;

  const std::string &type(Value v) {
    auto [it, fresh] = types.try_emplace(v.getType());
    if (fresh)
      it->second = print(v.getType());
    return it->second;
  }
  const Label &get(Value v) {
    auto it = labels.find(v);
    require(it != labels.end(), "unexpected bootstrap SSA input");
    return it->second;
  }
  int64_t galois(int64_t step) const {
    int64_t g = 1, base = 5;
    while (step) {
      if (step & 1)
        g = g * base % (2 * n);
      base = base * base % (2 * n);
      step >>= 1;
    }
    return g;
  }

public:
  Evidence(Block &block, int64_t n) : block(block), n(n) {}
  std::string origins() {
    json::Array calls;
    for (auto [i, arg] : llvm::enumerate(block.getArguments()))
      labels[arg] = {digest(json::Array{"input", i, type(arg)})};
    for (Operation &op : block) {
      json::Array args, attrs;
      for (Value v : op.getOperands())
        args.push_back(get(v).hash);
      if (auto call = dyn_cast<func::CallOp>(op))
        calls.push_back(json::Array{call.getCallee(), json::Array(args)});
      // getAttrs() is MLIR's name-sorted DictionaryAttr, including properties.
      for (NamedAttribute a : op.getAttrs())
        attrs.push_back(
            json::Array{a.getName().getValue(), print(a.getValue())});
      for (auto [i, v] : llvm::enumerate(op.getResults()))
        labels[v] = {
            digest(json::Array{op.getName().getStringRef(), json::Array(attrs),
                               json::Array(args), i, type(v)})};
    }
    return dump(std::move(calls));
  }
  std::string inspect(bool split) {
    auto &ret = block.back();
    require(isa<func::ReturnOp>(ret) && ret.getAttrs().empty() &&
                ret.getNumOperands() == (split ? 2u : 1u),
            "invalid bootstrap terminator");
    SmallVector<Value, 2> ciphertexts;
    for (auto [i, arg] : llvm::enumerate(block.getArguments())) {
      labels[arg] = {digest(json::Array{"arg", i, type(arg)})};
      if (isa<fhe::CtType>(arg.getType()))
        ciphertexts.push_back(arg);
    }
    json::Array schedule, keys;
    size_t boundary = 0;
    for (Operation &op : block.without_terminator()) {
      bool rot = isa<fhe::RotateOp>(op), drop = isa<fhe::ModDropOp>(op);
      require(
          isa<fhe::AddOp, fhe::SubOp, fhe::SquareOp, fhe::MulOp,
              fhe::MulPlainOp, fhe::AddPlainOp, fhe::RescaleNextOp,
              fhe::ModDropOp, fhe::RelinOp, fhe::RotateOp, fhe::ConjugateOp>(
              op) &&
              op.getAttrs().size() == unsigned(rot || drop) &&
              (!rot || op.hasAttr("step")) &&
              (!drop || op.hasAttr("target_level")) && !op.getNumRegions() &&
              op.getNumResults() == 1 && !op.getResult(0).use_empty(),
          "unexpected or dead bootstrap operation");
      Value out = op.getResult(0);
      auto t = dyn_cast<fhe::CtType>(out.getType());
      require(t && t.getScale() && t.getLevel(),
              "invalid bootstrap schedule type");
      auto level = *t.getLevel();
      auto bits = llvm::utohexstr(
          t.getScale().getValue().bitcastToAPInt().getZExtValue(), true, 16);
      schedule.push_back(json::Array{level, bits, t.getNcomp()});
      if (rot) {
        auto step = op.getAttrOfType<IntegerAttr>("step");
        require(step && op.getNumOperands() == 1, "invalid bootstrap rotation");
        int64_t shift = step.getInt() & (n / 2 - 1);
        auto prior = get(op.getOperand(0));
        labels[out] = {prior.hash, (prior.shift + shift) % (n / 2)};
        if (auto g = galois(shift); g != 1)
          keys.push_back(json::Array{"rot", g, level});
      } else {
        json::Array args;
        for (Value v : op.getOperands())
          args.push_back(get(v).jsonValue());
        labels[out] = {
            digest(json::Array{op.getName().getStringRef().drop_front(4),
                               std::move(args), type(out)})};
        if (isa<fhe::RelinOp>(op))
          keys.push_back(json::Array{"relin", nullptr, level});
        if (isa<fhe::ConjugateOp>(op))
          keys.push_back(json::Array{"conj", 2 * n - 1, level});
      }
      if (split && out == ret.getOperand(0))
        boundary = schedule.size();
    }
    auto final = ret.getOperand(ret.getNumOperands() - 1);
    require(!schedule.empty() &&
                llvm::none_of(block.getArguments(),
                              [](Value v) { return v.use_empty(); }) &&
                final == ret.getPrevNode()->getResult(0),
            "incomplete bootstrap decomposition");
    json::Array ideal = get(final).jsonValue();
    if (split) {
      require(ciphertexts.size() == 2 && boundary,
              "invalid pre-raise signature");
      require(boundary < schedule.size(), "missing bootstrap half");
      llvm::DenseSet<Value> live;
      size_t index = 0;
      for (Operation &op : block.without_terminator()) {
        if (!index || index == boundary) {
          live.clear();
          live.insert(ciphertexts[index != 0]);
        }
        for (Value v : op.getOperands())
          require(live.contains(v) || isa<fhe::PtType>(v.getType()),
                  "bootstrap crossed the lift boundary");
        live.insert(op.getResult(0));
        ++index;
      }
      ideal = json::Array{get(ret.getOperand(0)).jsonValue(), std::move(ideal)};
    }
    return dump(json::Array{std::move(ideal), std::move(schedule),
                            std::move(keys), boundary});
  }
};
} // namespace

BatchResult templateEvidence(const BatchInput &input) {
  auto mode = input.control.drop_front(4);
  if ((mode != "origins" && mode != "split" && mode != "single") ||
      !input.inputs.empty())
    return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT,
                                "invalid Stage 1 template control");
  auto module = unwrap(input.module);
  auto attr =
      module->getAttrOfType<fhe::CryptoContextAttr>("fhe.crypto_context");
  auto ring =
      attr ? attr.getSpec().getAs<DictionaryAttr>("ring") : DictionaryAttr{};
  auto degree = ring ? ring.getAs<IntegerAttr>("N") : IntegerAttr{};
  if (!degree || degree.getInt() < 4 || degree.getInt() > (1 << 30))
    return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                                "Stage 1 template context required");
  Block *body = nullptr;
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (fn.isDeclaration())
      continue;
    require(!body && fn.getBody().hasOneBlock(),
            "expected one single-block Stage 1 function");
    body = &fn.getBody().front();
  }
  require(body && !body->empty(), "incomplete bootstrap decomposition");
  Evidence evidence(*body, degree.getInt());
  BatchResult result;
  result.report = mode == "origins" ? evidence.origins()
                                    : evidence.inspect(mode == "split");
  return result;
}
} // namespace hefra::compiler
