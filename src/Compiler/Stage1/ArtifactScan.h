// Internal, synchronous Gate 1B state. None of these handles escape the batch.
#pragma once

#include "hefra/Compiler/Stage1.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/JSON.h"
#include <vector>

namespace hefra::compiler::artifact {
using namespace mlir;
namespace json = llvm::json;
using Row = std::vector<int64_t>;
using Body = llvm::ArrayRef<Operation *>;
using Values = llvm::DenseSet<Value>;
using Ops = llvm::DenseSet<Operation *>;

struct Plan {
  size_t count, inputLevel, recoveryLevel, weight;
  bool real, project;
};

struct RegionSpec {
  int64_t level;
  StringRef inputScale, ptScale, outputScale;
};

struct SwitchSource {
  size_t ordinal;
  int64_t level;
  StringRef keyset;
};

struct Control {
  bool replay, research, compact, variable, switches, bootstrap;
  int64_t n;
  Row q, p;
  std::vector<RegionSpec> regions;
  std::vector<Row> levels, partition;
  std::vector<double> divisors;
  // One main CT ordinal per inner (null for a contract/template inner).
  // Private ordinals are logical witness anchors, never indices into main.
  std::vector<std::optional<SwitchSource>> sources;
  std::vector<Plan> plans;
  bool read(const json::Value &value);
};

struct Basis {
  int64_t level = -1;
  size_t aux = 0;
  bool working() const { return level >= 0 && !aux; }
  bool extended() const { return level >= 0 && aux; }
};

struct Digit {
  Value source;
  int64_t index, width;
};

struct Coverage {
  StringRef name;
  size_t count;
  int64_t width;
  llvm::DenseSet<int64_t> primes;
  bool opaque = false;
};

struct Scan {
  explicit Scan(const BatchInput &input);
  ModuleOp module;
  Control c{};
  BatchResult result;
  uint64_t remaining;
  bool charge(uint64_t count, uint64_t bytes);
  bool reject(const llvm::Twine &message);
  bool run();
  bool function(func::FuncOp fn, size_t index);
  bool operation(Operation *op, size_t index, size_t position);
  bool port(Value value, size_t index);
  bool classify(rns::BasisAttr basis);
  bool reference(rns::EvkRefOp ref);
  bool active(Basis basis, int64_t width, SmallVectorImpl<int32_t> &ids);
  bool switching(Operation *op);
  bool checkVariable();
  bool replaySwitches();
  bool primitive(rns::KeySwitchInnerOp sw, Value source, Ops &owned);
  bool replayBootstrap();
  bool report();

  // Function-local SSA is checked in forward order. Only stable program
  // order (not map iteration or MLIR addresses) is visible in the report.
  llvm::DenseMap<rns::BasisAttr, Basis> bases;
  llvm::DenseMap<Type, size_t> types;
  llvm::DenseMap<Value, Digit> digits;
  llvm::DenseMap<Value, SmallVector<std::pair<StringRef, unsigned>, 2>> roles;
  llvm::DenseMap<Value, int64_t> switched;
  llvm::DenseMap<Value, SmallVector<size_t, 2>> dependencies;
  llvm::DenseMap<Value, size_t> keyIndex, ctIndex;
  llvm::DenseMap<Operation *, size_t> scopes;
  llvm::StringMap<DictionaryAttr> rawIds;
  llvm::StringMap<size_t> layoutIndex;
  std::vector<Coverage> coverage;
  std::vector<Value> ups, downs, cts, refs;
  std::vector<Operation *> body, events;
  std::vector<func::FuncOp> functions;
  std::vector<size_t> raises, crosses;
  Values sparse;
  bool unrelated = false;
  json::Array ports, inputs, outputs, raw, pt, evks, opaques, observations,
      weights, switchEvents, definitions;
};

json::Array regionEvidence(Scan &s);
std::string bits(double value);
inline rns::CtType ct(Value value) {
  return cast<rns::CtType>(value.getType());
}
inline double scale(Value value) {
  return ct(value).getScale().getValueAsDouble();
}
} // namespace hefra::compiler::artifact
