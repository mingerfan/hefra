#pragma once

#include "Plan.h"
#include "hefra/Dialect/Flow/FlowDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace hefra::compiler::physical {
using namespace mlir;

struct Parameter {
  StringRef scope, key;
  uint64_t size;
  DictionaryAttr source;
};
struct Port {
  // Arena SSA id when root == 0; otherwise an immediate byte length.
  uint32_t root;
  int8_t format;
  uint64_t value;
};
struct Site {
  uint32_t ordinal, reads;
  SmallVector<Port, 4> ports;
  SmallVector<std::pair<uint32_t, uint32_t>, 1> loads;
};
struct Kernel {
  SymbolRefAttr ref;
  int64_t gx, gy;
  uint64_t workspace;
};
// All MLIR handles here are local to begin(). No module, attribute, value or
// borrowed parameter string is kept by the opaque PhysicalPlan handle.
struct Index {
  flow::DeviceAffinityAttr affinity;
  func::FuncOp host;
  std::vector<Interval> values;
  std::vector<uint32_t> returned;
  std::vector<Parameter> parameters;
  std::vector<Site> sites;
  std::vector<Kernel> kernels;
  std::vector<uint64_t> caps;
  uint64_t naive = 0;
};
func::FuncOp hostOf(ModuleOp module);
BatchResult bytecode(ModuleOp module, uint64_t budget);
BatchResult buildStream(ModuleOp module, Index &index, uint64_t budget);
} // namespace hefra::compiler::physical
