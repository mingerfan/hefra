#pragma once

#include "hefra/Codegen/NvptxEmit.h"
#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"

#include <cstdint>

namespace hefra::nvptx {

struct Catalog {
  uint64_t n;
  llvm::DenseMap<int64_t, uint64_t> primes;
};

struct ExecutableSelection {
  llvm::SmallVector<flow::ExecutableOp> ordered;
  // Reserve all selected symbols before emitting any constant tables.
  llvm::StringSet<> names;
};

llvm::Expected<Catalog> readCatalog(mlir::ModuleOp input, int width);
rns::PolyType unbox(mlir::Type type);
llvm::Expected<mlir::func::FuncOp>
checkBody(flow::ExecutableOp exe, const Catalog &catalog, unsigned width);
llvm::Error emitKernels(mlir::ModuleOp device, const Catalog &catalog,
                        unsigned width, ExecutableSelection selection,
                        std::vector<NvptxKernel> &kernels);

} // namespace hefra::nvptx
