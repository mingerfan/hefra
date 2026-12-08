#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <string>
#include <vector>

namespace hefra {
struct NvptxKernel {
  std::string entryName;
  unsigned bindingCount;
};
struct NvptxImage {
  std::string ptx;
  std::vector<NvptxKernel> kernels;
};
using NvptxEntries = std::optional<llvm::ArrayRef<llvm::StringRef>>;

// Lower selected executables into a fresh device-only module; never mutate the
// host program (in particular its exports, dispatch sites or symbol names).
llvm::Error lowerFlowPointwiseToNVVM(mlir::ModuleOp input,
                                     mlir::ModuleOp device, int wordBytes,
                                     NvptxEntries entries,
                                     std::vector<NvptxKernel> &kernels);
llvm::Expected<NvptxImage> compileFlowPointwisePtx(mlir::ModuleOp input, int sm,
                                                   int wordBytes,
                                                   NvptxEntries entries);
} // namespace hefra
