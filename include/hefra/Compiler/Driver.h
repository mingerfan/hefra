#pragma once

#include "hefra/Compiler/Limits.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <string>

namespace hefra::compiler {
// Internal only: all tracks and this driver live in the CAPI DSO. No borrowed
// field may survive a call, including in a plan, deferred task or diagnostic.
struct BatchInput {
  HefraCompilerPhase phase;
  MlirModule module;
  llvm::StringRef control;
  llvm::ArrayRef<HefraCompilerBufferV1> inputs, outputs;
  CompileLimits limits;
};

struct BatchResult {
  HefraCompilerStatus status = HEFRA_COMPILER_OK;
  std::string diagnostic, report, moduleBytecode, requests;

  static BatchResult failure(HefraCompilerStatus code, llvm::StringRef message) {
    BatchResult result;
    result.status = code;
    result.diagnostic = message.str();
    return result;
  }
};

uint64_t capabilitiesV1() noexcept;
BatchResult runBatchV1(const HefraCompilerRequestV1 *request);
BatchResult beginPhysicalV1(const HefraCompilerRequestV1 *request,
                            HefraPhysicalPlanHandle **plan);
BatchResult bindPhysicalV1(HefraPhysicalPlanHandle *plan, MlirStringRef layouts);
BatchResult finishPhysicalV1(HefraPhysicalPlanHandle *plan, MlirStringRef images,
                             MlirStringRef mounts);
void releasePhysicalV1(HefraPhysicalPlanHandle *plan) noexcept;
} // namespace hefra::compiler
