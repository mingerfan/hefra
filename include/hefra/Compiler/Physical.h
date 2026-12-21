#pragma once

#include "hefra/Compiler/Driver.h"

namespace hefra::compiler {
// Own all state, including any retained IR. Driver enforces one optional
// bind and one finish; a failed step is terminal and never publishes a plan.
class PhysicalPlan {
public:
  virtual ~PhysicalPlan() = default;
  virtual BatchResult bind(llvm::StringRef layouts) = 0;
  virtual BatchResult finish(llvm::StringRef images, llvm::StringRef mounts) = 0;
};

uint64_t physicalCapabilities() noexcept;
BatchResult beginPhysical(const BatchInput &input,
                          std::unique_ptr<PhysicalPlan> &plan);
} // namespace hefra::compiler
