#include "hefra/Compiler/Physical.h"

namespace hefra::compiler {
uint64_t physicalCapabilities() noexcept { return 0; }

BatchResult beginPhysical(const BatchInput &, std::unique_ptr<PhysicalPlan> &) {
  return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                              "Physical planning is not implemented");
}
} // namespace hefra::compiler
