#include "hefra/Compiler/Subprogram.h"

namespace hefra::compiler {
uint64_t subprogramCapabilities() noexcept { return 0; }

BatchResult runSubprogram(const BatchInput &) {
  return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                              "Subprogram planning is not implemented");
}
} // namespace hefra::compiler
