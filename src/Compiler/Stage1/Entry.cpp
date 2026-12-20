#include "hefra/Compiler/Stage1.h"

namespace hefra::compiler {
uint64_t stage1Capabilities() noexcept { return 0; }

BatchResult runStage1(const BatchInput &) {
  return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                              "Stage 1 native compilation is not implemented");
}
} // namespace hefra::compiler
