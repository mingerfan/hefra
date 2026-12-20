#include "hefra/Compiler/Offline.h"

namespace hefra::compiler {
uint64_t offlineCapabilities() noexcept { return 0; }

BatchResult runOffline(const BatchInput &) {
  return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                              "Offline native encoding is not implemented");
}
} // namespace hefra::compiler
