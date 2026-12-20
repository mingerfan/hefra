#include "Batch.h"

namespace hefra::compiler {
uint64_t offlineCapabilities() noexcept {
  return HEFRA_COMPILER_CAP_OFFLINE_ENCODE | HEFRA_COMPILER_CAP_MULTITHREAD;
}

BatchResult runOffline(const BatchInput &input) { return offline::run(input); }
} // namespace hefra::compiler
