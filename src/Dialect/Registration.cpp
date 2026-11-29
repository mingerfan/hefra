#include "hefra/Dialect/Registration.h"

#include "DialectRegistration.inc"

namespace hefra {

void registerDialects(mlir::DialectRegistry &registry) {
  generated::registerUpstreamDialects(registry);
  // Register Hefra-owned dialects here when their implementations are added.
}

} // namespace hefra
