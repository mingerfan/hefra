#include "hefra/Dialect/Registration.h"

#include "hefra/Dialect/FHE/FHEDialect.h"
#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/HAL/HALDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "hefra/Dialect/Stream/StreamDialect.h"
#include "hefra/Dialect/VM/VMDialect.h"

#include "DialectRegistration.inc"

namespace hefra {

void registerDialects(mlir::DialectRegistry &registry) {
  generated::registerUpstreamDialects(registry);
  registry.insert<fhe::FHEDialect, rns::RNSDialect, flow::FlowDialect,
                  stream::StreamDialect, hal::HALDialect, vm::VMDialect>();
}

} // namespace hefra
