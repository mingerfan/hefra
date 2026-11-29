#pragma once

namespace mlir {
class MLIRContext;
} // namespace mlir

namespace hefra {

/// Configure a context without enabling unregistered dialects.
void configureContext(mlir::MLIRContext &context);

} // namespace hefra
