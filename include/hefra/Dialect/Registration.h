#pragma once

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace hefra {

/// Register the dialects supported by Hefra in the given registry.
void registerDialects(mlir::DialectRegistry &registry);

} // namespace hefra
