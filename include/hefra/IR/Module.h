#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <string>

namespace hefra {

/// Parse failures use std::errc::invalid_argument; diagnostics are in the
/// error. The caller must keep context alive for as long as the returned
/// module.
llvm::Expected<mlir::OwningOpRef<mlir::ModuleOp>>
parseModule(llvm::StringRef source, mlir::MLIRContext &context);

/// Verification failures use std::errc::io_error and retain MLIR diagnostics.
llvm::Error verifyModule(mlir::ModuleOp module);

/// Return MLIR source text; this does not write to stdout.
std::string printModule(mlir::ModuleOp module);

} // namespace hefra
