#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <string>

namespace hefra {

/// Parse, run explicitly allowed passes, verify, and return MLIR source text.
/// Unknown pass names and malformed input use std::errc::invalid_argument;
/// configuration and execution failures use std::errc::io_error.
llvm::Expected<std::string> runPasses(llvm::StringRef source,
                                      llvm::ArrayRef<std::string> passes = {});

} // namespace hefra
