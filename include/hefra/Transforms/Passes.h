#pragma once

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace hefra {

/// Register configured pass factories once per process. Safe to call
/// repeatedly.
llvm::Error registerPasses();

/// Query the same pass table used for registration.
bool isConfiguredPass(llvm::StringRef name);

} // namespace hefra
