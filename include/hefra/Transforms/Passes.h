#pragma once

#include "llvm/Support/Error.h"

namespace hefra {

/// Register selected upstream passes once per process.
llvm::Error registerPasses();

} // namespace hefra
