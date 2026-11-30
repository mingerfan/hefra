#pragma once

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace hefra {

/// Register selected upstream passes and Hefra's own passes once per process.
llvm::Error registerPasses();

/// Query the selected upstream passes allowed by the text pipeline API.
bool isConfiguredPass(llvm::StringRef name);

} // namespace hefra
