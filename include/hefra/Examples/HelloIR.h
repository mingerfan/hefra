#pragma once

#include "llvm/Support/Error.h"

#include <string>

namespace hefra {

/// Build a verified empty module carrying the Hello World message attribute.
llvm::Expected<std::string> buildHelloIR();

} // namespace hefra
