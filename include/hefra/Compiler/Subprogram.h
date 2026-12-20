#pragma once

#include "hefra/Compiler/Driver.h"

namespace hefra::compiler {
uint64_t subprogramCapabilities() noexcept;
BatchResult runSubprogram(const BatchInput &input);
} // namespace hefra::compiler
