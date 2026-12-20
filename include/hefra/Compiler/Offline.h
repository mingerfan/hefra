#pragma once

#include "hefra/Compiler/Driver.h"

namespace hefra::compiler {
uint64_t offlineCapabilities() noexcept;
// Control holds the packed task table. Report in ordinal order, not by
// completion time; outputs never refer to a Python-managed mutable span.
BatchResult runOffline(const BatchInput &input);
} // namespace hefra::compiler
