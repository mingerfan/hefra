#pragma once

#include "hefra/Compiler/Driver.h"

namespace hefra::compiler {
uint64_t stage1Capabilities() noexcept;
// PLAN/EXPAND rewrite only a clone; ANALYZE/DERIVE/REPLAY are read-only.
BatchResult runStage1(const BatchInput &input);
} // namespace hefra::compiler
