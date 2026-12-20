#include "hefra/Compiler/Limits.h"
#include "mlir/IR/MLIRContext.h"
#include <algorithm>

namespace hefra::compiler {
llvm::Expected<CompileLimits> normalizeLimits(const HefraCompilerLimitsV1 &raw) {
  if (raw.abi_version != HEFRA_COMPILER_ABI_VERSION ||
      raw.struct_size != sizeof(raw))
    return llvm::createStringError("invalid compiler limits ABI version or size");
  if (!raw.jobs || !raw.memory_bytes || !raw.io_depth)
    return llvm::createStringError(
        "jobs, memory_bytes and io_depth must be positive");
  auto jobs = llvm::optimal_concurrency(raw.jobs).compute_thread_count();
  return CompileLimits{jobs, raw.memory_bytes, std::min(raw.io_depth, jobs)};
}

std::unique_ptr<llvm::ThreadPoolInterface> makeThreadPool(CompileLimits limits) {
#if LLVM_ENABLE_THREADS
  if (limits.jobs > 1) {
    llvm::ThreadPoolStrategy strategy;
    strategy.ThreadsRequested = limits.jobs;
    strategy.Limit = true;
    if (strategy.compute_thread_count() > 1) {
      auto pool = std::make_unique<llvm::StdThreadPool>(strategy);
      if (pool->getMaxConcurrency() <= limits.jobs)
        return pool;
    }
  }
#endif
  return nullptr;
}

CompileSession::CompileSession(CompileLimits limits)
    : pool(makeThreadPool(limits)),
      ctx(std::make_unique<mlir::MLIRContext>(
          mlir::MLIRContext::Threading::DISABLED)) {
  if (pool)
    ctx->setThreadPool(*pool);
}
CompileSession::~CompileSession() = default;
} // namespace hefra::compiler
