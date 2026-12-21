#pragma once

#include "hefra/Compiler/BatchABI.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ThreadPool.h"
#include <memory>

namespace mlir {
class MLIRContext;
}

namespace hefra::compiler {
struct CompileLimits {
  uint32_t jobs;
  uint64_t memoryBytes;
  uint32_t ioDepth;
};

llvm::Expected<CompileLimits> normalizeLimits(const HefraCompilerLimitsV1 &raw);
// Null means run inline. Share the pool across phases; do not multiply jobs
// by creating a second pool inside a worker or attaching it to borrowed IR.
std::unique_ptr<llvm::ThreadPoolInterface> makeThreadPool(CompileLimits limits);

// For tracks reloading IR in a private context. Destruction order matters:
// the context borrows the pool, not the other way around.
class CompileSession {
public:
  explicit CompileSession(CompileLimits limits);
  ~CompileSession();
  mlir::MLIRContext &context() { return *ctx; }
  llvm::ThreadPoolInterface *threadPool() { return pool.get(); }

private:
  std::unique_ptr<llvm::ThreadPoolInterface> pool;
  std::unique_ptr<mlir::MLIRContext> ctx;
};
} // namespace hefra::compiler
