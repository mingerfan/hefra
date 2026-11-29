#include "hefra/Transforms/PassPipeline.h"

#include "hefra/IR/Context.h"
#include "hefra/IR/Module.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/raw_ostream.h"

#include <system_error>

namespace hefra {

llvm::Expected<std::string> runPasses(llvm::StringRef source,
                                      llvm::ArrayRef<std::string> passes) {
  std::string pipeline;
  for (const std::string &name : passes) {
    if (!isConfiguredPass(name))
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Unsupported pass: %s", name.c_str());
    if (!pipeline.empty())
      pipeline += ',';
    pipeline += name;
  }

  if (auto error = registerPasses())
    return error;
  mlir::MLIRContext context;
  configureContext(context);
  auto module = parseModule(source, context);
  if (!module)
    return module.takeError();

  std::string errors;
  mlir::ScopedDiagnosticHandler diagnostics(
      &context, [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(errors);
        diagnostic.print(stream);
        stream << '\n';
        return mlir::success();
      });
  mlir::PassManager manager(&context, mlir::ModuleOp::getOperationName());
  llvm::raw_string_ostream errorStream(errors);
  if ((!pipeline.empty() &&
       mlir::failed(mlir::parsePassPipeline(pipeline, manager, errorStream))) ||
      mlir::failed(manager.run((*module)->getOperation())))
    return llvm::createStringError(std::errc::io_error, errors.c_str());
  if (auto error = verifyModule(**module))
    return error;
  return printModule(**module);
}

} // namespace hefra
