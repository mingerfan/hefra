#include "hefra/IR/Module.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <system_error>

namespace hefra {

llvm::Expected<mlir::OwningOpRef<mlir::ModuleOp>>
parseModule(llvm::StringRef source, mlir::MLIRContext &context) {
  std::string errors;
  mlir::ScopedDiagnosticHandler diagnostics(
      &context, [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(errors);
        diagnostic.print(stream);
        stream << '\n';
        return mlir::success();
      });
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    return llvm::createStringError(std::errc::invalid_argument, errors.c_str());
  return std::move(module);
}

llvm::Error verifyModule(mlir::ModuleOp module) {
  std::string errors;
  mlir::ScopedDiagnosticHandler diagnostics(
      module.getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(errors);
        diagnostic.print(stream);
        stream << '\n';
        return mlir::success();
      });
  if (mlir::failed(mlir::verify(module)))
    return llvm::createStringError(std::errc::io_error, errors.c_str());
  return llvm::Error::success();
}

std::string printModule(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  return text;
}

} // namespace hefra
