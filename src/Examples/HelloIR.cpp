#include "hefra/Examples/HelloIR.h"

#include "hefra/IR/Context.h"
#include "hefra/IR/Module.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"

namespace hefra {

llvm::Expected<std::string> buildHelloIR() {
  mlir::MLIRContext context;
  configureContext(context);
  mlir::OpBuilder builder(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(builder.getUnknownLoc());
  module->getOperation()->setAttr("hefra.message",
                                  builder.getStringAttr("Hello, world!"));
  if (auto error = verifyModule(*module))
    return error;
  return printModule(*module);
}

} // namespace hefra
