#include "hefra/Dialect/Registration.h"
#include "hefra/IR/Context.h"
#include "hefra/IR/Module.h"
#include "hefra/Transforms/PassPipeline.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

namespace {

constexpr char demoIR[] = R"mlir(
module {
  func.func @hello_world() -> i32 {
    %a = arith.constant 20 : i32
    %b = arith.constant 22 : i32
    %sum = arith.addi %a, %b : i32
    func.return %sum : i32
  }
  func.func @cse_demo(%x: i32, %y: i32) -> (i32, i32) {
    %a = arith.muli %x, %y : i32
    %b = arith.muli %x, %y : i32
    func.return %a, %b : i32, i32
  }
}
)mlir";

llvm::Expected<std::string> buildHelloIR() {
  mlir::MLIRContext context;
  hefra::configureContext(context);
  mlir::OpBuilder builder(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(builder.getUnknownLoc());
  module->getOperation()->setAttr("hefra.message",
                                  builder.getStringAttr("Hello, world!"));
  if (auto error = hefra::verifyModule(*module))
    return error;
  return hefra::printModule(*module);
}

int reportError(llvm::Error error) {
  llvm::logAllUnhandledErrors(std::move(error), llvm::errs(), "hefra: ");
  return 1;
}

} // namespace

int main() {
  mlir::DialectRegistry registry;
  hefra::registerDialects(registry);
  llvm::outs() << "Hello, world! (Hefra / MLIR " LLVM_VERSION_STRING ")\n";
  if (!registry.getDialectAllocator("arith") ||
      !registry.getDialectAllocator("func")) {
    auto hello = buildHelloIR();
    if (!hello)
      return reportError(hello.takeError());
    llvm::outs() << *hello << '\n';
    return 0;
  }

  auto before = hefra::runPasses(demoIR);
  if (!before)
    return reportError(before.takeError());
  std::vector<std::string> passes;
  for (auto name : {"canonicalize", "cse"})
    if (hefra::isConfiguredPass(name))
      passes.emplace_back(name);
  auto after = hefra::runPasses(demoIR, passes);
  if (!after)
    return reportError(after.takeError());

  llvm::outs() << "\nBefore optimization:\n" << *before << "\nAfter ";
  llvm::interleave(passes, llvm::outs(), " + ");
  if (passes.empty())
    llvm::outs() << "an empty pipeline";
  llvm::outs() << ":\n" << *after;
  return 0;
}
