#include "hefra/Dialect/Registration.h"
#include "hefra/Examples/HelloIR.h"
#include "hefra/IR/Context.h"
#include "hefra/IR/Module.h"
#include "hefra/Transforms/PassPipeline.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <system_error>

namespace {
int failures = 0;

void check(bool condition, llvm::StringRef message) {
  if (!condition) {
    llvm::errs() << "FAIL: " << message << '\n';
    ++failures;
  }
}

std::string requireText(llvm::Expected<std::string> result) {
  if (!result) {
    llvm::errs() << "Unexpected error: " << llvm::toString(result.takeError())
                 << '\n';
    ++failures;
    return {};
  }
  return *result;
}

void expectError(llvm::Error error, std::errc code, llvm::StringRef fragment) {
  if (!error) {
    check(false, "Expected an error");
    return;
  }
  llvm::handleAllErrors(std::move(error), [&](const llvm::ErrorInfoBase &info) {
    check(info.convertToErrorCode() == code, "Error classification changed");
    if (!llvm::StringRef(info.message()).contains(fragment)) {
      llvm::errs() << "Expected diagnostic containing '" << fragment
                   << "', got: " << info.message() << '\n';
      ++failures;
    }
  });
}

size_t count(llvm::StringRef text, llvm::StringRef needle) {
  size_t total = 0;
  size_t offset = 0;
  while ((offset = text.find(needle, offset)) != llvm::StringRef::npos) {
    ++total;
    offset += needle.size();
  }
  return total;
}
} // namespace

int main() {
  const std::string fold = R"mlir(
module {
  func.func @fold() -> i32 {
    %a = arith.constant 20 : i32
    %b = arith.constant 22 : i32
    %sum = arith.addi %a, %b : i32
    func.return %sum : i32
  }
}
)mlir";
  mlir::DialectRegistry registry;
  hefra::registerDialects(registry);
  bool supportsExample = registry.getDialectAllocator("arith") &&
                         registry.getDialectAllocator("func");
  auto source = supportsExample ? fold : "module {}";
  std::string original = requireText(hefra::runPasses(source));
  if (supportsExample) {
    check(original.find("arith.addi") != std::string::npos,
          "An empty pipeline must not optimize");
    if (hefra::isConfiguredPass("canonicalize")) {
      auto optimized = requireText(hefra::runPasses(fold, {"canonicalize"}));
      check(optimized.find("arith.addi") == std::string::npos &&
                optimized.find("arith.constant 42") != std::string::npos,
            "Canonicalize must perform real constant folding");
    }
  }

  // Repeated registration must be harmless, including after pipeline execution.
  if (auto error = hefra::registerPasses()) {
    llvm::errs() << llvm::toString(std::move(error)) << '\n';
    ++failures;
  }
  if (auto error = hefra::registerPasses()) {
    llvm::errs() << llvm::toString(std::move(error)) << '\n';
    ++failures;
  }
  for (const std::string name : {"canonicalize", "cse"}) {
    bool configured = hefra::isConfiguredPass(name);
    check(bool(mlir::PassInfo::lookup(name)) == configured,
          "Pass registration and allowlist must agree");
    auto result = hefra::runPasses("module {}", {name});
    check(bool(result) == configured, "Only configured passes may run");
    if (!result)
      expectError(result.takeError(), std::errc::invalid_argument, name);
  }

  const std::string dedup = R"mlir(
module {
  func.func @dedup(%x: i32, %y: i32) -> i32 {
    %a = arith.addi %x, %y : i32
    %b = arith.addi %x, %y : i32
    %sum = arith.addi %a, %b : i32
    func.return %sum : i32
  }
}
)mlir";
  if (supportsExample && hefra::isConfiguredPass("cse"))
    check(count(requireText(hefra::runPasses(dedup, {"cse"})), "arith.addi") ==
              2,
          "CSE must remove a duplicate operation with live uses");

  const std::string hello = requireText(hefra::buildHelloIR());
  check(hello.find("hefra.message = \"Hello, world!\"") != std::string::npos,
        "Hello IR must retain its message attribute");
  check(hello == requireText(hefra::buildHelloIR()),
        "Hello IR must be repeatable");

  // Validate the entire pass request before even parsing malformed input.
  auto rejected = hefra::runPasses("module {", {"not_enabled"});
  check(!rejected, "Unknown pass request must fail");
  if (!rejected)
    expectError(rejected.takeError(), std::errc::invalid_argument,
                "not_enabled");
  auto malformed = hefra::runPasses("module {");
  check(!malformed, "Malformed IR must fail");
  if (!malformed)
    expectError(malformed.takeError(), std::errc::invalid_argument, "expected");
  auto unknown = hefra::runPasses("module { \"not_enabled.op\"() : () -> () }");
  check(!unknown, "Unregistered dialects must not be silently accepted");
  if (!unknown)
    expectError(unknown.takeError(), std::errc::invalid_argument,
                "unregistered dialect");

  for (const std::string name : {"builtin.module(cse)", "cse,canonicalize"}) {
    auto pipeline = hefra::runPasses("module {}", {name});
    check(!pipeline, "Pipeline text is not an individual pass name");
    if (!pipeline)
      expectError(pipeline.takeError(), std::errc::invalid_argument, name);
  }

  mlir::MLIRContext context;
  hefra::configureContext(context);
  auto module = hefra::parseModule(source, context);
  if (!module) {
    llvm::errs() << llvm::toString(module.takeError()) << '\n';
    return 1;
  }
  check(hefra::printModule(**module) == original,
        "The IR helpers must preserve the same textual representation");
  if (auto error = hefra::verifyModule(**module)) {
    llvm::errs() << llvm::toString(std::move(error)) << '\n';
    ++failures;
  }
  if (supportsExample) {
    mlir::OpBuilder builder(&context);
    (*module)->walk([&](mlir::Operation *operation) {
      if (operation->getName().getStringRef() == "arith.constant")
        operation->setAttr("value", builder.getStringAttr("invalid"));
    });
    expectError(hefra::verifyModule(**module), std::errc::io_error,
                "arith.constant");
  }

  if (!failures)
    llvm::outs() << "All compiler checks passed.\n";
  return failures ? 1 : 0;
}
