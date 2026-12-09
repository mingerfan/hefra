#include "Pointwise.h"

#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"

#include <utility>

using namespace mlir;

namespace hefra {
namespace {

llvm::Expected<nvptx::ExecutableSelection>
selectExecutables(ModuleOp input, NvptxEntries entries) {
  llvm::StringMap<flow::ExecutableOp> byName;
  nvptx::ExecutableSelection selection;
  auto walked = input.walk<WalkOrder::PreOrder>([&](flow::ExecutableOp exe) {
    if (!byName.try_emplace(exe.getSymName(), exe).second)
      return WalkResult::interrupt();
    selection.ordered.push_back(exe);
    return WalkResult::skip();
  });
  if (walked.wasInterrupted())
    return llvm::createStringError("ambiguous flow.executable name");
  if (entries) {
    selection.ordered.clear();
    for (auto name : *entries) {
      auto exe = byName.lookup(name);
      if (!exe)
        return llvm::createStringError("missing flow.executable: " + name);
      selection.ordered.push_back(exe);
    }
  }
  if (selection.ordered.empty())
    return llvm::createStringError("no flow.executable selected");
  for (auto exe : selection.ordered) {
    auto name = exe.getSymName();
    if (name.empty() || name.size() > 255 || llvm::isDigit(name.front()) ||
        !llvm::all_of(name,
                      [](char c) { return llvm::isAlnum(c) || c == '_'; }) ||
        !selection.names.insert(name).second)
      return llvm::createStringError("invalid or duplicate CUDA entry name: " +
                                     name);
  }
  return selection;
}

} // namespace

llvm::Error lowerFlowPointwiseToNVVM(ModuleOp input, ModuleOp device,
                                     int wordBytes, NvptxEntries entries,
                                     std::vector<NvptxKernel> &kernels) {
  if (failed(verify(input)))
    return llvm::createStringError("invalid input module for NVPTX codegen");
  auto catalog = nvptx::readCatalog(input, wordBytes);
  if (!catalog)
    return catalog.takeError();
  auto selection = selectExecutables(input, entries);
  if (!selection)
    return selection.takeError();
  return nvptx::emitKernels(device, *catalog, wordBytes, std::move(*selection),
                            kernels);
}

} // namespace hefra
