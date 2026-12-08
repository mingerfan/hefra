#include "hefra/Codegen/NvptxEmit.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"

using namespace mlir;

llvm::Expected<hefra::NvptxImage>
hefra::compileFlowPointwisePtx(ModuleOp input, int sm, int wordBytes,
                               NvptxEntries entries) {
  if (!input || (wordBytes != 4 && wordBytes != 8) || sm < 70 || sm > 120)
    return llvm::createStringError(
        "expected a module, sm in [70,120], and word_bytes 4 or 8");
  static const bool initialized = [] {
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
    return true;
  }();
  (void)initialized;
  const llvm::Triple triple("nvptx64-nvidia-cuda");
  std::string error;
  auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target)
    return llvm::createStringError(error);
  auto cpu = "sm_" + std::to_string(sm);
  // Unrecognized CPUs otherwise just produce an LLVM warning and fall back.
  auto info = std::unique_ptr<llvm::MCSubtargetInfo>(
      target->createMCSubtargetInfo(triple, "", ""));
  if (!info || !info->isCPUStringValid(cpu))
    return llvm::createStringError("unknown NVPTX CPU: " + cpu);
  // Pin the deployment baseline, but do not pass an illegal (SM, ISA)
  // pair to LLVM. NVPTXSubtarget::getMinPTXVersionForSM enforces these
  // architecture floors via reportFatalUsageError, not a recoverable error.
  // In particular Ada/Hopper need 7.8, still accepted by CUDA 11.8.
  std::string features = sm >= 80 ? "+ptx75" : "+ptx70";
  switch (sm) {
  case 89:
  case 90:
    features += ",+ptx78";
    break;
  case 100:
  case 101:
    features += ",+ptx86";
    break;
  case 120:
    features += ",+ptx87";
    break;
  case 103:
    features += ",+ptx88";
    break;
  case 88:
  case 110:
    features += ",+ptx90";
    break;
  }
  auto tm = std::unique_ptr<llvm::TargetMachine>(
      target->createTargetMachine(triple, cpu, features, {}, std::nullopt));
  if (!tm)
    return llvm::createStringError("could not create NVPTX TargetMachine");

  auto &ctx = *input.getContext();
  registerBuiltinDialectTranslation(ctx);
  registerLLVMDialectTranslation(ctx);
  registerNVVMDialectTranslation(ctx);
  ctx.loadDialect<LLVM::LLVMDialect, NVVM::NVVMDialect>();
  OwningOpRef<ModuleOp> device = ModuleOp::create(UnknownLoc::get(&ctx));
  Builder builder(&ctx);
  (*device)->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
                     builder.getStringAttr(triple.str()));
  (*device)->setAttr(
      LLVM::LLVMDialect::getDataLayoutAttrName(),
      builder.getStringAttr(tm->createDataLayout().getStringRepresentation()));
  NvptxImage image;
  if (auto err = lowerFlowPointwiseToNVVM(input, *device, wordBytes, entries,
                                          image.kernels))
    return err;
  if (failed(verify(*device)))
    return llvm::createStringError("invalid lowered NVVM module");
  llvm::LLVMContext llvmContext;
  auto mod = translateModuleToLLVMIR(*device, llvmContext, "pointwise");
  if (!mod)
    return llvm::createStringError(
        "failed to translate NVVM module to LLVM IR");
  llvm::SmallVector<char, 0> buffer;
  llvm::raw_svector_ostream stream(buffer);
  {
    llvm::legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, stream, nullptr,
                                llvm::CodeGenFileType::AssemblyFile))
      return llvm::createStringError("NVPTX TargetMachine cannot emit assembly");
    pm.run(*mod);
  }
  image.ptx.assign(buffer.begin(), buffer.end());
  return image;
}
