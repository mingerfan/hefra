#pragma once

#include "mlir-c/Support.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifndef HEFRA_EXT_REGISTER_SYMBOL
#error "HEFRA_EXT_REGISTER_SYMBOL must be defined by the Hefra extension build."
#endif

#ifndef HEFRA_EXT_ID
#define HEFRA_EXT_ID "unknown"
#endif

#ifndef HEFRA_EXT_PASS_PREFIX
#define HEFRA_EXT_PASS_PREFIX ""
#endif

namespace hefra::ext::detail {

// Immutable metadata carrier returned synchronously to mlir::registerPass() so
// the registered argument, description, and TypeID are frozen at validation time
// and cannot be mutated by stateful factories or cross-factory side effects.
class FrozenMetadataPass final : public mlir::OperationPass<> {
public:
  FrozenMetadataPass(mlir::TypeID typeID, std::string argument,
                     std::string description)
      : mlir::OperationPass<>(typeID), argument_(std::move(argument)),
        description_(std::move(description)) {}

  llvm::StringRef getArgument() const override { return argument_; }
  llvm::StringRef getDescription() const override { return description_; }
  llvm::StringRef getName() const override { return argument_; }
  std::unique_ptr<mlir::Pass> clonePass() const override {
    return std::make_unique<FrozenMetadataPass>(getTypeID(), argument_,
                                                description_);
  }
  void runOnOperation() override { signalPassFailure(); }

private:
  std::string argument_;
  std::string description_;
};

// Returned if a stateful pass factory violates its validated argument or TypeID
// invariant on a subsequent instantiation after registration.
class InvariantViolationPass final
    : public mlir::PassWrapper<InvariantViolationPass, mlir::OperationPass<>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InvariantViolationPass)

  InvariantViolationPass(std::string expectedArg, std::string message)
      : expectedArg_(std::move(expectedArg)), message_(std::move(message)) {}

  llvm::StringRef getArgument() const override { return expectedArg_; }
  llvm::StringRef getDescription() const override {
    return "Internal Hefra invariant guard pass";
  }
  void runOnOperation() override {
    getOperation()->emitError() << message_;
    signalPassFailure();
  }

private:
  std::string expectedArg_;
  std::string message_;
};

class PassRegistrar {
public:
  PassRegistrar(llvm::StringRef extensionId, llvm::StringRef requiredPrefix)
      : extensionId_(extensionId), requiredPrefix_(requiredPrefix) {}

  template <typename PassT>
  void add() {
    factories_.push_back([]() -> std::unique_ptr<mlir::Pass> {
      return std::make_unique<PassT>();
    });
  }

  void addFactory(std::function<std::unique_ptr<mlir::Pass>()> factory) {
    factories_.push_back(std::move(factory));
  }

  std::string commit() {
    struct ValidatedEntry {
      std::string argument;
      std::string description;
      mlir::TypeID typeID;
      std::function<std::unique_ptr<mlir::Pass>()> factory;
    };

    std::vector<ValidatedEntry> validated;
    validated.reserve(factories_.size());
    for (auto &factory : factories_) {
      auto instance = factory ? factory() : nullptr;
      if (!instance)
        return "Extension '" + extensionId_.str() + "' returned a null pass";
      std::string argument = instance->getArgument().str();
      std::string description = instance->getDescription().str();
      mlir::TypeID typeID = instance->getTypeID();
      // Destroy the probe instance immediately; only frozen metadata is kept.
      instance.reset();

      if (argument.empty()) {
        return "Extension '" + extensionId_.str() +
               "' registered a pass with an empty argument";
      }
      if (!requiredPrefix_.empty() &&
          !llvm::StringRef(argument).starts_with(requiredPrefix_)) {
        return "Extension '" + extensionId_.str() + "' pass '" + argument +
               "' must start with prefix '" + requiredPrefix_.str() + "'";
      }
      if (mlir::PassInfo::lookup(argument) != nullptr) {
        return "Extension '" + extensionId_.str() + "' pass '" + argument +
               "' conflicts with an already registered pass";
      }
      for (const auto &previous : validated) {
        if (previous.argument == argument) {
          return "Extension '" + extensionId_.str() +
                 "' registers duplicate pass '" + argument + "'";
        }
      }
      validated.push_back(ValidatedEntry{std::move(argument),
                                         std::move(description), typeID,
                                         factory});
    }

    std::string extId = extensionId_.str();
    for (auto &entry : validated) {
      struct GuardedFactoryState {
        std::mutex mutex;
        bool registered = false;
        std::string extensionId;
        std::string expectedArg;
        std::string expectedDesc;
        mlir::TypeID expectedTypeID;
        std::function<std::unique_ptr<mlir::Pass>()> rawFactory;
      };
      auto state = std::make_shared<GuardedFactoryState>();
      state->extensionId = extId;
      state->expectedArg = entry.argument;
      state->expectedDesc = entry.description;
      state->expectedTypeID = entry.typeID;
      state->rawFactory = std::move(entry.factory);

      // The synchronous call inside mlir::registerPass receives an immutable
      // FrozenMetadataPass carrying the exact validated argument, description,
      // and TypeID. Subsequent instantiations re-verify both argument and TypeID.
      mlir::registerPass(
          [state]() -> std::unique_ptr<mlir::Pass> {
            {
              std::lock_guard<std::mutex> lock(state->mutex);
              if (!state->registered) {
                state->registered = true;
                return std::make_unique<FrozenMetadataPass>(
                    state->expectedTypeID, state->expectedArg,
                    state->expectedDesc);
              }
            }
            auto instance = state->rawFactory ? state->rawFactory() : nullptr;
            if (!instance) {
              return std::make_unique<InvariantViolationPass>(
                  state->expectedArg,
                  "Extension '" + state->extensionId + "' factory for '" +
                      state->expectedArg + "' returned null");
            }
            if (instance->getArgument() != state->expectedArg ||
                instance->getTypeID() != state->expectedTypeID) {
              return std::make_unique<InvariantViolationPass>(
                  state->expectedArg,
                  "Extension '" + state->extensionId + "' factory for '" +
                      state->expectedArg + "' returned mismatched pass '" +
                      instance->getArgument().str() + "'");
            }
            return instance;
          });
    }
    return {};
  }

private:
  llvm::StringRef extensionId_;
  llvm::StringRef requiredPrefix_;
  std::vector<std::function<std::unique_ptr<mlir::Pass>()>> factories_;
};

} // namespace hefra::ext::detail

// Define the extension's isolated C-ABI pass registration entry point.
// Called idempotently from the generated nanobind submodule's register_passes().
#define HEFRA_REGISTER_PASSES(REG_VAR)                                         \
  static void _hefraExtCollectPasses(::hefra::ext::detail::PassRegistrar &);   \
  extern "C" MLIR_CAPI_EXPORTED const char *HEFRA_EXT_REGISTER_SYMBOL() {      \
    static const std::string error = []() -> std::string {                     \
      ::hefra::ext::detail::PassRegistrar registrar(HEFRA_EXT_ID,              \
                                                    HEFRA_EXT_PASS_PREFIX);    \
      _hefraExtCollectPasses(registrar);                                       \
      return registrar.commit();                                               \
    }();                                                                       \
    return error.empty() ? nullptr : error.c_str();                            \
  }                                                                            \
  static void _hefraExtCollectPasses(                                          \
      ::hefra::ext::detail::PassRegistrar &REG_VAR)
