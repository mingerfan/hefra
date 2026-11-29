#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

#include "Components.h"

namespace {
PyObject *printModule(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  return PyUnicode_FromStringAndSize(text.data(), static_cast<Py_ssize_t>(text.size()));
}

bool configureContext(mlir::MLIRContext &context) {
  mlir::DialectRegistry registry;
  std::string error;
  if (!registerConfiguredDialects(registry, error)) {
    PyErr_SetString(PyExc_RuntimeError, error.c_str());
    return false;
  }
  context.appendDialectRegistry(registry);
  return true;
}

PyObject *buildHelloIR(PyObject *, PyObject *) {
  mlir::MLIRContext context;
  if (!configureContext(context))
    return nullptr;
  mlir::OpBuilder builder(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(builder.getUnknownLoc());
  module->getOperation()->setAttr("hefra.message",
                                builder.getStringAttr("Hello, world!"));
  if (mlir::failed(mlir::verify(*module))) {
    PyErr_SetString(PyExc_RuntimeError, "Hello World MLIR module failed verification");
    return nullptr;
  }
  return printModule(*module);
}

PyObject *runPasses(PyObject *, PyObject *args) {
  const char *input;
  PyObject *passes;
  if (!PyArg_ParseTuple(args, "sO:run_passes", &input, &passes))
    return nullptr;
  PyObject *sequence = PySequence_Fast(passes, "passes must be a sequence of names");
  if (!sequence)
    return nullptr;
  std::string pipeline;
  for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(sequence); ++i) {
    const char *name = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(sequence, i));
    if (!name) {
      Py_DECREF(sequence);
      return nullptr;
    }
    bool allowed = false;
    for (const char *entry : configuredPassNames) {
      if (entry && llvm::StringRef(name) == entry)
        allowed = true;
    }
    if (!allowed) {
      PyErr_Format(PyExc_ValueError, "Pass is not in Python component descriptions: %s", name);
      Py_DECREF(sequence);
      return nullptr;
    }
    if (i)
      pipeline += ',';
    pipeline += name;
  }
  Py_DECREF(sequence);

  mlir::MLIRContext context;
  if (!configureContext(context))
    return nullptr;
  std::string errors;
  mlir::ScopedDiagnosticHandler diagnostics(&context, [&](mlir::Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(errors);
    diagnostic.print(stream);
    stream << '\n';
    return mlir::success();
  });
  auto module = mlir::parseSourceString<mlir::ModuleOp>(input, &context);
  if (!module) {
    PyErr_SetString(PyExc_ValueError, errors.c_str());
    return nullptr;
  }
  mlir::PassManager manager(&context, mlir::ModuleOp::getOperationName());
  llvm::raw_string_ostream errorStream(errors);
  if ((!pipeline.empty() && mlir::failed(mlir::parsePassPipeline(pipeline, manager, errorStream))) ||
      mlir::failed(manager.run(module->getOperation())) ||
      mlir::failed(mlir::verify(*module))) {
    PyErr_SetString(PyExc_RuntimeError, errors.c_str());
    return nullptr;
  }
  return printModule(*module);
}

PyMethodDef methods[] = {
    {"build_hello_ir", buildHelloIR, METH_NOARGS,
     "Create, verify and print a Hello World MLIR module."},
    {"run_passes", runPasses, METH_VARARGS,
     "Parse MLIR and run only explicitly allowed passes."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef moduleDefinition = {
    PyModuleDef_HEAD_INIT, "_native", "Hefra's minimal MLIR bridge.", -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};
} // namespace

PyMODINIT_FUNC PyInit__native() {
  mlir::DialectRegistry registry;
  std::string error;
  if (!registerConfiguredDialects(registry, error) || !registerConfiguredPasses(error)) {
    PyErr_SetString(PyExc_ImportError, error.c_str());
    return nullptr;
  }
  PyObject *module = PyModule_Create(&moduleDefinition);
  if (!module)
    return nullptr;
  if (PyModule_AddStringConstant(module, "mlir_version", LLVM_VERSION_STRING) < 0) {
    Py_DECREF(module);
    return nullptr;
  }
  PyObject *snapshot = buildComponentSnapshot();
  // PyModule_AddObject steals the reference only on success.
  if (!snapshot || PyModule_AddObject(module, "component_snapshot", snapshot) < 0) {
    Py_XDECREF(snapshot);
    Py_DECREF(module);
    return nullptr;
  }
  return module;
}
