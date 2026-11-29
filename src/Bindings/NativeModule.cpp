#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "hefra/Dialect/Registration.h"
#include "hefra/Examples/HelloIR.h"
#include "hefra/Transforms/PassPipeline.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/IR/DialectRegistry.h"
#include "llvm/Config/llvm-config.h"

#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

PyObject *toPython(llvm::Expected<std::string> result) {
  if (result)
    return PyUnicode_FromStringAndSize(result->data(), result->size());
  llvm::handleAllErrors(result.takeError(),
                        [](const llvm::ErrorInfoBase &error) {
                          auto code = error.convertToErrorCode();
                          PyObject *type = code == std::errc::invalid_argument
                                               ? PyExc_ValueError
                                               : PyExc_RuntimeError;
                          PyErr_SetString(type, error.message().c_str());
                        });
  return nullptr;
}

bool asUtf8(PyObject *object, llvm::StringRef &text) {
  Py_ssize_t size;
  const char *data = PyUnicode_AsUTF8AndSize(object, &size);
  if (!data)
    return false;
  text = llvm::StringRef(data, size);
  return true;
}

PyObject *buildHelloIR(PyObject *, PyObject *) {
  return toPython(hefra::buildHelloIR());
}

PyObject *runPasses(PyObject *, PyObject *args) {
  const char *input;
  PyObject *passes;
  if (!PyArg_ParseTuple(args, "sO:run_passes", &input, &passes))
    return nullptr;
  PyObject *sequence =
      PySequence_Fast(passes, "passes must be a sequence of names");
  if (!sequence)
    return nullptr;
  Py_ssize_t count = PySequence_Fast_GET_SIZE(sequence);
  std::vector<std::string> names;
  names.reserve(count);
  for (Py_ssize_t i = 0; i < count; ++i) {
    llvm::StringRef name;
    if (!asUtf8(PySequence_Fast_GET_ITEM(sequence, i), name)) {
      Py_DECREF(sequence);
      return nullptr;
    }
    names.push_back(name.str());
  }
  Py_DECREF(sequence);
  return toPython(hefra::runPasses(input, names));
}

PyObject *hasDialect(PyObject *, PyObject *object) {
  llvm::StringRef name;
  if (!asUtf8(object, name))
    return nullptr;
  mlir::DialectRegistry registry;
  hefra::registerDialects(registry);
  return PyBool_FromLong(static_cast<bool>(registry.getDialectAllocator(name)));
}

PyObject *hasPass(PyObject *, PyObject *object) {
  llvm::StringRef name;
  if (!asUtf8(object, name))
    return nullptr;
  return PyBool_FromLong(hefra::isConfiguredPass(name));
}

PyMethodDef methods[] = {
    {"build_hello_ir", buildHelloIR, METH_NOARGS,
     "Create, verify and print a Hello World MLIR module."},
    {"run_passes", runPasses, METH_VARARGS,
     "Parse MLIR and run only explicitly allowed passes."},
    {"has_dialect", hasDialect, METH_O, "Check for a registered dialect."},
    {"has_pass", hasPass, METH_O, "Check for a configured pass."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef moduleDefinition = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Hefra's minimal MLIR bridge.",
    -1,
    methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

} // namespace

PyMODINIT_FUNC PyInit__native() {
  if (auto error = hefra::registerPasses()) {
    PyErr_SetString(PyExc_ImportError,
                    llvm::toString(std::move(error)).c_str());
    return nullptr;
  }
  PyObject *module = PyModule_Create(&moduleDefinition);
  if (!module)
    return nullptr;
  if (PyModule_AddStringConstant(module, "mlir_version", LLVM_VERSION_STRING) <
      0) {
    Py_DECREF(module);
    return nullptr;
  }
  return module;
}
