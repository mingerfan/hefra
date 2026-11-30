#include "MarkModule.h"

#include "mlir/Bindings/Python/Nanobind.h"

NB_MODULE(_hefraExamplePasses, module) {
  module.def("register_passes", &hefraRegisterMarkModulePass);
}
