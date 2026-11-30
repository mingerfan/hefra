#include "RegistrationCAPI.h"

#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <stdexcept>

NB_MODULE(_hefraRegistration, module) {
  module.def("register_dialects", &hefraRegisterDialects);
  module.def("register_passes", [] {
    if (const char *error = hefraRegisterPasses())
      throw std::runtime_error(error);
  });
  module.attr("mlir_version") = hefraMLIRVersion();
}
