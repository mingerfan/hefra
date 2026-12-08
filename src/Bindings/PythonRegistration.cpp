#include "RegistrationCAPI.h"

#include "mlir-c/BuiltinAttributes.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>

namespace nb = nanobind;
namespace {
nb::str string(MlirStringRef s) { return nb::str(s.data, s.length); }

// Unbox the builtin record returned by the C API without printing MLIR. Keep
// any extension-specific leaves in a context convention record as real attrs.
nb::object inspectValue(MlirAttribute a) {
  if (mlirAttributeIsNull(a) || mlirAttributeIsAUnit(a))
    return nb::none();
  if (mlirAttributeIsADictionary(a)) {
    nb::dict result;
    for (intptr_t i = 0, n = mlirDictionaryAttrGetNumElements(a); i < n; ++i) {
      auto field = mlirDictionaryAttrGetElement(a, i);
      result[string(mlirIdentifierStr(field.name))] =
          inspectValue(field.attribute);
    }
    return result;
  }
  if (mlirAttributeIsAArray(a)) {
    nb::list result;
    for (intptr_t i = 0, n = mlirArrayAttrGetNumElements(a); i < n; ++i)
      result.append(inspectValue(mlirArrayAttrGetElement(a, i)));
    return result;
  }
  if (mlirAttributeIsAString(a))
    return string(mlirStringAttrGetValue(a));
  if (mlirAttributeIsABool(a))
    return nb::bool_(mlirBoolAttrGetValue(a));
  if (mlirAttributeIsAFloat(a))
    return nb::float_(mlirFloatAttrGetValueDouble(a));
  // Use MLIR's own signedness/arbitrary-precision integer conversion.
  if (mlirAttributeIsAInteger(a))
    return nb::cast(a).attr("value");
  return nb::cast(a);
}
} // namespace

NB_MODULE(_hefraRegistration, module) {
  module.def(
      "inspect_type",
      [](MlirType t) { return inspectValue(hefraInspectType(t)); },
      "Return the typed Hefra port fields, or None. Symbols are bare names, "
      "scale_bits is the IEEE binary64 bit pattern as an integer.");
  module.def(
      "inspect_attr",
      [](MlirAttribute a) { return inspectValue(hefraInspectAttr(a)); },
      "Return the typed basis, crypto-context spec, or device affinity fields, "
      "or None.");
  module.def("has_nvptx_codegen", [] { return hefraHasNvptxCodegen() != 0; });
  module.def(
      "compile_flow_pointwise_ptx",
      [](MlirModule m, int sm, int width,
         std::optional<std::vector<std::string>> entries) {
        std::vector<MlirStringRef> names;
        if (entries)
          for (auto &s : *entries)
            names.push_back(mlirStringRefCreate(s.data(), s.size()));
        std::string text;
        auto kernels = hefraCompileFlowPointwisePtx(
            m, sm, width, entries ? static_cast<intptr_t>(names.size()) : -1,
            names.data(),
            [](MlirStringRef s, void *p) {
              static_cast<std::string *>(p)->assign(s.data, s.length);
            },
            &text);
        if (mlirAttributeIsNull(kernels))
          throw std::runtime_error(text);
        return nb::make_tuple(text, inspectValue(kernels));
      },
      nb::arg("module"), nb::arg("sm"), nb::arg("word_bytes"),
      nb::arg("entry_names") = nb::none());
  module.def("register_dialects", &hefraRegisterDialects);
  module.def("register_passes", [] {
    if (const char *error = hefraRegisterPasses())
      throw std::runtime_error(error);
  });
  module.attr("mlir_version") = hefraMLIRVersion();
}
