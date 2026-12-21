#include "CompilerCAPI.h"
#include "RegistrationCAPI.h"

#include "mlir-c/BuiltinAttributes.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <memory>
#include <mutex>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>
#include <utility>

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

[[noreturn]] void compilerError(HefraCompilerStatus status, nb::str message) {
  nb::module_::import_("hefra._native.compiler_abi")
      .attr("_raise_native_error")(static_cast<int>(status), message);
  throw std::runtime_error("native error handler returned");
}

// Borrow immutable bytes. Snapshot every other buffer, even a read-only view
// (the exporter behind it might still be mutable), before dropping the GIL.
nb::bytes byteSpan(nb::handle value, uint64_t &copyBudget) {
  if (PyBytes_Check(value.ptr()))
    return nb::borrow<nb::bytes>(value);
  Py_buffer view{};
  if (PyObject_GetBuffer(value.ptr(), &view, PyBUF_CONTIG_RO) < 0)
    throw nb::python_error();
  std::unique_ptr<Py_buffer, decltype(&PyBuffer_Release)> release(
      &view, PyBuffer_Release);
  if (view.itemsize != 1 || view.len < 0 || (view.len && !view.buf))
    throw nb::value_error("expected a contiguous byte buffer");
  if (static_cast<uint64_t>(view.len) > copyBudget)
    compilerError(HEFRA_COMPILER_MEMORY_LIMIT,
                  nb::str("compiler buffer snapshots exceed memory_bytes"));
  copyBudget -= view.len;
  return nb::bytes(view.buf, static_cast<size_t>(view.len));
}

MlirStringRef span(const nb::bytes &bytes) {
  return {bytes.c_str(), bytes.size()};
}

template <typename T> T unsignedField(nb::handle value) {
  T number;
  if (!PyLong_CheckExact(value.ptr()) || !nb::try_cast(value, number, false))
    throw nb::value_error("expected an in-range unsigned integer");
  return number;
}

HefraCompilerLimitsV1 limitsV1(nb::handle limits) {
  nb::object type = nb::module_::import_("hefra._native.compile_limits")
                        .attr("CompileLimits");
  if (!nb::isinstance(limits, type))
    throw nb::type_error("expected CompileLimits");
  return {HEFRA_COMPILER_ABI_VERSION, sizeof(HefraCompilerLimitsV1),
          unsignedField<uint32_t>(limits.attr("jobs")),
          unsignedField<uint32_t>(limits.attr("io_depth")),
          unsignedField<uint64_t>(limits.attr("memory_bytes"))};
}

HefraCompilerPhase stage1Phase(const std::string &name) {
  if (name == "plan")
    return HEFRA_COMPILER_STAGE1_PLAN;
  if (name == "analyze")
    return HEFRA_COMPILER_STAGE1_ANALYZE;
  if (name == "expand")
    return HEFRA_COMPILER_STAGE1_EXPAND;
  if (name == "derive")
    return HEFRA_COMPILER_STAGE1_DERIVE;
  if (name == "replay")
    return HEFRA_COMPILER_STAGE1_REPLAY;
  throw nb::value_error("invalid Stage 1 phase");
}

struct BatchRequest {
  nb::bytes control;
  std::vector<nb::bytes> owners;
  std::vector<HefraCompilerBufferV1> buffers;
  HefraCompilerRequestV1 request{};

  BatchRequest(HefraCompilerPhase phase, MlirModule module, nb::handle table,
               nb::handle inputs, nb::handle limits, nb::handle outputs = {}) {
    request.abi_version = HEFRA_COMPILER_ABI_VERSION;
    request.struct_size = sizeof(request);
    request.phase = phase;
    request.module = module;
    request.limits = limitsV1(limits);
    control = byteSpan(table, request.limits.memory_bytes);
    request.control = span(control);
    append(inputs, false);
    size_t split = buffers.size();
    if (outputs.is_valid())
      append(outputs, true);
    if (!request.limits.memory_bytes)
      compilerError(HEFRA_COMPILER_MEMORY_LIMIT,
                    nb::str("no working memory after compiler buffer snapshots"));
    request.buffers = buffers.data();
    request.buffer_count = static_cast<uint32_t>(buffers.size());
    request.output_count = static_cast<uint32_t>(buffers.size() - split);
  }

  void append(nb::handle table, bool output) {
    nb::tuple items;
    if (PyObject_CheckBuffer(table.ptr())) {
      items = nb::make_tuple(table);
    } else if (PyList_CheckExact(table.ptr()) || PyTuple_CheckExact(table.ptr())) {
      if (nb::len(table) > HEFRA_COMPILER_MAX_BUFFERS - buffers.size())
        throw nb::value_error("too many compiler buffers");
      items = nb::tuple(table);
    } else {
      throw nb::type_error("expected a byte buffer or a list/tuple of buffers");
    }
    if (items.size() > HEFRA_COMPILER_MAX_BUFFERS - buffers.size())
      throw nb::value_error("too many compiler buffers");
    for (auto item : items) {
      HefraCompilerBufferV1 b{};
      b.abi_version = HEFRA_COMPILER_ABI_VERSION;
      b.struct_size = sizeof(b);
      if (PyTuple_Check(item.ptr())) {
        auto range = nb::borrow<nb::tuple>(item);
        if (range.size() != 3)
          throw nb::value_error("expected (fd, offset, size)");
        b.kind = output ? HEFRA_COMPILER_WRITE_FD : HEFRA_COMPILER_READ_FD;
        auto fd = unsignedField<uint32_t>(range[0]);
        if (fd > INT32_MAX)
          throw nb::value_error("file descriptor out of range");
        b.fd = static_cast<int32_t>(fd);
        b.offset = unsignedField<uint64_t>(range[1]);
        b.size = unsignedField<uint64_t>(range[2]);
      } else {
        b.kind = HEFRA_COMPILER_BYTES;
        b.fd = -1;
        owners.push_back(byteSpan(item, request.limits.memory_bytes));
        b.data = owners.back().data();
        b.size = owners.back().size();
      }
      buffers.push_back(b);
    }
  }
};

template <typename Call> nb::tuple invokeBatch(Call call) {
  HefraCompilerResultHandle *raw = nullptr;
  HefraCompilerResultViewV1 view{HEFRA_COMPILER_ABI_VERSION, sizeof(view)};
  HefraCompilerStatus status;
  {
    nb::gil_scoped_release release;
    status = call(&raw);
    if (raw && (hefraCompilerResultViewV1(raw, &view) != HEFRA_COMPILER_OK ||
                view.status != status))
      status = HEFRA_COMPILER_INTERNAL_ERROR;
  }
  std::unique_ptr<HefraCompilerResultHandle, decltype(&hefraCompilerReleaseV1)>
      result(raw, hefraCompilerReleaseV1);
  if (!raw && status == HEFRA_COMPILER_OK)
    status = HEFRA_COMPILER_INTERNAL_ERROR;
  if (status != HEFRA_COMPILER_OK) {
    compilerError(status, view.diagnostic.length
                              ? string(view.diagnostic)
                              : nb::str("compiler batch failed without a diagnostic"));
  }
  auto bytes = [](MlirStringRef s) { return nb::bytes(s.data, s.length); };
  nb::object bytecode = nb::none();
  if (view.module_bytecode.length)
    bytecode = bytes(view.module_bytecode);
  return nb::make_tuple(bytes(view.report), bytecode, bytes(view.requests));
}

// No Python constructor or address accessor. Never wait for a concurrent
// use while holding the GIL: that call must reacquire it to return.
struct PhysicalOwner {
  explicit PhysicalOwner(uint64_t budget) : memoryBytes(budget) {}
  const uint64_t memoryBytes;
  HefraPhysicalPlanHandle *plan = nullptr;
  std::mutex mutex;
  auto lock() {
    std::unique_lock<std::mutex> guard(mutex, std::try_to_lock);
    if (!guard)
      throw nb::value_error("physical plan is busy");
    return guard;
  }
  void close() noexcept { hefraPhysicalReleaseV1(std::exchange(plan, nullptr)); }
  ~PhysicalOwner() { close(); }
};

void bindCompiler(nb::module_ &module) {
  module.def("_compiler_capabilities_v1", &hefraCompilerCapabilitiesV1,
             nb::call_guard<nb::gil_scoped_release>());
  module.def(
      "_s1_run_v1",
      [](const std::string &phase, MlirModule m, nb::handle control,
         nb::handle sources, nb::handle limits) {
        BatchRequest batch(stage1Phase(phase), m, control, sources, limits);
        return invokeBatch([&](auto out) { return hefraCompilerRunV1(&batch.request, out); });
      },
      nb::arg("phase"), nb::arg("module"), nb::arg("control"),
      nb::arg("sources"), nb::arg("limits"));
  module.def(
      "_offline_run_v1",
      [](nb::handle tasks, nb::handle inputs, nb::handle outputs, nb::handle limits) {
        BatchRequest batch(HEFRA_COMPILER_OFFLINE_ENCODE, {}, tasks, inputs, limits, outputs);
        return invokeBatch([&](auto out) { return hefraCompilerRunV1(&batch.request, out); });
      },
      nb::arg("tasks"), nb::arg("inputs"), nb::arg("outputs"), nb::arg("limits"));
  nb::class_<PhysicalOwner>(module, "_PhysicalPlanV1");
  module.def(
      "_physical_begin_v1",
      [](MlirModule flow, nb::handle control, nb::handle params, nb::handle limits) {
        BatchRequest batch(HEFRA_COMPILER_PHYSICAL_BEGIN, flow, control, params, limits);
        auto owner = std::make_unique<PhysicalOwner>(batch.request.limits.memory_bytes);
        auto result = invokeBatch([&](auto out) {
          return hefraPhysicalBeginV1(&batch.request, &owner->plan, out);
        });
        return nb::make_tuple(std::move(owner), result);
      },
      nb::arg("flow"), nb::arg("control"), nb::arg("params"), nb::arg("limits"));
  module.def(
      "_physical_bind_v1",
      [](PhysicalOwner &owner, nb::handle layouts) {
        auto budget = owner.memoryBytes;
        auto bytes = byteSpan(layouts, budget);
        auto table = span(bytes);
        auto guard = owner.lock();
        return invokeBatch([&](auto out) {
          auto status = hefraPhysicalBindV1(owner.plan, table, out);
          if (status != HEFRA_COMPILER_OK)
            owner.close();
          return status;
        });
      },
      nb::arg("handle"), nb::arg("layouts"));
  module.def(
      "_physical_finish_v1",
      [](PhysicalOwner &owner, nb::handle images, nb::handle mounts) {
        auto budget = owner.memoryBytes;
        auto imageBytes = byteSpan(images, budget);
        auto mountBytes = byteSpan(mounts, budget);
        auto imageTable = span(imageBytes), mountTable = span(mountBytes);
        auto guard = owner.lock();
        return invokeBatch([&](auto out) {
          auto status = hefraPhysicalFinishV1(owner.plan, imageTable, mountTable, out);
          owner.close();
          return status;
        });
      },
      nb::arg("handle"), nb::arg("images"), nb::arg("mounts"));
  module.def(
      "_physical_release_v1",
      [](PhysicalOwner &owner) {
        auto guard = owner.lock();
        nb::gil_scoped_release release;
        owner.close();
      },
      nb::arg("handle"));
}
} // namespace

NB_MODULE(_hefraRegistration, module) {
  bindCompiler(module);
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
