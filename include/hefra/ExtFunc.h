#ifndef HEFRA_EXT_FUNC_H
#define HEFRA_EXT_FUNC_H

#include <stddef.h>
#include <stdint.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Hefra host call ABI requires a little-endian platform"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Initialize abi_version fields to this constant and struct_size to sizeof(type).
#define HEFRA_HOST_CALL_ABI_VERSION 1u

typedef enum HefraStatusCode {
  HEFRA_STATUS_OK = 0,
  HEFRA_STATUS_INVALID_ARGUMENT = 1,
  HEFRA_STATUS_OUT_OF_MEMORY = 2,
  HEFRA_STATUS_NOT_FOUND = 3,
  HEFRA_STATUS_DEVICE_ERROR = 4,
  HEFRA_STATUS_VERIFICATION_FAILED = 5,
  HEFRA_STATUS_UNSUPPORTED = 6,
  HEFRA_STATUS_INTERNAL = 7,
} HefraStatusCode;

typedef struct HefraStatus {
  HefraStatusCode code;
  char message[256]; // NUL-terminated if an error description is provided
} HefraStatus;

typedef uint32_t HefraRefTypeId;
typedef enum HefraBuiltinRefTypeId {
  HEFRA_REF_NULL = 0,
  HEFRA_REF_DEVICE = 1,
  HEFRA_REF_BUFFER = 2,
  HEFRA_REF_EXECUTABLE = 3,
  HEFRA_REF_COMMAND_BUFFER = 4,
  HEFRA_REF_FENCE = 5,
  HEFRA_REF_CHANNEL = 6,
  HEFRA_REF_LIST = 7,
  HEFRA_REF_HOST_VIEW = 8,
} HefraBuiltinRefTypeId;

typedef enum HefraHostDType {
  HEFRA_DTYPE_I64 = 1,
  HEFRA_DTYPE_U64 = 2,
  HEFRA_DTYPE_F64 = 3,
  HEFRA_DTYPE_I32 = 4,
  HEFRA_DTYPE_F32 = 5,
  HEFRA_DTYPE_U8  = 6,
  HEFRA_DTYPE_U32 = 7,
} HefraHostDType;

// Opaque; reference counts change only through the runtime callbacks.
typedef struct HefraVmRef HefraVmRef;

// Contiguous host storage usable only within the synchronous host call.
typedef struct HefraHostBufferView {
  uint32_t struct_size;
  uint32_t dtype;       // HefraHostDType
  void* data;
  uint64_t byte_length; // product(shape[0:rank]) * element size
  uint32_t rank;        // <= 8
  uint8_t is_writable;  // 0 for inputs, 1 for newly allocated outputs
  uint8_t reserved[3];
  int64_t shape[8];
} HefraHostBufferView;

typedef struct HefraRuntime HefraRuntime;

typedef struct HefraHostCallContext {
  uint32_t abi_version;
  uint32_t struct_size;
  HefraRuntime* runtime;

  void (*ref_retain)(HefraVmRef* ref);
  void (*ref_release)(HefraVmRef* ref);
  HefraRefTypeId (*ref_type_of)(const HefraVmRef* ref);

  // Returns 0 if ref is not a host view.
  int32_t (*inspect_host_view)(const HefraVmRef* ref, HefraHostBufferView* out_view);

  // Returns a writable view with +1 ownership, or NULL on failure.
  HefraVmRef* (*alloc_host_view)(
      HefraRuntime* rt, uint32_t dtype, uint32_t rank, const int64_t* shape,
      HefraHostBufferView* out_view);
} HefraHostCallContext;

typedef struct HefraHostCallArgs {
  const int64_t* i64_args;
  uint32_t num_i64_args;
  HefraVmRef* const* ref_args; // Borrowed inputs; do not release.
  uint32_t num_ref_args;

  int64_t* i64_rets;     // Caller-allocated and zeroed.
  uint32_t num_i64_rets;
  HefraVmRef** ref_rets; // Initially NULL; callee transfers +1 for each result.
  uint32_t num_ref_rets;
} HefraHostCallArgs;

// Synchronous only: extensions must not retain host views for background work
// or propagate C++ exceptions through the call boundary.
typedef void (*HefraHostFn)(
    const HefraHostCallContext* ctx,
    const HefraHostCallArgs* args,
    void* user_data,
    HefraStatus* out_status);

// Ref type arrays are ordered and have the corresponding num_ref_* lengths.
typedef struct HefraHostFnSignature {
  uint32_t num_i64_args;
  uint32_t num_ref_args;
  const HefraRefTypeId* ref_arg_types;
  uint32_t num_i64_rets;
  uint32_t num_ref_rets;
  const HefraRefTypeId* ref_ret_types;
} HefraHostFnSignature;

// Standalone research host executable ABI. A Linux DSO exports just the C
// query below (default visibility); neither registration nor a Hefra runtime
// dependency is needed. The query and the table/strings/arrays it returns
// must remain valid until dlclose. No constructors may register callbacks.
// Each unique entry_name is a path-free export identifier (1..255 bytes),
// NOT the VM import/allowlist name. The session passes NULL as user_data.
// For v1, signature is (HOST_VIEW) -> (HOST_VIEW), no integers. dtype is
// HEFRA_DTYPE_U32 or HEFRA_DTYPE_U64. Views are dense canonical residues in
// [ciphertext component][ordered basis limb][coefficient] order. The result
// must be fresh and have the same shape/dtype; allocate it via ctx. Never
// retain an argument/result or use a device pointer, stream or async work.
#define HEFRA_HOST_DSO_QUERY_SYMBOL "hefra_host_executable_query_v1"
typedef struct HefraHostExport {
  const char* entry_name;
  HefraHostFn fn;
  HefraHostFnSignature signature;
  uint32_t dtype, reserved; // reserved=0
} HefraHostExport;
typedef struct HefraHostExportTable {
  uint32_t abi_version, struct_size; // HEFRA_HOST_CALL_ABI_VERSION, sizeof(table)
  uint32_t export_count, reserved;   // 1..64, zero
  const HefraHostExport* exports;
} HefraHostExportTable;
typedef const HefraHostExportTable* (*HefraHostQueryLibraryFn)(void);
const HefraHostExportTable* hefra_host_executable_query_v1(void);

#ifdef __cplusplus
} // extern "C"
#define HEFRA_HOST_ASSERT static_assert
#else
#define HEFRA_HOST_ASSERT _Static_assert
#endif

#define HEFRA_HOST_FIELD(type, field, offset) \
  HEFRA_HOST_ASSERT(offsetof(type, field) == (offset), #type "." #field)

HEFRA_HOST_ASSERT(HEFRA_HOST_CALL_ABI_VERSION == 1u, "host call ABI version");
HEFRA_HOST_ASSERT(sizeof(void*) == 8, "64-bit pointers required");
HEFRA_HOST_ASSERT(sizeof(HefraStatusCode) == 4, "status code ABI");
HEFRA_HOST_ASSERT(sizeof(HefraHostDType) == 4, "host dtype ABI");

HEFRA_HOST_ASSERT(sizeof(HefraStatus) == 260, "HefraStatus size");
HEFRA_HOST_FIELD(HefraStatus, code, 0);
HEFRA_HOST_FIELD(HefraStatus, message, 4);

HEFRA_HOST_ASSERT(sizeof(HefraHostBufferView) == 96, "HefraHostBufferView size");
HEFRA_HOST_FIELD(HefraHostBufferView, struct_size, 0);
HEFRA_HOST_FIELD(HefraHostBufferView, dtype, 4);
HEFRA_HOST_FIELD(HefraHostBufferView, data, 8);
HEFRA_HOST_FIELD(HefraHostBufferView, byte_length, 16);
HEFRA_HOST_FIELD(HefraHostBufferView, rank, 24);
HEFRA_HOST_FIELD(HefraHostBufferView, is_writable, 28);
HEFRA_HOST_FIELD(HefraHostBufferView, reserved, 29);
HEFRA_HOST_FIELD(HefraHostBufferView, shape, 32);

HEFRA_HOST_ASSERT(sizeof(HefraHostCallContext) == 56, "HefraHostCallContext size");
HEFRA_HOST_FIELD(HefraHostCallContext, abi_version, 0);
HEFRA_HOST_FIELD(HefraHostCallContext, struct_size, 4);
HEFRA_HOST_FIELD(HefraHostCallContext, runtime, 8);
HEFRA_HOST_FIELD(HefraHostCallContext, ref_retain, 16);
HEFRA_HOST_FIELD(HefraHostCallContext, ref_release, 24);
HEFRA_HOST_FIELD(HefraHostCallContext, ref_type_of, 32);
HEFRA_HOST_FIELD(HefraHostCallContext, inspect_host_view, 40);
HEFRA_HOST_FIELD(HefraHostCallContext, alloc_host_view, 48);

HEFRA_HOST_ASSERT(sizeof(HefraHostCallArgs) == 64, "HefraHostCallArgs size");
HEFRA_HOST_FIELD(HefraHostCallArgs, i64_args, 0);
HEFRA_HOST_FIELD(HefraHostCallArgs, num_i64_args, 8);
HEFRA_HOST_FIELD(HefraHostCallArgs, ref_args, 16);
HEFRA_HOST_FIELD(HefraHostCallArgs, num_ref_args, 24);
HEFRA_HOST_FIELD(HefraHostCallArgs, i64_rets, 32);
HEFRA_HOST_FIELD(HefraHostCallArgs, num_i64_rets, 40);
HEFRA_HOST_FIELD(HefraHostCallArgs, ref_rets, 48);
HEFRA_HOST_FIELD(HefraHostCallArgs, num_ref_rets, 56);

HEFRA_HOST_ASSERT(sizeof(HefraHostFnSignature) == 32, "HefraHostFnSignature size");
HEFRA_HOST_FIELD(HefraHostFnSignature, num_i64_args, 0);
HEFRA_HOST_FIELD(HefraHostFnSignature, num_ref_args, 4);
HEFRA_HOST_FIELD(HefraHostFnSignature, ref_arg_types, 8);
HEFRA_HOST_FIELD(HefraHostFnSignature, num_i64_rets, 16);
HEFRA_HOST_FIELD(HefraHostFnSignature, num_ref_rets, 20);
HEFRA_HOST_FIELD(HefraHostFnSignature, ref_ret_types, 24);

HEFRA_HOST_ASSERT(sizeof(HefraHostExport) == 56, "host export size");
HEFRA_HOST_FIELD(HefraHostExport, signature, 16);
HEFRA_HOST_FIELD(HefraHostExport, dtype, 48);
HEFRA_HOST_ASSERT(sizeof(HefraHostExportTable) == 24, "host export table size");
HEFRA_HOST_FIELD(HefraHostExportTable, exports, 16);

#undef HEFRA_HOST_FIELD
#undef HEFRA_HOST_ASSERT

#ifdef __cplusplus

// Implemented by the process-wide runtime registry, not by each extension.
// Copies name and signature (including arrays) before returning. Re-registering
// the same name/function/signature is a no-op; a conflict returns static text.
extern "C" const char* hefra_register_host_fn(
    const char* name, HefraHostFn fn, const HefraHostFnSignature* signature,
    void* user_data) noexcept;

namespace {

// TU-local helper so extensions export only their registration entry point.
class HefraHostFnRegistryProxy {
public:
  explicit HefraHostFnRegistryProxy(const char* required_prefix) noexcept
      : required_prefix_(required_prefix) {}

  const char* add(const char* name, HefraHostFn fn,
                  const HefraHostFnSignature& signature,
                  void* user_data = nullptr) noexcept {
    if (error_)
      return error_;
    if (!name || !*name || !fn ||
        (signature.num_ref_args && !signature.ref_arg_types) ||
        (signature.num_ref_rets && !signature.ref_ret_types))
      return error_ = "invalid Hefra host function registration";
    const char* suffix = name;
    for (const char* prefix = required_prefix_; *prefix; ++prefix, ++suffix) {
      if (*suffix != *prefix)
        return error_ = "Hefra host function name has the wrong extension prefix";
    }
    if (!*suffix)
      return error_ = "Hefra host function name is missing after the prefix";
    return error_ = hefra_register_host_fn(name, fn, &signature, user_data);
  }

  const char* error() const noexcept { return error_; }

private:
  const char* required_prefix_;
  const char* error_ = nullptr;
};

} // namespace

// The extension build defines HEFRA_EXT_REGISTER_FUNCS_SYMBOL (unique name)
// and HEFRA_EXT_FUNC_PREFIX (from LayerSpec). Return nullptr on success.
#if defined(_WIN32)
#define HEFRA_EXT_FUNC_EXPORT __declspec(dllexport)
#else
#define HEFRA_EXT_FUNC_EXPORT __attribute__((visibility("default")))
#endif

#define HEFRA_REGISTER_EXT_FUNCS(REG_VAR)                                  \
  static void hefraExtRegisterFuncs(::HefraHostFnRegistryProxy&) noexcept;  \
  extern "C" HEFRA_EXT_FUNC_EXPORT const char*                             \
  HEFRA_EXT_REGISTER_FUNCS_SYMBOL() noexcept {                              \
    ::HefraHostFnRegistryProxy registrar(HEFRA_EXT_FUNC_PREFIX);            \
    hefraExtRegisterFuncs(registrar);                                      \
    return registrar.error();                                              \
  }                                                                        \
  static void hefraExtRegisterFuncs(::HefraHostFnRegistryProxy& REG_VAR) noexcept

#endif // __cplusplus
#endif // HEFRA_EXT_FUNC_H
