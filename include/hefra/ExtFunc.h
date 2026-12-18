#ifndef HEFRA_EXT_FUNC_H
#define HEFRA_EXT_FUNC_H

#include <stddef.h>
#include <stdint.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Hefra host call ABI requires a little-endian platform"
#endif

#ifdef __cplusplus
extern "C" {
#define HEFRA_HOST_NOEXCEPT noexcept
#else
#define HEFRA_HOST_NOEXCEPT
#endif

// Select the version explicitly; v1 view callbacks keep the original layout.
#define HEFRA_HOST_CALL_ABI_VERSION 1u
#define HEFRA_BUFFER_CALL_ABI_VERSION 2u
#define HEFRA_BUFFER_CALL_ABI_VERSION_V3 3u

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
// query for its ABI (default visibility); neither registration nor a Hefra runtime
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
  uint32_t abi_version, struct_size; // selected ABI version, sizeof(table)
  uint32_t export_count, reserved;   // 1..64, zero
  const HefraHostExport* exports;
} HefraHostExportTable;
typedef const HefraHostExportTable* (*HefraHostQueryLibraryFn)(void);
const HefraHostExportTable* hefra_host_executable_query_v1(void);

// The v2 query returns the SAME table layout with version 2, U32/U64 dtype,
// reserved fields zero and signature {0, 2, [LIST, LIST], 0, 0, NULL}.
#define HEFRA_BUFFER_DSO_QUERY_SYMBOL "hefra_host_executable_query_v2"
const HefraHostExportTable* hefra_host_executable_query_v2(void);

// The v3 query uses the same two-list signature and table, version 3.
#define HEFRA_BUFFER_DSO_QUERY_SYMBOL_V3 "hefra_host_executable_query_v3"
const HefraHostExportTable* hefra_host_executable_query_v3(void);

#define HEFRA_BUFFER_CPU 1u
#define HEFRA_BUFFER_CUDA 2u
// data includes the subspan offset. It is a CPU address or a CUDA device
// address in the borrowed CUcontext (context). device_ordinal is NOT inferred
// from logical_rank. Only ring_degree consecutive residues at byte offset
// c * component_stride_bytes + j * limb_stride_bytes for c < ncomp and
// j < limb_count are payload. Never access padding or exceed span_bytes.
// For k = limb_indices[j], basis[k] is a call-local ID and moduli[k] is the
// full arithmetic modulus. Neither array has more than basis_count entries.
// An empty rank has limb_count=span_bytes=0 and NULL buffer and data.
typedef struct HefraBufferShard {
  const HefraVmRef* buffer;
  void* data;
  void* context;
  int32_t device_ordinal;
  uint32_t logical_rank, device_kind, is_writable, limb_count;
  const uint32_t* limb_indices;
  uint64_t span_bytes, component_stride_bytes, limb_stride_bytes;
} HefraBufferShard;

// Check base.abi_version and base.struct_size == sizeof(HefraBufferCallContext)
// before casting the callback context. Only ref_type_of and get_shard are
// available; ownership and host-view callbacks are NULL. ref_args[0] (read
// only) and [1] (preallocated writable output) are immutable List<Buffer>,
// each with rank_count elements in plan order. No integers or results.
// get_shard returns 1 (including empty ranks) or 0 on invalid arguments;
// pass the original context and one of these two lists, not a buffer ref.
// All refs, pointers and contexts are borrowed for this one synchronous call.
// Never retain, release or cache them. The author performs any transfers,
// restores the calling thread's context and completes all work using borrowed
// memory before returning, even on error. No exceptions may cross this ABI.
typedef struct HefraBufferCallContext {
  HefraHostCallContext base;
  uint32_t ncomp, ring_degree, basis_count, dtype, rank_count;
  // Ordered Stage 1 IDs may exceed 32 bits. Native catalogs use the prime
  // itself as the ID; use moduli (not limb_indices) for arithmetic.
  const uint64_t* basis;
  const uint64_t* moduli;
  int32_t (*get_shard)(const HefraHostCallContext*, const HefraVmRef* list,
                       uint32_t rank_index, HefraBufferShard* out);
} HefraBufferCallContext;

// V3: ordered NTT-domain ports. ncomp=1 is PT, 2 or 3 is CT. scale_bits
// is the positive finite IEEE binary64 bit pattern. For each shard use this
// port's own basis and moduli, indexed by the shard's limb_indices.
typedef struct HefraBufferPort {
  uint32_t ncomp, basis_count;
  uint64_t scale_bits;
  const uint64_t *basis, *moduli;
} HefraBufferPort;

// Same borrowed lifetime, access and synchronization rules as v2. Check
// version 3 and sizeof(HefraBufferCallContextV3) before casting. ref_args[0]
// and [1] are the input and output lists, indexed [port][rank] in that order.
// Each direction has 1..256 ports; empty ranks are independent per port.
// params is NUL-terminated canonical UTF-8 JSON; params_size excludes the NUL.
typedef struct HefraBufferCallContextV3 {
  HefraHostCallContext base;
  uint32_t ring_degree, dtype, rank_count, input_count, output_count, params_size;
  const HefraBufferPort *inputs, *outputs;
  const char *params;
  int32_t (*get_shard)(const HefraHostCallContext*, const HefraVmRef* list,
                       uint32_t port_index, uint32_t rank_index, HefraBufferShard* out);
} HefraBufferCallContextV3;

// Process-wide alternative to a v2 DSO. Copies the non-builtin import name;
// code and user_data must outlive all calls. Same name/fn/dtype keeps the
// first user_data. Returns NULL on success or static error text. Registration
// neither authorizes an import nor makes this function directly VM-callable.
const char* hefra_register_buffer_fn(const char* name, HefraHostFn fn, uint32_t dtype,
                                     void* user_data) HEFRA_HOST_NOEXCEPT;
// V3 registration shares the name namespace, but never matches a v2 site.
const char* hefra_register_buffer_fn_v3(const char* name, HefraHostFn fn, uint32_t dtype,
                                        void* user_data) HEFRA_HOST_NOEXCEPT;
#undef HEFRA_HOST_NOEXCEPT

#ifdef __cplusplus
} // extern "C"
#define HEFRA_HOST_ASSERT static_assert
#else
#define HEFRA_HOST_ASSERT _Static_assert
#endif

#define HEFRA_HOST_FIELD(type, field, offset) \
  HEFRA_HOST_ASSERT(offsetof(type, field) == (offset), #type "." #field)

HEFRA_HOST_ASSERT(HEFRA_HOST_CALL_ABI_VERSION == 1u, "host call ABI version");
HEFRA_HOST_ASSERT(HEFRA_BUFFER_CALL_ABI_VERSION == 2u, "buffer call ABI version");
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

HEFRA_HOST_ASSERT(sizeof(HefraBufferShard) == 80, "HefraBufferShard size");
HEFRA_HOST_FIELD(HefraBufferShard, buffer, 0);
HEFRA_HOST_FIELD(HefraBufferShard, data, 8);
HEFRA_HOST_FIELD(HefraBufferShard, context, 16);
HEFRA_HOST_FIELD(HefraBufferShard, device_ordinal, 24);
HEFRA_HOST_FIELD(HefraBufferShard, logical_rank, 28);
HEFRA_HOST_FIELD(HefraBufferShard, device_kind, 32);
HEFRA_HOST_FIELD(HefraBufferShard, is_writable, 36);
HEFRA_HOST_FIELD(HefraBufferShard, limb_count, 40);
HEFRA_HOST_FIELD(HefraBufferShard, limb_indices, 48);
HEFRA_HOST_FIELD(HefraBufferShard, span_bytes, 56);
HEFRA_HOST_FIELD(HefraBufferShard, component_stride_bytes, 64);
HEFRA_HOST_FIELD(HefraBufferShard, limb_stride_bytes, 72);

HEFRA_HOST_ASSERT(sizeof(HefraBufferCallContext) == 104, "HefraBufferCallContext size");
HEFRA_HOST_FIELD(HefraBufferCallContext, base, 0);
HEFRA_HOST_FIELD(HefraBufferCallContext, ncomp, 56);
HEFRA_HOST_FIELD(HefraBufferCallContext, ring_degree, 60);
HEFRA_HOST_FIELD(HefraBufferCallContext, basis_count, 64);
HEFRA_HOST_FIELD(HefraBufferCallContext, dtype, 68);
HEFRA_HOST_FIELD(HefraBufferCallContext, rank_count, 72);
HEFRA_HOST_FIELD(HefraBufferCallContext, basis, 80);
HEFRA_HOST_FIELD(HefraBufferCallContext, moduli, 88);
HEFRA_HOST_FIELD(HefraBufferCallContext, get_shard, 96);

HEFRA_HOST_ASSERT(HEFRA_BUFFER_CALL_ABI_VERSION_V3 == 3u, "multiport buffer call ABI version");
HEFRA_HOST_ASSERT(sizeof(HefraBufferPort) == 32, "HefraBufferPort size");
HEFRA_HOST_FIELD(HefraBufferPort, ncomp, 0);
HEFRA_HOST_FIELD(HefraBufferPort, basis_count, 4);
HEFRA_HOST_FIELD(HefraBufferPort, scale_bits, 8);
HEFRA_HOST_FIELD(HefraBufferPort, basis, 16);
HEFRA_HOST_FIELD(HefraBufferPort, moduli, 24);
HEFRA_HOST_ASSERT(sizeof(HefraBufferCallContextV3) == 112, "HefraBufferCallContextV3 size");
HEFRA_HOST_FIELD(HefraBufferCallContextV3, base, 0);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, ring_degree, 56);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, dtype, 60);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, rank_count, 64);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, input_count, 68);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, output_count, 72);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, params_size, 76);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, inputs, 80);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, outputs, 88);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, params, 96);
HEFRA_HOST_FIELD(HefraBufferCallContextV3, get_shard, 104);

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
