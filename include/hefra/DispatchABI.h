#ifndef HEFRA_DISPATCH_ABI_H
#define HEFRA_DISPATCH_ABI_H

#include <stddef.h>
#include <stdint.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Hefra dispatch ABI requires a little-endian platform"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Initialize abi_version fields to this constant and struct_size to sizeof(type).
#define HEFRA_DISPATCH_ABI_VERSION 1u

typedef enum HefraBindingAccess {
  HEFRA_BINDING_RO = 0,
  HEFRA_BINDING_RW = 1,
} HefraBindingAccess;

typedef enum HefraBindingFormat {
  HEFRA_FORMAT_RAW_BYTES        = 0,
  HEFRA_FORMAT_CANONICAL_U32_LE = 1,
  HEFRA_FORMAT_CANONICAL_U64_LE = 2,
  HEFRA_FORMAT_I64_LE           = 3,
  HEFRA_FORMAT_F64_LE           = 4,
  HEFRA_FORMAT_F32_LE           = 5,
} HefraBindingFormat;

// Read-only state shared by all workgroups of one dispatch.
typedef struct HefraCpuDispatchState {
  uint32_t abi_version;
  uint32_t struct_size;
  uint32_t workgroup_count[3];
  uint32_t workgroup_size[3];
  uint32_t binding_count;
  uint32_t constant_count;

  void* const* binding_ptrs;       // binding_count pointers, already offset and aligned
  const uint64_t* binding_lengths; // binding_count valid byte lengths
  const uint64_t* constants;       // constant_count scalar values
} HefraCpuDispatchState;

// Scratch is exclusive to one workgroup; there are no hardware barriers.
typedef struct HefraCpuWorkgroupState {
  uint32_t struct_size;
  uint32_t workgroup_id[3];
  uint32_t worker_id;
  uint32_t reserved;

  void* local_scratch;
  uint64_t local_scratch_bytes;
} HefraCpuWorkgroupState;

// Returns zero for success, otherwise a HefraStatusCode value.
typedef int32_t (*HefraCpuKernelFn)(
    const HefraCpuDispatchState* dispatch_state,
    const HefraCpuWorkgroupState* workgroup_state);

typedef struct HefraCpuKernelMeta {
  const char* entry_name;
  HefraCpuKernelFn fn;
  uint32_t binding_count;
  uint32_t constant_count;
  const uint8_t* binding_access;     // binding_count HefraBindingAccess values
  const uint8_t* binding_format;     // binding_count HefraBindingFormat values
  const uint32_t* binding_min_align; // binding_count alignments in bytes
  uint32_t expected_block_dim[3];
  uint32_t local_scratch_bytes;
  uint32_t local_scratch_align;
  uint32_t in_place_pair_count;
  const uint16_t (*in_place_pairs)[2]; // (ro, rw) pairs; only identical spans may alias
} HefraCpuKernelMeta;

typedef struct HefraCpuExportTable {
  uint32_t abi_version;
  uint32_t struct_size;
  uint64_t target_triple_hash;
  uint32_t kernel_count;
  uint32_t reserved;
  const HefraCpuKernelMeta* kernels;
} HefraCpuExportTable;

// Resolve the query symbol in the DSO's handle, not in global symbol scope.
typedef const HefraCpuExportTable* (*HefraCpuQueryLibraryFn)(void);
#define HEFRA_CPU_DSO_QUERY_SYMBOL "hefra_cpu_executable_query_v1"

typedef struct HefraCudaKernelMeta {
  uint32_t abi_version;
  uint32_t struct_size;
  const char* entry_name;
  uint32_t target_sm;            // Exact SM for an AOT CUBIN; not a minimum
  uint32_t target_feature_flags; // Exact target feature bits
  uint32_t binding_count;
  uint32_t constant_count;
  const uint8_t* binding_access;
  const uint8_t* binding_format;
  const uint32_t* binding_min_align;
  uint32_t fixed_block_dim[3];
  uint32_t max_dynamic_shared_bytes;
  uint32_t in_place_pair_count;
  const uint16_t (*in_place_pairs)[2]; // (ro, rw) pairs; only identical spans may alias
} HefraCudaKernelMeta;

#ifdef __cplusplus
} // extern "C"
#define HEFRA_DISPATCH_ASSERT static_assert
#else
#define HEFRA_DISPATCH_ASSERT _Static_assert
#endif

#define HEFRA_DISPATCH_FIELD(type, field, offset) \
  HEFRA_DISPATCH_ASSERT(offsetof(type, field) == (offset), #type "." #field)

HEFRA_DISPATCH_ASSERT(HEFRA_DISPATCH_ABI_VERSION == 1u, "dispatch ABI version");
HEFRA_DISPATCH_ASSERT(sizeof(void*) == 8, "64-bit pointers required");
HEFRA_DISPATCH_ASSERT(sizeof(HefraBindingAccess) == 4, "binding access ABI");
HEFRA_DISPATCH_ASSERT(sizeof(HefraBindingFormat) == 4, "binding format ABI");

HEFRA_DISPATCH_ASSERT(sizeof(HefraCpuDispatchState) == 64, "HefraCpuDispatchState size");
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, abi_version, 0);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, struct_size, 4);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, workgroup_count, 8);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, workgroup_size, 20);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, binding_count, 32);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, constant_count, 36);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, binding_ptrs, 40);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, binding_lengths, 48);
HEFRA_DISPATCH_FIELD(HefraCpuDispatchState, constants, 56);

HEFRA_DISPATCH_ASSERT(sizeof(HefraCpuWorkgroupState) == 40, "HefraCpuWorkgroupState size");
HEFRA_DISPATCH_FIELD(HefraCpuWorkgroupState, struct_size, 0);
HEFRA_DISPATCH_FIELD(HefraCpuWorkgroupState, workgroup_id, 4);
HEFRA_DISPATCH_FIELD(HefraCpuWorkgroupState, worker_id, 16);
HEFRA_DISPATCH_FIELD(HefraCpuWorkgroupState, reserved, 20);
HEFRA_DISPATCH_FIELD(HefraCpuWorkgroupState, local_scratch, 24);
HEFRA_DISPATCH_FIELD(HefraCpuWorkgroupState, local_scratch_bytes, 32);

HEFRA_DISPATCH_ASSERT(sizeof(HefraCpuKernelMeta) == 80, "HefraCpuKernelMeta size");
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, entry_name, 0);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, fn, 8);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, binding_count, 16);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, constant_count, 20);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, binding_access, 24);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, binding_format, 32);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, binding_min_align, 40);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, expected_block_dim, 48);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, local_scratch_bytes, 60);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, local_scratch_align, 64);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, in_place_pair_count, 68);
HEFRA_DISPATCH_FIELD(HefraCpuKernelMeta, in_place_pairs, 72);

HEFRA_DISPATCH_ASSERT(sizeof(HefraCpuExportTable) == 32, "HefraCpuExportTable size");
HEFRA_DISPATCH_FIELD(HefraCpuExportTable, abi_version, 0);
HEFRA_DISPATCH_FIELD(HefraCpuExportTable, struct_size, 4);
HEFRA_DISPATCH_FIELD(HefraCpuExportTable, target_triple_hash, 8);
HEFRA_DISPATCH_FIELD(HefraCpuExportTable, kernel_count, 16);
HEFRA_DISPATCH_FIELD(HefraCpuExportTable, reserved, 20);
HEFRA_DISPATCH_FIELD(HefraCpuExportTable, kernels, 24);

HEFRA_DISPATCH_ASSERT(sizeof(HefraCudaKernelMeta) == 88, "HefraCudaKernelMeta size");
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, abi_version, 0);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, struct_size, 4);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, entry_name, 8);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, target_sm, 16);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, target_feature_flags, 20);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, binding_count, 24);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, constant_count, 28);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, binding_access, 32);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, binding_format, 40);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, binding_min_align, 48);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, fixed_block_dim, 56);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, max_dynamic_shared_bytes, 68);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, in_place_pair_count, 72);
HEFRA_DISPATCH_FIELD(HefraCudaKernelMeta, in_place_pairs, 80);

#undef HEFRA_DISPATCH_FIELD
#undef HEFRA_DISPATCH_ASSERT

#endif // HEFRA_DISPATCH_ABI_H
