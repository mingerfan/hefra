#ifndef HEFRA_RT_RUNTIME_H
#define HEFRA_RT_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error Hefra ABI v1 requires little-endian storage
#endif
#ifdef __cplusplus
#define HEFRA_STATIC_ASSERT static_assert
#define HEFRA_RT_NOEXCEPT noexcept
#else
#define HEFRA_STATIC_ASSERT _Static_assert
#define HEFRA_RT_NOEXCEPT
#endif
/* Use the identical SDK declarations if building a host extension. The
 * standalone runtime needs neither an SDK checkout nor a compiler install. */
#if defined(__has_include)
#if __has_include("hefra/DispatchABI.h")
#include "hefra/DispatchABI.h"
#endif
#if __has_include("hefra/ExtFunc.h")
#include "hefra/ExtFunc.h"
#endif
#endif
#ifdef __cplusplus
extern "C" {
#endif
#ifndef HEFRA_DISPATCH_ABI_VERSION
#define HEFRA_DISPATCH_ABI_VERSION 1u
typedef enum HefraBindingAccess { HEFRA_BINDING_RO, HEFRA_BINDING_RW } HefraBindingAccess;
typedef enum HefraBindingFormat {HEFRA_FORMAT_RAW_BYTES, HEFRA_FORMAT_CANONICAL_U32_LE,
 HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_I64_LE, HEFRA_FORMAT_F64_LE, HEFRA_FORMAT_F32_LE} HefraBindingFormat;
typedef struct HefraCpuDispatchState {
 uint32_t abi_version,struct_size,workgroup_count[3],workgroup_size[3],binding_count,constant_count;
 void* const* binding_ptrs; const uint64_t *binding_lengths,*constants;
} HefraCpuDispatchState;
typedef struct HefraCpuWorkgroupState {
 uint32_t struct_size,workgroup_id[3],worker_id,reserved; void *local_scratch; uint64_t local_scratch_bytes;
} HefraCpuWorkgroupState;
typedef int32_t (*HefraCpuKernelFn)(const HefraCpuDispatchState*,const HefraCpuWorkgroupState*);
typedef struct HefraCpuKernelMeta {
 const char *entry_name; HefraCpuKernelFn fn; uint32_t binding_count,constant_count;
 const uint8_t *binding_access,*binding_format; const uint32_t *binding_min_align;
 uint32_t expected_block_dim[3],local_scratch_bytes,local_scratch_align,in_place_pair_count;
 const uint16_t (*in_place_pairs)[2];
} HefraCpuKernelMeta;
typedef struct HefraCpuExportTable {
 uint32_t abi_version,struct_size; uint64_t target_triple_hash; uint32_t kernel_count,reserved;
 const HefraCpuKernelMeta *kernels;
} HefraCpuExportTable;
typedef const HefraCpuExportTable *(*HefraCpuQueryLibraryFn)(void);
#define HEFRA_CPU_DSO_QUERY_SYMBOL "hefra_cpu_executable_query_v1"
typedef struct HefraCudaKernelMeta {
 uint32_t abi_version,struct_size; const char *entry_name;
 uint32_t target_sm,target_feature_flags,binding_count,constant_count;
 const uint8_t *binding_access,*binding_format; const uint32_t *binding_min_align;
 uint32_t fixed_block_dim[3],max_dynamic_shared_bytes,in_place_pair_count;
 const uint16_t (*in_place_pairs)[2];
} HefraCudaKernelMeta;
#endif
#ifndef HEFRA_HOST_CALL_ABI_VERSION
#define HEFRA_HOST_CALL_ABI_VERSION 1u
typedef enum HefraStatusCode {HEFRA_STATUS_OK, HEFRA_STATUS_INVALID_ARGUMENT, HEFRA_STATUS_OUT_OF_MEMORY,
 HEFRA_STATUS_NOT_FOUND, HEFRA_STATUS_DEVICE_ERROR, HEFRA_STATUS_VERIFICATION_FAILED,
 HEFRA_STATUS_UNSUPPORTED, HEFRA_STATUS_INTERNAL} HefraStatusCode;
typedef struct HefraStatus {HefraStatusCode code; char message[256];} HefraStatus;
typedef uint32_t HefraRefTypeId;
enum HefraBuiltinRefTypeId {HEFRA_REF_NULL, HEFRA_REF_DEVICE, HEFRA_REF_BUFFER,
 HEFRA_REF_EXECUTABLE, HEFRA_REF_COMMAND_BUFFER, HEFRA_REF_FENCE, HEFRA_REF_CHANNEL,
 HEFRA_REF_LIST, HEFRA_REF_HOST_VIEW};
typedef enum HefraHostDType {HEFRA_DTYPE_I64=1, HEFRA_DTYPE_U64, HEFRA_DTYPE_F64,
 HEFRA_DTYPE_I32, HEFRA_DTYPE_F32, HEFRA_DTYPE_U8, HEFRA_DTYPE_U32} HefraHostDType;
typedef struct HefraVmRef HefraVmRef;
typedef struct HefraRuntime HefraRuntime;
typedef struct HefraHostBufferView {
 uint32_t struct_size,dtype; void *data; uint64_t byte_length; uint32_t rank;
 uint8_t is_writable,reserved[3]; int64_t shape[8];
} HefraHostBufferView;
typedef struct HefraHostCallContext {
 uint32_t abi_version,struct_size; HefraRuntime *runtime;
 void (*ref_retain)(HefraVmRef*); void (*ref_release)(HefraVmRef*);
 HefraRefTypeId (*ref_type_of)(const HefraVmRef*);
 int32_t (*inspect_host_view)(const HefraVmRef*,HefraHostBufferView*);
 HefraVmRef *(*alloc_host_view)(HefraRuntime*,uint32_t,uint32_t,const int64_t*,HefraHostBufferView*);
} HefraHostCallContext;
typedef struct HefraHostCallArgs {
 const int64_t *i64_args; uint32_t num_i64_args; HefraVmRef *const *ref_args; uint32_t num_ref_args;
 int64_t *i64_rets; uint32_t num_i64_rets; HefraVmRef **ref_rets; uint32_t num_ref_rets;
} HefraHostCallArgs;
typedef void (*HefraHostFn)(const HefraHostCallContext*,const HefraHostCallArgs*,void*,HefraStatus*);
typedef struct HefraHostFnSignature {
 uint32_t num_i64_args,num_ref_args; const HefraRefTypeId *ref_arg_types;
 uint32_t num_i64_rets,num_ref_rets; const HefraRefTypeId *ref_ret_types;
} HefraHostFnSignature;
/* Standalone SDK mirror; see hefra/ExtFunc.h for the unary RNS host ABI. */
#define HEFRA_HOST_DSO_QUERY_SYMBOL "hefra_host_executable_query_v1"
typedef struct HefraHostExport {
 const char *entry_name; HefraHostFn fn; HefraHostFnSignature signature; uint32_t dtype,reserved;
} HefraHostExport;
typedef struct HefraHostExportTable {
 uint32_t abi_version,struct_size,export_count,reserved; const HefraHostExport *exports;
} HefraHostExportTable;
typedef const HefraHostExportTable *(*HefraHostQueryLibraryFn)(void);
const HefraHostExportTable *hefra_host_executable_query_v1(void);
#endif
#ifndef HEFRA_BUFFER_CALL_ABI_VERSION
/* V2 uses the same export table with version 2, reserved=0, U32/U64 dtype
 * and signature {0, 2, [LIST, LIST], 0, 0, NULL}. */
#define HEFRA_BUFFER_CALL_ABI_VERSION 2u
#define HEFRA_BUFFER_DSO_QUERY_SYMBOL "hefra_host_executable_query_v2"
const HefraHostExportTable *hefra_host_executable_query_v2(void);
#define HEFRA_BUFFER_CPU 1u
#define HEFRA_BUFFER_CUDA 2u
/* data already includes the offset. CPU address or CUDA device address in
 * the borrowed CUcontext; logical_rank is not a physical device ordinal.
 * For component c and local limb j, only ring_degree residues at byte offset
 * c*component_stride_bytes + j*limb_stride_bytes are valid, never padding.
 * limb_indices[j] indexes basis (call-local IDs) and moduli (arithmetic
 * moduli). Empty ranks have NULL buffer/data and zero limb_count/span_bytes. */
typedef struct HefraBufferShard {
 const HefraVmRef *buffer;
 void *data, *context;
 int32_t device_ordinal;
 uint32_t logical_rank, device_kind, is_writable, limb_count;
 const uint32_t *limb_indices;
 uint64_t span_bytes, component_stride_bytes, limb_stride_bytes;
} HefraBufferShard;
/* Check version and sizeof(HefraBufferCallContext) before casting base.
 * ref_args[0] (RO) and [1] (writable destination) are immutable List<Buffer>
 * in plan order, length rank_count. No integers/results. Only ref_type_of
 * and get_shard are provided. Pass this call's context and either list:
 * returns 1 even for empty ranks, 0 on invalid arguments. Never retain,
 * release or cache borrowed refs/pointers. The author handles transfers,
 * restores the calling thread's context and completes all borrowed-memory
 * work before returning, including on error. No exceptions across the ABI. */
typedef struct HefraBufferCallContext {
 HefraHostCallContext base;
 uint32_t ncomp, ring_degree, basis_count, dtype, rank_count;
 const uint64_t *basis; /* ordered Stage 1 prime IDs, not local positions */
 const uint64_t *moduli;
 int32_t (*get_shard)(const HefraHostCallContext*, const HefraVmRef *list,
                      uint32_t rank_index, HefraBufferShard *out);
} HefraBufferCallContext;
/* Copies the user import name; code and user_data must outlive calls. Same
 * name/fn/dtype keeps first user_data. Returns NULL or static error text.
 * No implicit authorization or direct VM access. */
const char *hefra_register_buffer_fn(const char *name, HefraHostFn fn, uint32_t dtype,
                                     void *user_data) HEFRA_RT_NOEXCEPT;
#endif
#ifndef HEFRA_BUFFER_CALL_ABI_VERSION_V3
/* V3 has the same table and two-list signature as v2, with version 3. */
#define HEFRA_BUFFER_CALL_ABI_VERSION_V3 3u
#define HEFRA_BUFFER_DSO_QUERY_SYMBOL_V3 "hefra_host_executable_query_v3"
const HefraHostExportTable *hefra_host_executable_query_v3(void);
/* Ordered NTT-domain ports. ncomp=1 is PT, 2 or 3 is CT. scale_bits is the
 * positive finite binary64 pattern. limb_indices index this port's arrays. */
typedef struct HefraBufferPort {
 uint32_t ncomp, basis_count;
 uint64_t scale_bits;
 const uint64_t *basis, *moduli;
} HefraBufferPort;
/* Same access, lifetime and synchronization rules as v2. Check version 3
 * and sizeof(HefraBufferCallContextV3) before casting. Input and output
 * lists are port-major [port][rank] with 1..256 ports each. Empty ranks
 * are independent per port. params_size excludes the NUL terminator of
 * the borrowed canonical UTF-8 JSON string. */
typedef struct HefraBufferCallContextV3 {
 HefraHostCallContext base;
 uint32_t ring_degree, dtype, rank_count, input_count, output_count, params_size;
 const HefraBufferPort *inputs, *outputs;
 const char *params;
 int32_t (*get_shard)(const HefraHostCallContext*, const HefraVmRef *list,
                      uint32_t port_index, uint32_t rank_index, HefraBufferShard *out);
} HefraBufferCallContextV3;
/* Same namespace as v2, but the registration must match the site's version. */
const char *hefra_register_buffer_fn_v3(const char *name, HefraHostFn fn, uint32_t dtype,
                                        void *user_data) HEFRA_RT_NOEXCEPT;
#endif
#undef HEFRA_RT_NOEXCEPT
#define HEFRA_LAYOUT(T,N,F,O) HEFRA_STATIC_ASSERT(sizeof(T)==(N) && offsetof(T,F)==(O),#T " layout")
HEFRA_STATIC_ASSERT(sizeof(void*)==8,"64-bit pointers required");
HEFRA_LAYOUT(HefraCpuDispatchState,64,binding_ptrs,40);
HEFRA_LAYOUT(HefraCpuWorkgroupState,40,local_scratch,24);
HEFRA_LAYOUT(HefraCpuKernelMeta,80,in_place_pairs,72);
HEFRA_LAYOUT(HefraCudaKernelMeta,88,in_place_pairs,80);
HEFRA_LAYOUT(HefraCpuExportTable,32,kernels,24);
HEFRA_LAYOUT(HefraStatus,260,message,4);
HEFRA_LAYOUT(HefraHostBufferView,96,shape,32);
HEFRA_LAYOUT(HefraHostCallArgs,64,num_ref_rets,56);
HEFRA_LAYOUT(HefraHostCallContext,56,alloc_host_view,48);
HEFRA_LAYOUT(HefraHostFnSignature,32,ref_ret_types,24);
HEFRA_LAYOUT(HefraHostExport,56,dtype,48);
HEFRA_LAYOUT(HefraHostExportTable,24,exports,16);
HEFRA_STATIC_ASSERT(HEFRA_BUFFER_CALL_ABI_VERSION==2u,"buffer call ABI version");
HEFRA_LAYOUT(HefraBufferShard,80,limb_indices,48);
HEFRA_LAYOUT(HefraBufferShard,80,limb_stride_bytes,72);
HEFRA_LAYOUT(HefraBufferCallContext,104,base,0);
HEFRA_LAYOUT(HefraBufferCallContext,104,get_shard,96);
HEFRA_STATIC_ASSERT(HEFRA_BUFFER_CALL_ABI_VERSION_V3==3u,"multiport buffer call ABI version");
HEFRA_LAYOUT(HefraBufferPort,32,scale_bits,8);
HEFRA_LAYOUT(HefraBufferPort,32,basis,16);
HEFRA_LAYOUT(HefraBufferPort,32,moduli,24);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,base,0);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,ring_degree,56);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,params_size,76);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,inputs,80);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,outputs,88);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,params,96);
HEFRA_LAYOUT(HefraBufferCallContextV3,112,get_shard,104);
/* Standalone session API, version 1 (distinct from both extension ABIs).
 * Inputs, including bundle bytes, must be immutable during open. Native code
 * and host callbacks are TRUSTED, never sandboxed. No path comes from a bundle.
 * Options may be NULL: CPU interpreter, no imports, features or sidecars. */
#define HEFRA_RUNTIME_ABI_VERSION 1u
#define HEFRA_SESSION_FENCE_SLOTS 512u
#define HEFRA_RESOURCE_PERSISTENT UINT32_C(0xFFFFFFFF)
#define HEFRA_SITE_FLAG_INIT_ONLY (UINT32_C(1) << 0)
#define HEFRA_SITE_FLAG_STATIC_CONSTANTS (UINT32_C(1) << 1)
typedef struct HefraSession HefraSession;
typedef struct HefraSessionBinding {
  uint32_t resource, format; /* 0 arena, 1 workspace, 2+i parameter slot i; HDS1 v2+ also permits PERSISTENT */
  /* Checked span must cover min_bytes + bytes_per_constant * constants[index]. */
  uint64_t offset, length, min_bytes, bytes_per_constant;
  uint32_t constant_index, reserved;
} HefraSessionBinding;
typedef struct HefraSessionKernel {
  uint32_t grid[3], block[3], shared_bytes, queue, constant_count, binding_count;
  const HefraSessionBinding *bindings;
} HefraSessionKernel;
typedef struct HefraSessionExecutable {
  uint32_t exec_meta_id, kernel_count;
  const HefraSessionKernel *kernels; /* native ordinal order */
  /* Image-less EXEC_META requires a trusted static CPU table whose code lives
   * through destroy. Otherwise CPU uses the exact bundled ELF; CUDA requires
   * a bundled CUBIN and kernel_count CUDA meta records in native order. */
  const HefraCpuExportTable *cpu_table;
  const HefraCudaKernelMeta *cuda_meta;
} HefraSessionExecutable;
typedef struct HefraSessionMount {
  const char *immutable_path; /* same immutable inode contract as ParamStore */
  uint32_t manifest_entry, binding_format;
} HefraSessionMount;
/* Optional trusted memory sidecar. mount_index is the plan's PARAM_INDEX
 * ordinal, NOT manifest_entry or a physical GPU slot. For this mount set
 * immutable_path=NULL; the trusted catalog and format are still required.
 * data identifies the complete, immutable source, not the projected spans.
 * On CUDA it must be a portable cuMemHostAlloc range accessible on all ranks.
 * The caller attests the whole range and payload; open does not hash it.
 * Keep an independent reference throughout open. Each retain(owner) acquires
 * one extra lease, paired with release(owner) after the last use (including
 * failed candidates and outstanding DMA). Unconfirmed DMA can quarantine a
 * lease indefinitely. Both callbacks must be thread-safe, nonblocking,
 * nonthrowing and never reenter Hefra. Keep their code alive until release. */
typedef struct HefraPinnedMount {
  uint32_t plan_id, mount_index;
  const void *data;
  uint64_t byte_length;
  void *owner;
  void (*retain)(void *);
  void (*release)(void *);
} HefraPinnedMount;
/* All zero: force the original shared Plan ring. Otherwise an explicit
 * CUDA host-memory override, partitioned by domain ordinal. read_threads
 * is shared by all ranks; zero keeps synchronous VM reads. */
typedef struct HefraStagingOptions {
  uint64_t chunk_bytes;
  uint32_t chunks_per_rank, read_threads;
} HefraStagingOptions;
typedef struct HefraPlanDeployment {
  uint32_t plan_id, exec_count;
  const HefraSessionExecutable *executables;
  uint64_t cpu_target_hash; /* deployment-probed CPU triple/ISA fingerprint */
  uint8_t cuda_uuid[16];    /* legacy single CUDA device only; zero for explicit domains */
  /* Independently trusted manifest: HFR0 containing PARAM_INDEX manifest_id.
   * Mounts correspond to selected plan requirements in PARAM_INDEX order. */
  const uint8_t *manifest_bytes;
  size_t manifest_size;
  uint32_t manifest_id, mount_count;
  const HefraSessionMount *mounts;
} HefraPlanDeployment;
/* Optional trusted P01 sidecar, in PLAN_META logical_ranks order. CUDA UUIDs
 * identify distinct visible devices; CPU simulation uses distinct synthetic
 * 16-byte UUIDs and never claims hardware transfers. No ordinal fallback.
 * The legacy deployment's executable contracts are instantiated per rank. */
typedef struct HefraSessionRank {
  uint32_t logical_rank;
  uint8_t uuid[16];
} HefraSessionRank;
typedef struct HefraCollectiveOperand {
  uint32_t send_resource, recv_resource; /* local to this rank, as for bindings */
  uint64_t send_offset, recv_offset;
} HefraCollectiveOperand;
typedef struct HefraSessionCollective {
  uint32_t op, root, limbs, operand_count; /* op: HefraCollectiveOp; root: domain ordinal */
  uint64_t coeffs;
  const uint64_t *moduli; /* ordered [limbs], reduce only; trusted verified prime basis */
  const HefraCollectiveOperand *operands; /* one per rank; non-root broadcast sends ignored */
} HefraSessionCollective;
typedef struct HefraDomainDeployment {
  uint32_t plan_id, rank_count;
  const HefraSessionRank *ranks;
  /* With embedded PLAN_META.collective_table_id these MUST be 0 and NULL. */
  uint32_t collective_count, reserved;
  const HefraSessionCollective *collectives;
} HefraDomainDeployment;
typedef struct HefraSessionOptions {
  uint32_t abi_version, struct_size;
  uint64_t enabled_features;
  uint32_t force_plan_id, allow_count; /* 0 = try candidates in index order */
  const char *const *allowlist;        /* includes builtins; empty grants nothing */
  /* Independently trusted digest of the ENTIRE approved bundle (32 raw
   * bytes), mandatory with sidecars OR when loading an embedded HCL1/HDS1
   * executable or a bundled host DSO. dlopen may run native code during open, even if no dispatch
   * is invoked. Do not derive this approval from untrusted input. */
  const uint8_t *bundle_sha256;
  uint32_t deployment_count, reserved;
  /* Single-device CPU plans supply all their embedded launch/binding contracts
   * via EXEC_META.cpu_launch_id or PLAN_META.dispatch_table_id (bundle.h).
   * Use deployment_count=0 and deployments=NULL if no mounts are needed. The trusted
   * digest, import allowlist and enabled_features still come from the caller.
   * A mounts-only deployment may bind parameters but must not override an
   * embedded schedule. A single-device CUDA schedule requires its cuda_uuid
   * here; explicit domains use only ranks[].uuid. Legacy EXEC_META still
   * needs its original sidecars. */
  const HefraPlanDeployment *deployments;
  /* Optional tail. The original 56-byte options record is also accepted.
   * Domains, like ALL deployments (even without executables/mounts), must
   * be bound by bundle_sha256. A domain can stand alone for a VM-only plan. */
  uint32_t domain_count, reserved2;
  const HefraDomainDeployment *domains;
} HefraSessionOptions;
/* Snapshot taken under the admission lock. Counts include initializer work.
 * Arena/workspace/slot bytes and live allocations sum all ranks. staging_bytes
 * covers all parameter rings, not private channel/provider memory.
 * Submissions are accepted dispatches, not necessarily successful kernels. */
typedef struct HefraSessionStats {
  uint32_t plan_id, candidates_tried, device_kind, quarantined;
  uint64_t invocations_completed, arena_bytes, workspace_bytes, slot_bytes, staging_bytes, file_bytes_read,
      live_allocations, free_events, dispatch_submissions, parameter_loads;
} HefraSessionStats;
/* Single atomic inspection including the v1 counters. Wall time is the sum
 * of steady-clock ns for admitted invokes (including failed VM work and the
 * completion drain; excludes gate contention and open). H2D/D2H are actual
 * CUDA bytes only: host I/O, submitted parameter copies, and successful P01
 * groups and transfers. Collective counters include point-to-point transfers
 * and count copied bytes plus requested remote operand bytes for fused P2P
 * reduce-scatter, not bus transactions. CPU simulation never reports PCIe or VRAM usage.
 * VRAM is requested CUDA HAL root bytes (arena + workspace + persistent + parameter slots),
 * not driver free-memory deltas, allocator padding, images, channel-private
 * scratch, pinned host staging or context overhead. Fixed reservations stay
 * live until close. File load and startup validation reads are separate. */
typedef struct HefraSessionInspection {
  HefraSessionStats stats;
  uint64_t invocation_wall_ns, h2d_bytes, d2h_bytes, validation_bytes_read;
  uint64_t reserved_vram_bytes, current_vram_bytes;
  uint64_t collective_cpu_copy_bytes, collective_local_d2d_bytes, collective_p2p_bytes,
      collective_d2h_bytes, collective_h2d_bytes;
  uint32_t rank_count, transport; /* HefraPlanTransport, zero for legacy */
} HefraSessionInspection;
HEFRA_LAYOUT(HefraSessionBinding, 48, constant_index, 40);
HEFRA_LAYOUT(HefraSessionKernel, 48, bindings, 40);
HEFRA_LAYOUT(HefraSessionExecutable, 32, cuda_meta, 24);
HEFRA_LAYOUT(HefraSessionMount, 16, manifest_entry, 8);
HEFRA_LAYOUT(HefraPinnedMount, 48, release, 40);
HEFRA_LAYOUT(HefraStagingOptions, 16, read_threads, 12);
HEFRA_LAYOUT(HefraPlanDeployment, 72, mounts, 64);
HEFRA_LAYOUT(HefraSessionRank, 20, uuid, 4);
HEFRA_LAYOUT(HefraCollectiveOperand, 24, recv_offset, 16);
HEFRA_LAYOUT(HefraSessionCollective, 40, operands, 32);
HEFRA_LAYOUT(HefraDomainDeployment, 32, collectives, 24);
HEFRA_LAYOUT(HefraSessionOptions, 72, domain_count, 56);
HEFRA_LAYOUT(HefraSessionInspection, 192, rank_count, 184);
HEFRA_LAYOUT(HefraSessionStats, 96, parameter_loads, 88);
#undef HEFRA_LAYOUT
uint32_t hefra_runtime_abi_version(void);
HefraStatus hefra_session_open(const uint8_t *bytes, size_t size, const HefraSessionOptions *options,
                               HefraSession **out);
/* Same policy as hefra_session_open. Entries not listed in pinned use files.
 * The shared staging ring is omitted when all parameters are pinned. */
HefraStatus hefra_session_open_with_pinned(const uint8_t *bytes, size_t size, const HefraSessionOptions *options,
                                          const HefraPinnedMount *pinned, uint32_t pinned_count, HefraSession **out);
/* NULL staging (also the two opens above): adapt to the projected file
 * traffic of a static multi-GPU export. Other plans keep the shared ring.
 * Automatic pools may fall back on resource pressure. Explicit settings
 * are strict. Background reads require multi-rank CUDA submission workers. */
HefraStatus hefra_session_open_with_staging(const uint8_t *bytes, size_t size, const HefraSessionOptions *options,
                                           const HefraPinnedMount *pinned, uint32_t pinned_count,
                                           const HefraStagingOptions *staging, HefraSession **out);
/* Synchronous single-flight execution. Results commit only after hardware
 * drain. Errors quarantine the session. See vm.h for ref ownership. Builtins:
 * hal.dispatch.<exec_meta_id>.<kernel ordinal>(i64 constants...) dispatches
 * prelinked spans/geometry; param.load(i64 entry) loads its reserved slot;
 * hal.fill(resource, offset, length, pattern); hal.read_i64(resource,offset)
 * returns a little-endian word. hal.upload(resource,offset; view) copies in;
 * hal.download_like(resource,offset; template_view) returns a fresh view of
 * that dtype/shape. Byte copies are bounded and host I/O is synchronous.
 * hal.copy(src,src_off,dst,dst_off,bytes) copies between same-rank roots.
 * With explicit logical_ranks, EACH of the above names (including dispatch
 * and param.load) instead carries the suffix .rank.<logical_rank_id>.
 * Without HCG1, hal.collective.<sidecar ordinal>() invokes a full-domain group
 * with the next session channel sequence. No partial-rank or in-place calls.
 * HDS1 instead uses hal.dispatch(site_id), hal.dispatch_c1..c4(site_id,c...),
 * and hal.dispatch_range(start_site,count) for a contiguous run of sites with
 * no dynamic constants. HDS1 v2+ init_only sites are callable only in the initializer.
 * param.load_slot(entry,slot) selects the physical parameter slot explicitly.
 * These imports require explicit allowlist grants.
 * The above share a legacy implicit ordering chain. Session-level async
 * dispatch, ranked transfers, async parameter loads and communication imports
 * instead take i64 indices into HEFRA_SESSION_FENCE_SLOTS per session
 * (0=empty/discard, 1..511 reusable across all ranks and queues).
 * hal.collective_async(index,wait,signal) and hal.transfer_async(index,wait,signal)
 * require different grants and index the same HCG1 record sequence. Only
 * collectives advance the channel sequence. Transfer waits must cover both
 * endpoints; its one destination signal protects both the read and the write.
 * hal.copy_rank remains local to a single rank.
 * param.load_slot_async(rank,entry,slot,wait,signal) uses the copy queue (1
 * when available, else 0); param.load_slot_async_on(rank,entry,slot,queue,wait,signal)
 * uses the specified rank-local queue (0 <= queue < plan.resources.queue_count).
 * hal.download_results(wait) materializes the ordered, complete ciphertexts
 * in resources.output_spans as independent HOST_VIEWs. One rank owns each
 * complete result. No output is published unless all transfers succeed.
 * See the runtime spec for signatures and range grouping semantics.
 * VM never receives a pointer/ref to private arena/slot storage. */
HefraStatus hefra_session_invoke(HefraSession *, uint32_t export_ordinal, const HefraHostCallArgs *);
/* Remains inspectable after close (until destroy): cumulative counters and
 * reservation sizes are retained, live_allocations is sampled after teardown. */
HefraStatus hefra_session_inspect(HefraSession *, HefraSessionStats *out);
HefraStatus hefra_session_inspect_full(HefraSession *, HefraSessionInspection *out);
/* Effective inference configuration chosen at open, retained after close.
 * All zero denotes the shared Plan ring or no staging (stats.staging_bytes=0).
 * stats.staging_bytes always reports the actual host reservation. */
HefraStatus hefra_session_inspect_staging(HefraSession *, HefraStagingOptions *out);
/* Cumulative nanoseconds. End-to-end is invocation_wall_ns. Execution excludes
 * terminal host downloads only, after readiness (including gathers) is observed.
 * Separate API preserves the v1 inspection layout. Also valid after close. */
HefraStatus hefra_session_inspect_timing(HefraSession *, uint64_t *execution_ns, uint64_t *end_to_end_ns);
/* Close may race with invoke; rejects new calls, waits for admission holder,
 * drains and disposes resources. Idempotent. Destroy must not race with any
 * caller. Callbacks must not reenter their session or close/destroy it. */
HefraStatus hefra_session_close(HefraSession *);
void hefra_session_destroy(HefraSession *);
#ifdef __cplusplus
} // extern "C"
#endif
#endif
