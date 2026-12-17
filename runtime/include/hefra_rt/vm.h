#ifndef HEFRA_RT_VM_H
#define HEFRA_RT_VM_H

#include "runtime.h"

#ifdef __cplusplus
#include <atomic>
// Internal HAL object header, not part of the extension ABI. Derive from this
// header (or embed as the first member); destroy must dispose of the full object
// and must not throw. Construction gives one strong reference.
struct HefraVmRef {
  using Destroy = void (*)(HefraVmRef*) noexcept;
  const HefraRefTypeId type_id;
  const Destroy destroy;
  std::atomic<int32_t> ref_count{1};
  HefraVmRef(HefraRefTypeId, Destroy) noexcept;
  ~HefraVmRef();
};
using HefraVmRefBase = HefraVmRef;
#define HEFRA_VM_NOEXCEPT noexcept
extern "C" {
#else
#define HEFRA_VM_NOEXCEPT
#endif

const char* hefra_register_host_fn(const char* name, HefraHostFn fn,
                                   const HefraHostFnSignature* signature,
                                   void* user_data) HEFRA_VM_NOEXCEPT;
/* Shared lookup ABI used by host extensions; does not grant VM import access. */
const char* hefra_lookup_host_fn(const char* name, const HefraHostFnSignature* expected,
                                 HefraHostFn* fn, void** user_data) HEFRA_VM_NOEXCEPT;
void hefra_vm_ref_retain(HefraVmRef*);
void hefra_vm_ref_release(HefraVmRef*);
HefraRefTypeId hefra_vm_ref_type_of(const HefraVmRef*);
uint64_t hefra_vm_live_refs(void); // object count, not sum of strong counts
HefraVmRef* hefra_vm_alloc_host_view(uint32_t dtype, uint32_t rank, const int64_t* shape,
                                     HefraHostBufferView* out);
int32_t hefra_vm_inspect_host_view(const HefraVmRef*, HefraHostBufferView* out);

typedef struct HefraVmModule HefraVmModule;
/* Standalone VM section loader. The allowlist comes from the trusted caller,
 * NOT the bundle. An empty allowlist grants no imports. Loading links every
 * import, verifies every function and runs the optional initializer. No input
 * storage is borrowed after load. On failure *out is NULL. Calls to execute on
 * a module are serialized; callbacks must not re-enter it. Caller synchronizes
 * destroy with all users. The registry keeps the first user_data on idempotent
 * registration; registered native code and user_data must outlive all calls.
 */
HefraStatus hefra_vm_load(const uint8_t* code, size_t code_size, const uint8_t* imports,
                          size_t imports_size, const uint8_t* rodata, size_t rodata_size,
                          const char* const* allowlist, size_t allow_count, HefraVmModule** out);
/* args describes borrowed inputs and caller-owned output arrays for this
 * ordinal. Ref output slots must start NULL. On success each receives +1;
 * on failure neither output array is changed. No host call ABI exceptions. */
HefraStatus hefra_vm_execute(HefraVmModule*, uint32_t ordinal, const HefraHostCallArgs* args);
void hefra_vm_destroy(HefraVmModule*);

/* Version 1 section encoding. All fields packed, little endian. A field is u8
 * unless marked otherwise. No padding, implicit alignment, or trailing data.
 * RODATA: zero or more little endian u64 words (addressed by word index).
 * IMPORTS: empty, or "HIM1", count, then count entries in ordinal order:
 *   name_bytes, name[name_bytes] (ASCII alnum/underscore/dot; no NUL), sig,
 *   for each HOST_VIEW in arg then result order: dtype, rank, i64 shape[rank].
 * sig: n_iarg,n_rarg,n_iret,n_rret,ref_arg_type[n_rarg],ref_ret_type[n_rret].
 * Types are non-NULL builtin ref IDs. Only hal.* and param.* may take/return
 * non-view refs; user functions are synchronous, inputs inspected read-only,
 * results must be distinct writable views newly allocated by this call. The
 * native callee must honor borrowed/+1 ownership, read-only and lifetime rules.
 * A Session's v2 buffer import is a scalar adapter (site, wait, signal) -> ();
 * the actual callback's borrowed List<Buffer> refs never enter VM registers.
 * VM_CODE: "HVM1", n_funcs, initializer ordinal (255=none), n_iglobal,
 * n_rglobal, ref_global_type[n_rglobal], then n_funcs declarations:
 *   exported (0/1), n_iregs, n_rregs, sig, ref_reg_type[n_rregs], u32 body_bytes.
 * Then all instruction bodies concatenated in declaration order. At entry only
 * the first n_iarg/n_rarg slots are defined. Globals start at 0/NULL. An
 * initializer must be private with empty signature. CALL only targets higher
 * ordinals, never the initializer. Exports are addressed by ordinal.
 *
 * Instruction operands below (I,R denote indices into separate register banks).
 * CALL lists contain register indices, lengths inferred from signature, order
 * i64 sources, ref sources, i64 destinations, ref destinations. RETURN lists
 * result sources (i64 then ref). Branch edge = u32 target (byte offset from
 * start of body), n_i,n_r, (dst,src)[n_i] then (dst,src)[n_r]; these are
 * parallel assignments. Destinations must be distinct within each bank.
 * BR/COND_BR edges must go forward; REPEAT is the sole loop backedge. It
 * takes its edge exactly 'limit' times per visit sequence, then resets and
 * falls through. Every instruction must be reachable without taking a backedge.
 * Only i64 (public, not ciphertext) controls COND_BR.
 *
 * Bounds: 64 MiB per section, 32 functions, 64 regs/globals per bank, 64
 * imports, 64 args/results per bank, 262144 instructions/module, repeat limit
 * 1..1024. A shared invocation budget of 2097152 instructions (including calls)
 * and 64 MiB of cumulative list/view payload allocation traps on exhaustion.
 * Shapes: rank 0..8, nonnegative extents, max 64 MiB/view. No nested lists.
 */
typedef enum HefraVmOpcode {
  HEFRA_VM_CONST = 1, // Idst, i64 literal
  HEFRA_VM_ADD,       // Idst, Ia, Ib; add/sub/mul wrap modulo 2^64
  HEFRA_VM_SUB,
  HEFRA_VM_MUL,
  HEFRA_VM_DIV,         // signed; traps on zero and INT64_MIN/-1
  HEFRA_VM_CMP,         // Idst,Ia,Ib,predicate: 0=eq,1=ne,2=slt,3=sle,4=ult,5=ule
  HEFRA_VM_SELECT,      // Idst,Icond,Itrue,Ifalse
  HEFRA_VM_RETAIN,      // Rdst,Rsrc (copy)
  HEFRA_VM_RELEASE,     // R (sets to defined NULL)
  HEFRA_VM_IS_NULL,     // Idst,Rsrc
  HEFRA_VM_BR,          // edge
  HEFRA_VM_COND_BR,     // Icond,true_edge,false_edge
  HEFRA_VM_REPEAT,      // u16 limit,backward_or_self_edge
  HEFRA_VM_CALL,        // func ordinal,call lists
  HEFRA_VM_CALL_IMPORT, // import ordinal,call lists
  HEFRA_VM_RETURN,      // return lists
  HEFRA_VM_FAIL,        // non-OK status code (1..7)
  HEFRA_VM_LIST_ALLOC,  // Rdst,Isize,element ref type (not LIST); initially NULL
  HEFRA_VM_LIST_GET,    // Rdst,Rlist,Iindex; element type checked dynamically
  HEFRA_VM_LIST_SET,    // Rlist,Iindex,Rsrc
  HEFRA_VM_RODATA,      // Idst,u32 word index
  HEFRA_VM_ILOAD,       // Idst,i64 global index
  HEFRA_VM_ISTORE,      // i64 global index,Isrc
  HEFRA_VM_RLOAD,       // Rdst,ref global index
  HEFRA_VM_RSTORE       // ref global index,Rsrc
} HefraVmOpcode;

#ifdef __cplusplus
} // extern "C"
#include <functional>
namespace hefra::rt {
/* Session-local bindings. Never stored in the global registry. Builtins are
 * reserved to hal. and param.; rns_dtype marks a REQUIRED non-builtin import
 * from an embedded host image (unary identical rank-3 RNS views). As for a
 * registered user function, the VM enforces borrowed inputs / fresh outputs.
 * buffer_call instead marks a REQUIRED user-named Session adapter with three
 * i64 inputs, no refs or outputs and rns_dtype=0. Both require allowlisting.
 * Callee/user_data must outlive the verified module. */
struct VmBuiltin {
  const char *name;
  uint32_t inputs, outputs;
  HefraHostFn fn;
  void *user_data;
  uint32_t view_inputs = 0, view_outputs = 0;
  uint32_t rns_dtype = 0;
  bool buffer_call = false;
  // Optional link-time check for the static rank-one result spans of a plan.
  const uint64_t *view_output_bytes = nullptr;
  uint32_t view_output_dtype = 0;
};
// The four-argument form selects v2. NOT_FOUND means absent, not an ABI or dtype conflict.
HefraStatus lookup_buffer_fn(const char *name, uint32_t dtype, HefraHostFn &fn, void *&data);
HefraStatus lookup_buffer_fn(const char *name, uint32_t dtype, HefraHostFn &fn, void *&data, uint32_t version);
// The Session validates the HAL spans/metadata and synchronizes before this
// call. src and dst each contain rank_count borrowed descriptors in plan
// order. The VM supplies layout.base and get_shard for the callback only.
HefraStatus invoke_buffer_fn(HefraHostFn fn, void *data, const HefraBufferCallContext &layout,
                             const HefraBufferShard *src, const HefraBufferShard *dst);
// V3 has input_count * rank_count and output_count * rank_count descriptors,
// respectively, in port-major order. Empty shards retain their rank slots.
HefraStatus invoke_buffer_fn(HefraHostFn fn, void *data, const HefraBufferCallContextV3 &layout,
                             const HefraBufferShard *src, const HefraBufferShard *dst);
HefraStatus vm_prepare(const uint8_t *code, size_t code_size, const uint8_t *imports, size_t imports_size,
                       const uint8_t *rodata, size_t rodata_size, const char *const *allowlist,
                       size_t allow_count, const VmBuiltin *locals, size_t local_count, HefraVmModule **out);
// Query the linked imports, not the allowlist (which may grant unused names).
bool vm_uses_builtin(const HefraVmModule &, decltype(VmBuiltin::fn));
// Advisory open-time analysis only. Visit the linked builtins of one straight-line
// export, in order, with their constant integer operands. Never run VM code or
// inspect the initializer. On false the caller must discard any partial result.
using VmBuiltinVisitor = std::function<bool(HefraHostFn, void *, const uint64_t *)>;
bool vm_visit_static_builtins(const HefraVmModule &, const VmBuiltinVisitor &);
HefraStatus vm_initialize(HefraVmModule *module); // one-shot, including failure
} // namespace hefra::rt
#endif
#undef HEFRA_VM_NOEXCEPT
#endif
