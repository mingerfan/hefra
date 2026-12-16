#ifndef HEFRA_RT_BUNDLE_H
#define HEFRA_RT_BUNDLE_H

#include "hefra_rt/runtime.h"

#if defined(__has_include)
#if __has_include("hefra/BundleFormat.h")
#include "hefra/BundleFormat.h"
#endif
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* Internal persistence format, not an extension ABI. All integers on disk are
 * little endian. These declarations describe the two wire records; readers
 * must not assume the input pointer is aligned. Offsets are from file byte 0.
 * Header: HFR0, 1, 0, exact file length, TOC offset, entry count, flags=0,
 * SHA-256 of the exact concatenated TOC records (raw digest, not hex).
 * Sections have unique nonzero ids, power-of-two alignment (of offset, not
 * host pointer), flags=0, and SHA-256 over exactly length bytes. No section,
 * header or directory may overlap. The TOC is 8-byte aligned, with 1..65536
 * entries. Unassigned bytes between ranges must be zero; no trailing bytes.
 * IMPORTS and RODATA alone may be empty. Each metadata JSON is at most 16 MiB.
 * There is no external payload section: parameters live in a trusted ParamStore.
 */
#ifndef HEFRA_BUNDLE_FORMAT_H
#define HEFRA_BUNDLE_FORMAT_H
#define HEFRA_BUNDLE_MAGIC "HFR0"
#define HEFRA_BUNDLE_MAJOR_VERSION 1u
#define HEFRA_BUNDLE_MINOR_VERSION 0u
typedef enum HefraTocKind {
  HEFRA_TOC_PLAN_INDEX = 1,
  HEFRA_TOC_PLAN_META,
  HEFRA_TOC_VM_CODE,
  HEFRA_TOC_IMPORTS,
  HEFRA_TOC_RODATA,
  HEFRA_TOC_EXEC_META,
  HEFRA_TOC_CPU_ELF,
  HEFRA_TOC_CUDA_CUBIN,
  HEFRA_TOC_PARAM_INDEX,
  HEFRA_TOC_HOST_ELF
} HefraTocKind;
#define HEFRA_FEATURE_ROUTE_B_DUAL_PRIME (UINT64_C(1) << 0)
#define HEFRA_FEATURE_RATIONAL_RESCALE (UINT64_C(1) << 1)
#define HEFRA_FEATURE_OPAQUE_CALL_RESEARCH (UINT64_C(1) << 2)
typedef struct HefraBundleHeader {
  char magic[4];
  uint16_t major_version, minor_version;
  uint64_t file_bytes, toc_offset;
  uint32_t toc_count, flags;
  uint8_t toc_sha256[32];
} HefraBundleHeader;

typedef struct HefraTocEntry {
  uint32_t kind, id;
  uint64_t offset, length;
  uint32_t alignment, flags;
  uint8_t content_sha256[32];
} HefraTocEntry;
#endif

HEFRA_STATIC_ASSERT(sizeof(HefraBundleHeader) == 64 && offsetof(HefraBundleHeader, toc_sha256) == 32,
                    "invalid header layout");
HEFRA_STATIC_ASSERT(sizeof(HefraTocEntry) == 64 && offsetof(HefraTocEntry, content_sha256) == 32,
                    "invalid TOC layout");

typedef enum HefraSectionKind {
  HEFRA_SECTION_PLAN_INDEX = 1,
  HEFRA_SECTION_PLAN_META,
  HEFRA_SECTION_VM_CODE,
  HEFRA_SECTION_IMPORTS,
  HEFRA_SECTION_RODATA,
  HEFRA_SECTION_EXEC_META,
  HEFRA_SECTION_CPU_ELF,
  HEFRA_SECTION_CUDA_CUBIN,
  HEFRA_SECTION_PARAM_INDEX,
  HEFRA_SECTION_HOST_ELF
} HefraSectionKind;

#define HEFRA_FEATURE_RNS_OPAQUE_CALL HEFRA_FEATURE_OPAQUE_CALL_RESEARCH
#define HEFRA_FEATURES_SUPPORTED (HEFRA_FEATURE_ROUTE_B_DUAL_PRIME | HEFRA_FEATURE_OPAQUE_CALL_RESEARCH)

typedef struct HefraBundleSection {
  uint32_t kind, id, alignment;
  const uint8_t *data;
  size_t length;
} HefraBundleSection;

typedef struct HefraVerifiedBundle HefraVerifiedBundle;

/* Serialize pre-encoded sections, in caller order, into a new contiguous file
 * (TOC immediately after the header; alignment gaps zero filled). Both writer
 * and reader validate the same schema. Writer permits known feature bits;
 * reader permits only known bits explicitly enabled by its TRUSTED caller.
 * Outputs are NULL/0 on failure. Release successful output with hefra_bundle_free.
 */
HefraStatus hefra_bundle_serialize(const HefraBundleSection *sections, uint32_t count, uint8_t **out_bytes,
                                   size_t *out_size);
void hefra_bundle_free(void *bytes);

/* Verify the entire directory, every content hash and metadata/reference in
 * the supplied bytes. No I/O, code execution, VM verification or device/plan
 * selection. Section sets may be partial (this is NOT a ready Session).
 * On success the handle borrows bytes: caller MUST keep them alive and
 * immutable until the handle and all returned views are retired. On failure
 * *out is NULL. Integrity is not authenticity: trust the producer of code.
 */
HefraStatus hefra_bundle_verify(const uint8_t *bytes, size_t size, uint64_t enabled_features,
                                HefraVerifiedBundle **out);
void hefra_bundle_destroy(HefraVerifiedBundle *bundle);
uint32_t hefra_bundle_count(const HefraVerifiedBundle *bundle);
/* TOC ordinal in [0,count), or unique section id. Outputs zeroed on failure. */
HefraStatus hefra_bundle_at(const HefraVerifiedBundle *bundle, uint32_t ordinal, HefraBundleSection *out);
HefraStatus hefra_bundle_find(const HefraVerifiedBundle *bundle, uint32_t id, HefraBundleSection *out);
/* Parsed metadata for the session linker, keyed by section id (NOT by kind:
 * a fat bundle can have multiple plans/executables). Absent reference = 0.
 * exec_meta_ids is a borrowed host-order array valid until bundle destroy.
 * proven_safe is 1 only for PLAN_META with numerical_status "Proven Safe". */
enum HefraPlanDeviceKind { HEFRA_PLAN_CPU = 1, HEFRA_PLAN_CUDA = 2 };
typedef struct HefraPlanResources {
  uint32_t device_kind, target_sm, queue_count, event_capacity, arena_alignment, staging_chunks;
  uint64_t arena_bytes, workspace_bytes, staging_chunk_bytes;
} HefraPlanResources;
HEFRA_STATIC_ASSERT(sizeof(HefraPlanResources) == 48 && offsetof(HefraPlanResources, arena_bytes) == 24,
                    "invalid resource layout");
/* Separate view keeps the v1 metadata ABI usable by single-device clients. */
enum HefraPlanTransport { HEFRA_PLAN_TRANSPORT_NONE, HEFRA_PLAN_HOST_STAGED, HEFRA_PLAN_P2P };
typedef struct HefraPlanDomain {
  uint32_t transport, rank_count;
  const uint32_t *logical_ranks; /* borrowed in wire order; NULL for legacy rank 0 */
} HefraPlanDomain;
HefraStatus hefra_bundle_plan_domain(const HefraVerifiedBundle *, uint32_t plan_id, HefraPlanDomain *out);
typedef struct HefraBundleMetadata {
  uint32_t kind, residue_format; /* HefraSectionKind, HefraBindingFormat */
  uint64_t feature_bits;
  uint32_t proven_safe, imports_id, param_index_id, rodata_id, vm_code_id;
  uint32_t image_id, exec_meta_count;
  const uint32_t *exec_meta_ids;
  HefraPlanResources resources;
} HefraBundleMetadata;
HEFRA_STATIC_ASSERT(sizeof(HefraBundleSection) == 32 && offsetof(HefraBundleSection, data) == 16,
                    "invalid section view layout");
HEFRA_STATIC_ASSERT(sizeof(HefraBundleMetadata) == 104 && offsetof(HefraBundleMetadata, resources) == 56,
                    "invalid metadata layout");
HefraStatus hefra_bundle_metadata(const HefraVerifiedBundle *bundle, uint32_t id, HefraBundleMetadata *out);

/* HCL1: exact S0 CPU launch encoding referenced by EXEC_META.cpu_launch_id.
 * Packed bytes, no padding, all integers unsigned little-endian. Not a dump of
 * host structs. No pointer fields, alignment gaps or trailing bytes.
 * In order (Python struct format in parentheses):
 *   header (<4sIQ): "HCL1", kernel_count, cpu_target_hash
 *   repeat kernel_count times IN NATIVE EXPORT ORDINAL ORDER:
 *     kernel (<10I): grid_x,y,z, block_x,y,z, shared_bytes, queue,
 *                    constant_count, binding_count
 *     immediately followed by binding_count bindings in native operand order:
 *       binding (<IIQQQQII): resource, format, offset, length, min_bytes,
 *                            bytes_per_constant, constant_index, reserved
 *     entry_name: one byte length, then that many ASCII identifier bytes;
 *                 must match the queried CPU export at this ordinal
 * HCL1 <=16 MiB, 1..4096 kernels; nonzero grid/block dims (each product fits
 * u64), shared_bytes=0, queue < plan.queue_count, <=64 constants, <=4096
 * bindings/kernel. Resources are numbered as for HefraSessionBinding; formats
 * are HefraBindingFormat values 0..5. Canonical residues must match EXEC_META.
 * Offset and positive length are whole elements within the resource. At call
 * time length must cover min_bytes + bytes_per_constant * constants[index]
 * without overflow. If multiplier=0, index=0; else index < constant_count.
 * reserved=0. No ABI/schedule is inferred from import names or ELF symbols.
 *
 * cpu_target_hash must equal the native export table fingerprint AND the host
 * baseline below. Emit baseline Linux ELF64 PIC code only (no -march=native
 * or optional ISA extensions). Values are the first eight SHA-256 digest bytes,
 * interpreted as little-endian u64, of ASCII "<triple>\0compiler-default"
 * (one NUL, no terminator),
 * with triple x86_64-linux-gnu or aarch64-linux-gnu respectively. Native
 * code is trusted: this compatibility check is not an ELF sandbox.
 */
#define HEFRA_CPU_BASELINE_X86_64 UINT64_C(0xf5f1722889ca197a)
#define HEFRA_CPU_BASELINE_AARCH64 UINT64_C(0x23afebea58df38d8)
/* Borrowed host-order view (valid until bundle destroy), keyed by EXEC_META id.
 * NOT_FOUND for a legacy or absent contract; both outputs cleared on error. */
HefraStatus hefra_bundle_cpu_launch(const HefraVerifiedBundle *bundle, uint32_t exec_meta_id,
                                    HefraSessionExecutable *out, uint64_t *cpu_target_hash);
/* Binary SHA-256 digest; bytes may be NULL only if size==0. */
HefraStatus hefra_bundle_sha256(const uint8_t *bytes, size_t size, uint8_t out_digest[32]);

/* Version 1 control schema (PLAN/EXEC/PARAM JSON keys in ascending ASCII
 * order, no whitespace/BOM/escapes/trailing bytes/unknown keys). Strings are
 * UTF-8 restricted to the documented tokens. u32 fields are JSON unsigned
 * integers; u64 fields are decimal STRINGS. Use shortest decimal, no sign.
 * No path or URI is ever interpreted. File paths come only from deployment.
 *
 * Common required JSON keys: "version":1, "feature_bits":"0" (or a known
 * required-bit mask), "residue_format":"canonical_u32_le"|"canonical_u64_le".
 * Bits 0 (route B) and 2 (research opaque_call) require opt-in; rational rescaling is
 * not supported even with an all-ones enable mask. Unapproved research plans
 * must be Unknown (this schema carries no numerical approval record).
 *
 * PLAN_INDEX, if present, is a single packed array of distinct little-endian
 * u32 PLAN_META ids in candidate order (count = length/4, at least one).
 * PLAN_META adds required "numerical_status":"Unknown"|"Proven Safe" and
 * optional "collective_table_id":u32 (dedicated HCG1 RODATA; requires explicit
 * logical_ranks), "dispatch_table_id":u32 (dedicated HDS1 RODATA, see below),
 * "exec_meta_ids":[u32,...], "imports_id", "param_index_id", "rodata_id",
 * "vm_code_id" (u32, reference of the named kind). Example:
 * {"feature_bits":"0","numerical_status":"Unknown","residue_format":"canonical_u64_le","version":1}
 * Optional PLAN_META host_imports:[{entry:name,image_id:u32,import:name},...]
 * binds distinct non-builtin HIM1 imports (at most 64) to HOST_ELF query-table
 * entries for this session only. Empty array: preregistered callbacks only.
 * Requires OPAQUE_CALL_RESEARCH and Unknown status. Without host_buffer_sites
 * these are v1 HOST_VIEW calls on a single device. If present, host_buffer_sites
 * records v2/v3 sites in invocation order (1..8192); each import has one ABI.
 * A v2 site is {basis:[u64,...], degree:u32,
 * dst:u64, dst_padded:0|1, import:name, ncomp:u32, src:u64, src_padded:0|1,
 * version:2}. A v3 site is {degree:u32, import:name, inputs:[port,...],
 * outputs:[port,...], params:hex, version:3}. Each direction has 1..256 NTT
 * ports {basis:[u64,...], ncomp:1|2|3, offset:u64, padded:0|1, scale_bits:hex16}.
 * params is lowercase hex of canonical UTF-8 JSON (up to 65536 decoded bytes).
 * Repeated reads are legal; writable spans must not overlap any other port.
 * Basis moduli must be distinct, >2, 1 mod (2*degree), and below
 * 2^32 (u32) or 2^60 (u64). Offsets are bytes in each rank's arena 0. Rank
 * index r owns ordered basis positions r::rank_count. Padded components stride over
 * ceil(basis_count/rank_count) rows, others over the local row count.
 * No image or entry is inferred from an import name. HOST_ELF is not a CPU_ELF and
 * may never be referenced by EXEC_META. A host-only plan needs no HDS1.
 * Optional PLAN_META `resources` has required keys:
 * arena_alignment:u32, arena_bytes:u64, device_kind:"cpu"|"cuda", event_capacity:u32,
 * queue_count:u32, staging_chunk_bytes:u64, staging_chunks:u32, target_sm:u32,
 * workspace_bytes:u64. CPU SM=0; CUDA exact SM. Absent: CPU, 1 queue, 8 events,
 * alignment 64, no arena/workspace/staging. One additional typed root per PARAM_INDEX
 * entry by default; optional slot_bytes:[u64,...] selects reusable raw slots.
 * Optional persistent_bytes:u64 reserves a separate raw root (default 0).
 * Any nonempty index requires staging. Optional keys, BOTH
 * or neither: logical_ranks:[u32,...] (1..64 unique logical IDs in channel
 * order), transport:"p2p"|"host_staged". CPU permits only explicit host_staged
 * simulation, never a simulated peer probe. CUDA p2p leases only the directed
 * links used by HCG1 (all pairs for legacy collective sidecars). Arena, workspace,
 * queues and all typed slots are reserved on EACH rank; staging ring and event
 * capacity are shared by the whole plan. Without both keys: legacy single
 * device and no channel. No automatic transport selection or downgrade.
 * EXEC_META adds optional "image_id":u32 (CPU_ELF or CUDA_CUBIN). S0 CPU
 * EXEC_META may also add "cpu_launch_id":u32, referencing a RODATA section
 * dedicated to that EXEC_META's HCL1 records (see above). No other EXEC_META
 * or PLAN_META.rodata_id may name that RODATA. Multiple plans may still share
 * the same EXEC_META. image_id must refer to CPU_ELF. Example (keys sorted):
 * {"cpu_launch_id":10,"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1}
 * A CUDA EXEC_META can instead name a dedicated HCK1 RODATA via cuda_meta_id;
 * a CUDA HDS1 v2+ plan requires one for each referenced CUDA_CUBIN. CPU HDS1
 * uses only CPU_ELF executables, none with cpu_launch_id. For the unary
 * research CPU linker, bit 2 marks the author's EXEC_META (not ordinary
 * generated executables in the same Plan). Its used exports take a RO and a
 * distinct RW ciphertext of equal size, with no constants or local scratch.
 * In
 * the absence of either embedded contract, deployment supplies sidecars. Linked
 * metadata must agree with the plan's residue_format; a plan must declare
 * every required feature of its referenced metadata. Binary image, VM_CODE,
 * IMPORTS and RODATA other than HCL1/HDS1/HCK1/HCG1 are integrity-checked but opaque here.
 * PARAM_INDEX adds required "entries":array (can be empty). Each entry's
 * schema, in wire order (? = optional unless required by the scope below):
 *   byte_length:u64, content_id:hex64, context_id?:name, digit_ids?:ids,
 *   dtype?:name, encoder_convention?:name, evk_direction?:name, gadget?:name,
 *   keyset_id?:name, level?:u32, ordered_prime_ids?:ids, rank_spans?:[[span,...],...],
 *   residue_format?:format, scale_bits?:hex16, scope:name, shape?:[u64,...], slot_bytes:u64,
 *   slot_order?:name, spans?:[span,...]. span = {byte_length:u64,dst_byte_offset:u64,src_byte_offset:u64}.
 * Exactly one of spans or rank_spans. The latter is only for EVK with CUDA
 * physical slots: 2..64 lists in domain order, one per rank. Each fills a
 * compact prefix in order; empty means no load allowed. slot_bytes is the
 * largest prefix. Source identity/length always describe the complete key.
 * A name is 1..255 ASCII letters/digits/_/./- with no leading dot. ids is
 * an ordered array of distinct u32. Hex strings are fixed width, lowercase.
 * content_id is the SHA-256 of the externally supplied content, not a path;
 * the verifier never reads that content. An index may contain the same
 * (scope,content_id) with distinct typed descriptors (e.g. different scales).
 * Each complete decoded descriptor must be unique; slot_bytes, spans and rank_spans are
 * transfer details, not identity. scale_bits denotes a positive finite IEEE
 * binary64 bit pattern (including subnormals), never a rounded JSON value.
 * Spans must be nonempty, positive length, within both byte_length (source)
 * and slot_bytes (destination); destination spans must not overlap.
 * Span offsets/lengths, slot_bytes and byte_length are whole physical elements.
 * Scopes: raw has no extra required fields; if typed, dtype (f32_le/f64_le)
 * and nonempty shape must both be present and match byte_length. An untyped raw
 * binds RAW_BYTES. coeff binds I64_LE. coeff/pt/evk require context_id;
 * coeff/pt also require encoder_convention, slot_order and scale_bits; pt/evk
 * require level, nonempty ordered_prime_ids and the index's residue_format.
 * evk additionally requires keyset_id, nonempty digit_ids, gadget and
 * evk_direction. Optional absent fields are value-initialized in C++.
 * Example single raw entry:
 * {"byte_length":"4","content_id":"<64 lowercase hex
 * digits>","scope":"raw","slot_bytes":"4","spans":[{"byte_length":"4","dst_byte_offset":"0","src_byte_offset":"0"}]}
 */
#ifdef __cplusplus
} // extern "C"

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
namespace hefra::rt {
// Borrowed from PLAN_META for the lifetime of the verified bundle. Null for
// legacy plans, non-null (possibly empty) for explicit synchronous host plans.
struct HostImport {
  std::string_view symbol, entry;
  uint32_t image_id;
};
const std::vector<HostImport> *host_imports(const HefraVerifiedBundle &, uint32_t plan_id);
struct BufferCallPort {
  std::vector<uint64_t> basis; // native catalog uses the modulus itself as prime ID
  uint64_t offset, scale_bits;
  uint32_t ncomp, padded;
};
struct BufferCallSite {
  std::string_view symbol;
  std::vector<uint64_t> basis; // v2 shared basis and unary offsets
  uint64_t src, dst;
  uint32_t degree, ncomp, src_padded, dst_padded;
  uint32_t version;
  std::vector<BufferCallPort> inputs, outputs; // v3 independent port layouts
  std::string params;
};
const std::vector<BufferCallSite> &buffer_call_sites(const HefraVerifiedBundle &, uint32_t plan_id);

// Borrowed entry name; empty for legacy external deployments.
std::string_view cpu_entry_name(const HefraVerifiedBundle &, uint32_t exec_id, uint32_t ordinal);

/* HDS1: packed little-endian RODATA dedicated to exactly one PLAN_META;
 * cannot also be VM constants, HCL1, HCK1 or HCG1. No trailing bytes.
 *   header (<4sIIIQ): "HDS1", version=1|2|3|4, flags=0, site_count N, cpu_target_hash
 *   v4 only: <II> descriptor_count U, descriptor_bytes D
 *   repeat N times in site_id order (v4: U times in first-use order):
 *     site (<14I): exec_meta_id, kernel_ordinal, rank, queue, grid[3],
 *                  block[3], shared_bytes, constant_count, binding_count, site_flags
 *     bindings and length-prefixed entry_name exactly as in HCL1.
 * v1/v2: single device (rank=0), no explicit domain. v1: 1..262144 sites,
 * <=64 MiB. v2: 1..16384 sites, <=16 MiB.
 * v1: CPU only, site_flags=0. v2+: CPU or exact-SM CUDA (cpu_target_hash=0),
 * flag INIT_ONLY permitted. v3: 1..262144 sites, <=64 MiB, rank is the ordinal
 * in logical_ranks (0 without explicit ranks). If STATIC_CONSTANTS is set,
 * entry_name is followed by constant_count little-endian u64 words. These must
 * satisfy every binding length rule. Without the flag no words follow.
 * v4: D bytes of v3 records followed by N little-endian u32 descriptor IDs.
 *   1 <= N <= 2097152, 1 <= U <= min(N,262144), total <=64 MiB. First
 *   occurrences must be 0..U-1 in order. VM site IDs index this sequence,
 *   not the dictionary. One range covers <=16384 sync or <=262144 async
 *   sites, and <=64 MiB of records counted with multiplicity.
 * Persistent-root writes need INIT_ONLY. CPU profile/launch obey HCL1 rules.
 * An HDS1 native export table has 1..16384 kernels. exec_meta_id must occur
 * in the plan's exec_meta_ids; distinct sites may call the same export. Every
 * binding must fit its reserved resource. Native export ABI is a link check.
 */
struct DispatchSite {
  uint32_t exec_meta_id, kernel_ordinal;
  HefraSessionKernel launch;
  std::string_view entry_name;
  bool init_only;
  uint32_t rank = 0;
  bool has_static_constants = false;
  uint32_t record_bytes = 0; // cost per occurrence, excluding the schedule index
  std::vector<uint64_t> static_constants;
};
struct DispatchTable {
  static constexpr uint32_t max_bytes = 64u << 20;
  static constexpr uint32_t max_descriptors = 1u << 18;
  static constexpr uint32_t max_schedule_sites = 1u << 21;
  static constexpr uint32_t max_async_range = 1u << 18;
  static constexpr uint32_t max_sync_range = 1u << 14;

  uint64_t cpu_target_hash;
  std::vector<DispatchSite> sites; // stored descriptors, not expanded occurrences
  uint32_t version = 1;
  std::vector<uint32_t> schedule; // empty = identity (v1-v3)
};
// Null if plan_id has no table. The table, bindings and names are borrowed
// views valid until the verified bundle is destroyed.
const DispatchTable *dispatch_table(const HefraVerifiedBundle &, uint32_t plan_id);

/* HCG1: dedicated RODATA of one explicit-rank plan; <=16 MiB, no padding
 * or trailing bytes. Header (<4sIII>): "HCG1", 1|2, 0, record_count (1..16384).
 * v1 and v2 collective records (<4IQ>): op (1=broadcast, 2=all-gather, 3=all-reduce-mod,
 * 4=gather-limbs), root ordinal (zero for 2 and 3), limbs, reserved=0, coeffs.
 * Reduce adds one LE u64 modulus per limb: odd, >2, <2^32 (u32) or <2^60 (u64).
 * Then one operand (<IIQQ>) per logical rank in order: send_resource,
 * recv_resource, send_offset, recv_offset. One payload is limbs*coeffs residue
 * elements (both dimensions nonzero); all-gather outputs contain one payload
 * per rank. Gather-limbs encodes one component: rank r sends contiguous rows
 * j for j*rank_count+r < limbs, and only root receives the full [limbs,coeffs]
 * payload in global limb order, without padding. Unused resource/offset pairs
 * are (0,0): non-root broadcast sends, gather-limbs sends for r >= limbs and
 * non-root gather-limbs receives. Used spans are element-aligned, bounded and
 * disjoint within the rank. Resources are arena/workspace, a plan-format
 * parameter slot, or a reusable raw slot, never persistent.
 * v2 may interleave 48-byte transfer records (<6I3Q>): 5, src_rank, dst_rank,
 * src_resource, dst_resource, reserved=0, src_offset, dst_offset, byte_length.
 * Distinct rank ordinals, arena/workspace only, nonempty word-aligned spans.
 * v2 op 6 (CUDA P2P only): <4IQQ> 6, Q_count, E_count, 0, coeffs, sender_mask,
 * then E moduli and ordinary rank operands (arena/workspace only). 0<Q<E<=128,
 * coeffs<=65536. Active senders supply [2,E,coeffs], E=Q||P. Each nonempty
 * Q shard receives [2,local_Q+P,coeffs] in cyclic Q then replicated P order.
 * All records share one ordinal space. The table and all its host-order arrays
 * are borrowed until bundle destroy; the public collective sidecar is unchanged.
 */
struct TransferRecord {
  uint32_t src_rank, dst_rank, src_resource, dst_resource;
  uint64_t src_offset, dst_offset, byte_length;
};
struct ScatterRecord {
  HefraSessionCollective group;
  uint64_t contributors;
};
struct CollectiveTable {
  // Keep the original v1 view at offset zero. In mixed tables this vector
  // only backs the collective records; VM ordinals always index records.
  std::vector<HefraSessionCollective> groups;
  using GroupIndex = uint32_t;
  std::vector<std::variant<GroupIndex, TransferRecord, ScatterRecord>> records;
  const HefraSessionCollective &collective(size_t ordinal) const {
    return groups[std::get<GroupIndex>(records[ordinal])];
  }
  // Bit src in row dst: dst must be able to read src. Never includes self.
  std::array<uint64_t, 64> peer_sources{};
};
// Null if plan_id has no HCG1 table.
const CollectiveTable *collective_table(const HefraVerifiedBundle &, uint32_t plan_id);

// Borrowed host-order HCK1 view. Header <4sIIIII>: magic,1,0,SM,features,count.
// Each kernel: <8I> bindings,constants,block[3],max_shared,pairs,0; access
// and format byte arrays, LE u32 alignments, LE (u16,u16) pairs, u8+name.
struct CudaMetaTable { std::vector<HefraCudaKernelMeta> kernels; };
// Null for an absent contract/slot array; zero for absent persistent storage.
// All views (including pointers in kernel records) live until bundle destroy.
const CudaMetaTable *cuda_meta_table(const HefraVerifiedBundle &, uint32_t exec_meta_id);
uint64_t persistent_bytes(const HefraVerifiedBundle &, uint32_t plan_id);
const std::vector<uint64_t> *physical_slot_bytes(const HefraVerifiedBundle &, uint32_t plan_id);
// Optional resources.output_spans in declaration order. Each result is a
// complete, contiguous ciphertext on one rank's arena, never a partial shard.
struct OutputSpan { uint32_t rank; uint64_t offset, byte_length; };
const std::vector<OutputSpan> *output_spans(const HefraVerifiedBundle &, uint32_t plan_id);

// Session linker for HDS1. Load only the image's invariant export contracts:
// span/constant length rules belong to individual sites, not to this DSO.
class HefraDevice;
class HefraExecutable;
// Test base + stride * value <= length without overflowing either operation.
inline bool covers_binding_minimum(uint64_t length, uint64_t base, uint64_t stride, uint64_t value) {
  return base <= length && (!value || stride <= (length - base) / value);
}
HefraStatus load_scheduled_cpu_dso(std::shared_ptr<HefraDevice>, const char *trusted_path,
                                   uint64_t target_hash, std::shared_ptr<HefraExecutable> &out);

HefraStatus load_scheduled_cuda_cubin(std::shared_ptr<HefraDevice>, const void *image, size_t bytes,
                                      const HefraCudaKernelMeta *entries, uint32_t entry_count,
                                      std::shared_ptr<HefraExecutable> &out);

struct HefraParamRequirement; // include hefra_rt/param_store.h for its definition
/* Decode one verified PARAM_INDEX by its section id. Result owns all strings
 * and arrays and is independent of the bundle. On error out is unchanged.
 * ParamStore type contract: HefraParamRequirement has descriptor, slot_bytes
 * (uint64_t), spans (vector of {src_byte_offset,dst_byte_offset,byte_length})
 * or rank_spans (one such vector per domain rank).
 * The logical mount key is the complete descriptor: all remaining fields
 * with their wire names, including scale_bits decoded to uint64_t. No
 * pointers into source JSON or parameter payloads. */
HefraStatus decode_param_index(const HefraVerifiedBundle *bundle, uint32_t section_id,
                               std::vector<HefraParamRequirement> &out);
} // namespace hefra::rt
#endif
#endif
