#ifndef HEFRA_RT_CHANNEL_H
#define HEFRA_RT_CHANNEL_H
#include "hefra_rt/runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Synchronous, single-process, full-domain P01 collectives. This native
 * scheduler interface is not a serialized Plan or a kernel/plugin ABI. */
typedef struct HefraChannel HefraChannel;
typedef enum HefraChannelBackend {
  HEFRA_CHANNEL_CPU_SIM = 1,
  HEFRA_CHANNEL_P2P,
  HEFRA_CHANNEL_HOST_STAGED
} HefraChannelBackend;
typedef enum HefraCollectiveOp {
  HEFRA_COLLECTIVE_BROADCAST = 1,
  HEFRA_COLLECTIVE_ALL_GATHER,
  HEFRA_COLLECTIVE_ALL_REDUCE_MOD,
  HEFRA_COLLECTIVE_GATHER_LIMBS = 4
} HefraCollectiveOp;

/* All descriptors and moduli live on the host. CPU_SIM requires ordinary
 * host-accessible send/recv arrays. Both CUDA transports require cudaMalloc
 * device arrays (or subspans), owned by that rank's mapped device in its
 * runtime primary context; host, pinned and managed operands are not device
 * arrays. Lengths are available bytes from the given address, not elements.
 * Operands are naturally aligned and all accessed outputs must be disjoint
 * from one another and from all accessed inputs (including call descriptors
 * and moduli). No in-place collectives.
 * All descriptors and addressed memory remain valid until completion.
 *
 * CUDA: ready_event may be a cudaEvent_t already recorded after ALL prior
 * uses of this rank's buffers. If null, caller has already completed those
 * uses. Do not re-record/destroy it or access the buffers during the call.
 * CPU_SIM: ready_event must be null. */
typedef struct HefraChannelRank {
  const void *send;
  void *recv;
  uint64_t send_bytes, recv_bytes;
  uint32_t send_format, recv_format;
  void *ready_event;
} HefraChannelRank;

/* Every call supplies all ranks together in logical rank order. One full
 * payload is a contiguous limb-major [limbs][coeffs] array of canonical LE
 * residues in the channel format. Dimensions must both be nonzero.
 * BROADCAST: only root.send is used; every recv gets one payload.
 * ALL_GATHER: recv is [rank_count][limbs][coeffs], including the local rank.
 * ALL_REDUCE_MOD: each recv gets a payload, summing aligned coefficients
 * modulo moduli[limb]. Caller supplies canonical inputs (< that modulus)
 * and an already verified ordered context basis: odd primes < 2^30 for u32,
 * < 2^60 for u64. We check the width profile, not primality or payloads.
 * GATHER_LIMBS: one component per call. Rank r sends consecutive local rows j
 * for global limbs j*rank_count+r < limbs (no padding). Only root receives
 * the full payload in global limb order, even if root has no rows to send.
 * Unused gather sends/receives have null pointers, zero bytes and format
 * zero or the channel format. root is a rank ordinal for both rooted ops,
 * zero for both all-* ops; moduli is null except for reduce.
 * seq_id starts at zero per channel; successful groups advance it by one.
 * UINT64_MAX is reserved (no wrap). Bad descriptors/seq do not advance it. */
typedef struct HefraCollective {
  uint64_t seq_id;
  uint32_t op, root, rank_count, limbs;
  uint64_t coeffs;
  const uint64_t *moduli;
  const HefraChannelRank *ranks;
} HefraCollective;

/* Per successful group: bytes actually copied, not logical message size,
 * kernel memory traffic or an estimated bus bandwidth. CPU memcpy, local
 * device copies, cross-device peer DMA and the two PCIe staging legs are
 * separate. No simulated bytes are reported as hardware transfers. */
typedef struct HefraChannelBytes {
  uint64_t cpu_copy, local_d2d, p2p, d2h, h2d;
} HefraChannelBytes;

/* format = HEFRA_FORMAT_CANONICAL_U{32,64}_LE. CPU_SIM requires null ordinals;
 * CUDA requires rank_count distinct visible ordinals in logical rank order.
 * All directed peer links must probe AND enable for P2P. No path is selected
 * implicitly; HOST_STAGED never uses peer access. Channels may share primary
 * contexts; do not externally disable leased links or reset active devices. */
HefraStatus hefra_channel_create(uint32_t backend, uint32_t rank_count, const int32_t *ordinals,
                                 uint32_t format, HefraChannel **out);
/* Calls on one channel serialize. Success includes completion on every rank.
 * bytes, if non-null, is separate caller-owned counter storage, disjoint
 * from descriptors and operands. On failure it is zero; outputs may be
 * partial. A failure after enqueue poisons the channel: do not resubmit.
 * Destroy before releasing any possibly in-flight storage. A lost context
 * may require process teardown. */
HefraStatus hefra_channel_collective(HefraChannel *, const HefraCollective *, HefraChannelBytes *bytes);
/* Do not race destruction with API calls. Null handle is a no-op. If drain
 * cannot confirm quiescence, the handle stays live (quarantined); otherwise
 * releases resources and clears *channel. */
HefraStatus hefra_channel_destroy(HefraChannel **channel);

#ifdef __cplusplus
}
namespace hefra::rt::channel {
// Shared by HCG1 span validation and the channel. rank_count must be nonzero.
constexpr uint32_t gather_limb_rows(uint32_t limbs, uint32_t rank_count, uint32_t rank) {
  return rank < limbs ? 1 + (limbs - 1 - rank) / rank_count : 0;
}
// Session-only HCG1 v2. root holds the number of working (Q) rows in
// each component. Only ranks with a local Q row consume the replicated P.
constexpr uint32_t scatter_mod = 6, max_scatter_basis = 128;
constexpr uint32_t scatter_rows(uint32_t q, uint32_t limbs, uint32_t ranks, uint32_t rank) {
  return rank < q ? gather_limb_rows(q, ranks, rank) + (limbs - q) : 0;
}
} // namespace hefra::rt::channel
#endif

/* Private channel/Session implementation. No CUDA headers in the C API. */
#ifdef HEFRA_RT_CHANNEL_IMPL
#include "hefra_rt/hal.h"
#include <cstdio>
namespace hefra::rt::channel {
inline HefraStatus result(HefraStatusCode code = HEFRA_STATUS_OK, const char *message = "") noexcept {
  HefraStatus s{};
  s.code = code;
  std::snprintf(s.message, sizeof(s.message), "%s", message);
  return s;
}
inline uint32_t send_rows(const HefraCollective &c, uint32_t rank) {
  if (c.op == scatter_mod)
    return c.ranks[rank].send ? 2 * c.limbs : 0;
  if (c.op == HEFRA_COLLECTIVE_GATHER_LIMBS)
    return gather_limb_rows(c.limbs, c.rank_count, rank);
  return c.op == HEFRA_COLLECTIVE_BROADCAST && rank != c.root ? 0 : c.limbs;
}
inline bool receives(const HefraCollective &c, uint32_t rank) {
  if (c.op == scatter_mod)
    return rank < c.root;
  return c.op != HEFRA_COLLECTIVE_GATHER_LIMBS || rank == c.root;
}
struct GatherRow {
  uint32_t rank;
  const unsigned char *src;
  unsigned char *dst;
};
// Iterate over global limbs, so no backend can accidentally copy a padding row.
inline GatherRow gather_row(const HefraCollective &c, uint32_t limb, size_t row_bytes) {
  uint32_t rank = limb % c.rank_count;
  return {rank, static_cast<const unsigned char *>(c.ranks[rank].send) + (limb / c.rank_count) * row_bytes,
          static_cast<unsigned char *>(c.ranks[c.root].recv) + limb * row_bytes};
}
// a,b < q. Neither branch overflows, including for full-width moduli.
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t add_mod(uint64_t a, uint64_t b, uint64_t q) {
  return a >= q - b ? a - (q - b) : a + b;
}
template <class T> inline void accumulate(void *dst, const void *src, size_t count, uint64_t q) {
  auto *a = static_cast<T *>(dst);
  const auto *b = static_cast<const T *>(src);
  for (size_t i = 0; i < count; ++i)
    a[i] = static_cast<T>(add_mod(a[i], b[i], q));
}
// Session-only records. Both pointers address checked, pinned subspans.
struct Transfer {
  uint32_t src_rank, dst_rank;
  const void *src;
  void *dst;
  size_t bytes;
};
// A null peer_sources means all directed links (public channel or legacy
// sidecar); otherwise one mask per destination in the <=64-rank domain.
HefraStatus create(uint32_t backend, uint32_t count, const int32_t *ordinals, uint32_t format,
                   const uint64_t *peer_sources, HefraChannel **out);
struct CudaChannel;
HefraStatus create_cuda(uint32_t backend, uint32_t count, const int32_t *ordinals,
                        const uint64_t *peer_sources, CudaChannel *&out);
HefraStatus run_cuda(CudaChannel &, const HefraCollective &, size_t width, HefraChannelBytes &,
                     std::atomic<bool> &poisoned);
HefraStatus destroy_cuda(CudaChannel *&);
// Session-only P2P path. The aliasing channel owner also pins every operand
// and descriptor, including the running byte totals (not a stack output).
// HAL retains it until the last rank retires (or quarantines).
HefraStatus queue_p2p(HalRuntime &, const std::shared_ptr<HefraChannel> &, const HefraCollective &,
                      const std::vector<QueueTarget> &, std::vector<HefraFence> &, HefraChannelBytes &totals);
HefraStatus queue_transfer(HalRuntime &, const std::shared_ptr<HefraChannel> &, const Transfer &,
                           const QueueTarget &, HefraFence &, HefraChannelBytes &totals);
HefraStatus run_transfer(HefraChannel &, const Transfer &, HefraChannelBytes &);
HefraStatus run_staged(CudaChannel &, const Transfer &, HefraChannelBytes &, std::atomic<bool> &poisoned);
HefraStatus enqueue_transfer(const CudaChannel &, const Transfer &, HefraChannelBytes &, detail::NativeStream &);
HefraStatus validate_cuda(const CudaChannel &, const HefraCollective &);
HefraStatus enqueue_cuda(const CudaChannel &, const HefraCollective &, size_t width, HefraChannelBytes &,
                         const std::vector<detail::NativeStream *> &);
} // namespace hefra::rt::channel
#endif
#endif
