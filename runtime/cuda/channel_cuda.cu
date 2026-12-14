#include <cuda.h>
#include <cuda_runtime.h>
#define HEFRA_RT_CHANNEL_IMPL
#include "hefra_rt/channel.h"
#include "../profiler/trace.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace hefra::rt::channel {
namespace {
constexpr size_t chunk_bytes = 256 * 1024;
HefraStatus checked(cudaError_t e, const char *op) {
  if (e == cudaSuccess)
    return result();
  auto s = result(e == cudaErrorMemoryAllocation ? HEFRA_STATUS_OUT_OF_MEMORY : HEFRA_STATUS_DEVICE_ERROR);
  std::snprintf(s.message, sizeof(s.message), "%s: %s", op, cudaGetErrorString(e));
  return s;
}
#define CUDA_TRY(expr) do { auto e_ = (expr); if (e_ != cudaSuccess) return checked(e_, #expr); } while (0)
// One record per accepted copy, not per logical collective or per rank.
#define COPY_TRY(route, bytes, src, dst, expr) do { \
  HEFRA_TRACE(profile::Activity copy(profile::Kind::Copy, route, bytes, src, dst);) \
  auto rc_ = (expr); \
  if (rc_ != cudaSuccess) { HEFRA_TRACE(copy.failed();) return checked(rc_, #expr); } \
} while (0)
void keep_first(HefraStatus &s, HefraStatus next) {
  if (s.code == HEFRA_STATUS_OK)
    s = next;
}
struct DeviceScope {
  int original = -1;
  HefraStatus enter() { return checked(cudaGetDevice(&original), "cudaGetDevice"); }
  HefraStatus restore(HefraStatus s) {
    if (original >= 0) {
      auto e = cudaSetDevice(original);
      keep_first(s, checked(e, "restore CUDA device"));
      if (e == cudaSuccess)
        original = -1; // on error the scope guard retries after rollback
    }
    return s;
  }
  ~DeviceScope() { if (original >= 0) cudaSetDevice(original); }
};

// Peer enables belong to a primary context, not to a stream. Two independent
// sessions sharing a link must not revoke it from each other on teardown. An
// enable already present on first acquisition is borrowed, never disabled.
using Link = std::pair<int, int>; // current device -> peer
struct Lease { size_t users = 0; bool owned = false; };
std::map<Link, Lease> leases;
std::mutex lease_mutex;
HefraStatus acquire(Link link) {
  int can = 0;
  CUDA_TRY(cudaDeviceCanAccessPeer(&can, link.first, link.second));
  if (!can)
    return result(HEFRA_STATUS_UNSUPPORTED, "required directed CUDA peer link is unavailable");
  CUDA_TRY(cudaSetDevice(link.first));
  std::lock_guard<std::mutex> lock(lease_mutex);
  auto it = leases.try_emplace(link).first; // allocate before mutating device state
  if (!it->second.users) {
    auto e = cudaDeviceEnablePeerAccess(link.second, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled)
      cudaGetLastError(); // expected non-fatal status; do not leak it to a later launch check
    else if (e != cudaSuccess) {
      leases.erase(it);
      return checked(e, "cudaDeviceEnablePeerAccess");
    }
    it->second.owned = e == cudaSuccess;
  }
  ++it->second.users;
  return result();
}
HefraStatus release(Link link) {
  std::lock_guard<std::mutex> lock(lease_mutex);
  auto it = leases.find(link);
  if (--it->second.users)
    return result();
  bool owned = it->second.owned;
  leases.erase(it);
  if (owned) {
    CUDA_TRY(cudaSetDevice(link.first));
    CUDA_TRY(cudaDeviceDisablePeerAccess(link.second));
  }
  return result();
}
struct Rank {
  HEFRA_TRACE(uint32_t logical = 0;)
  int device = -1;
  CUcontext context = nullptr;
  cudaStream_t stream = nullptr;
  void *scratch = nullptr;
};
} // namespace

struct CudaChannel {
  uint32_t backend;
  std::vector<Rank> ranks;
  std::vector<Link> links;
  unsigned char *pinned = nullptr; // [accumulator chunk | incoming partial chunk]
  bool in_flight = false;

  HefraStatus drain() {
    HefraStatus s = result();
    for (const auto &r : ranks) {
      auto e = cudaSetDevice(r.device);
      if (e == cudaSuccess)
        e = cudaStreamSynchronize(r.stream);
      keep_first(s, checked(e, "drain collective stream"));
    }
    if (s.code == HEFRA_STATUS_OK)
      in_flight = false;
    return s;
  }
  // Used for full teardown after drain, and rollback of any prefix of init.
  HefraStatus close() {
    HefraStatus s = result();
    for (auto &r : ranks) {
      if (!r.scratch && !r.stream)
        continue;
      auto e = cudaSetDevice(r.device);
      keep_first(s, checked(e, "select device for collective teardown"));
      if (e != cudaSuccess)
        continue;
      if (r.scratch)
        keep_first(s, checked(cudaFree(r.scratch), "free reduction scratch"));
      if (r.stream)
        keep_first(s, checked(cudaStreamDestroy(r.stream), "destroy collective stream"));
    }
    ranks.clear();
    if (pinned) {
      keep_first(s, checked(cudaFreeHost(pinned), "free pinned collective staging"));
      pinned = nullptr;
    }
    while (!links.empty()) {
      keep_first(s, release(links.back()));
      links.pop_back();
    }
    return s;
  }
  ~CudaChannel() { close(); }
};

namespace {
HefraStatus init(CudaChannel &h, uint32_t n, const int32_t *ordinals, const uint64_t *peer_sources) {
  int visible = 0;
  CUDA_TRY(cudaGetDeviceCount(&visible));
  if (n > static_cast<unsigned>(visible))
    return result(HEFRA_STATUS_UNSUPPORTED, "collective needs more distinct CUDA devices than visible");
  for (uint32_t i = 0; i < n; ++i)
    if (ordinals[i] < 0 || ordinals[i] >= visible ||
        std::find(ordinals, ordinals + i, ordinals[i]) != ordinals + i)
      return result(HEFRA_STATUS_INVALID_ARGUMENT, "invalid or duplicate mapped ordinal");
  h.ranks.resize(n);
  if (h.backend == HEFRA_CHANNEL_P2P) {
    h.links.reserve(size_t(n) * (n - 1));
    for (uint32_t dst = 0; dst < n; ++dst)
      for (uint32_t src = 0; src < n; ++src) {
        if (dst == src || (peer_sources && !(peer_sources[dst] & (UINT64_C(1) << src))))
          continue;
        // The destination stream reads its peer, not the other way around.
        Link link{ordinals[dst], ordinals[src]};
        auto s = acquire(link);
        if (s.code != HEFRA_STATUS_OK)
          return s;
        h.links.push_back(link); // capacity pre-reserved; rollback knows every acquired link
      }
  }
  for (uint32_t i = 0; i < n; ++i) {
    auto &r = h.ranks[i];
    HEFRA_TRACE(r.logical = i;)
    r.device = ordinals[i];
    CUDA_TRY(cudaSetDevice(r.device));
    CUDA_TRY(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
    if (cuCtxGetCurrent(&r.context) != CUDA_SUCCESS || !r.context)
      return result(HEFRA_STATUS_DEVICE_ERROR, "could not identify the channel stream's CUDA context");
    if (h.backend == HEFRA_CHANNEL_P2P && n > 1)
      CUDA_TRY(cudaMalloc(&r.scratch, chunk_bytes));
  }
  if (h.backend == HEFRA_CHANNEL_HOST_STAGED) {
    CUDA_TRY(cudaSetDevice(ordinals[0]));
    CUDA_TRY(cudaHostAlloc(&h.pinned, 2 * chunk_bytes, cudaHostAllocPortable));
  }
  return result();
}

HefraStatus check_ptr(const void *p, uint64_t capacity, const Rank &rank) {
  cudaPointerAttributes attr{};
  auto e = cudaPointerGetAttributes(&attr, p);
  if (e != cudaSuccess && e != cudaErrorInvalidValue)
    return checked(e, "cudaPointerGetAttributes");
  if (e == cudaErrorInvalidValue)
    cudaGetLastError();
  if (e != cudaSuccess || attr.type != cudaMemoryTypeDevice || attr.device != rank.device)
    return result(HEFRA_STATUS_INVALID_ARGUMENT, "operand is not device memory on its mapped rank");
  // Pointer attributes identify the first byte only. A subspan starting in
  // the right cudaMalloc must not run off its end during a copy or kernel.
  CUdeviceptr base = 0, addr = reinterpret_cast<CUdeviceptr>(p);
  CUcontext owner = nullptr;
  if (cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, addr) != CUDA_SUCCESS)
    return result(HEFRA_STATUS_DEVICE_ERROR, "could not query operand's CUDA context");
  if (owner != rank.context)
    return result(HEFRA_STATUS_INVALID_ARGUMENT, "operand belongs to a different CUDA context");
  size_t allocation = 0;
  const CUresult rc = cuMemGetAddressRange(&base, &allocation, addr);
  if (rc == CUDA_ERROR_NOT_FOUND || rc == CUDA_ERROR_INVALID_VALUE)
    return result(HEFRA_STATUS_INVALID_ARGUMENT, "operand is not in a mapped allocation");
  if (rc != CUDA_SUCCESS)
    return result(HEFRA_STATUS_DEVICE_ERROR, "cuMemGetAddressRange failed");
  if (addr < base || addr - base >= allocation || capacity > allocation - (addr - base))
    return result(HEFRA_STATUS_INVALID_ARGUMENT, "operand length exceeds its allocation");
  return result();
}
HefraStatus check_ptrs(const CudaChannel &h, const HefraCollective &c) {
  for (uint32_t i = 0; i < c.rank_count; ++i) {
    const auto &rank = h.ranks[i];
    CUDA_TRY(cudaSetDevice(rank.device));
    if (receives(c, i)) {
      auto s = check_ptr(c.ranks[i].recv, c.ranks[i].recv_bytes, rank);
      if (s.code != HEFRA_STATUS_OK)
        return s;
    }
    if (send_rows(c, i)) {
      auto s = check_ptr(c.ranks[i].send, c.ranks[i].send_bytes, rank);
      if (s.code != HEFRA_STATUS_OK)
        return s;
    }
  }
  return result();
}
HefraStatus check_ptrs(const CudaChannel &h, const Transfer &t) {
  const auto &src = h.ranks[t.src_rank], &dst = h.ranks[t.dst_rank];
  CUDA_TRY(cudaSetDevice(src.device));
  if (auto s = check_ptr(t.src, t.bytes, src); s.code) return s;
  CUDA_TRY(cudaSetDevice(dst.device));
  return check_ptr(t.dst, t.bytes, dst);
}
HefraStatus wait_ready(const CudaChannel &h, const HefraCollective &c) {
  for (uint32_t dst = 0; dst < c.rank_count; ++dst) {
    const auto &r = h.ranks[dst];
    CUDA_TRY(cudaSetDevice(r.device));
    for (uint32_t src = 0; src < c.rank_count; ++src) {
      // Peer copies run on the destination stream and read remote inputs.
      // Staged D2H/H2D each run on the stream of their local device endpoint.
      if (src != dst && (h.backend == HEFRA_CHANNEL_HOST_STAGED || !receives(c, dst) || !send_rows(c, src)))
        continue;
      if (c.ranks[src].ready_event)
        CUDA_TRY(cudaStreamWaitEvent(r.stream, static_cast<cudaEvent_t>(c.ranks[src].ready_event), 0));
    }
  }
  return result();
}
const unsigned char *input(const HefraCollective &c, uint32_t rank, size_t off = 0) {
  return static_cast<const unsigned char *>(c.ranks[rank].send) + off;
}
unsigned char *output(const HefraCollective &c, uint32_t rank, size_t off = 0) {
  return static_cast<unsigned char *>(c.ranks[rank].recv) + off;
}
template <typename T> __global__ void add_partial(T *acc, const T *partial, size_t n, uint64_t q) {
  size_t i = threadIdx.x + blockIdx.x * size_t(blockDim.x);
  if (i < n)
    acc[i] = static_cast<T>(add_mod(acc[i], partial[i], q));
}
// One grid per consumer, not one copy and one add kernel per remote
// partial row. Kernel arguments are snapshotted at launch (< 2 KiB on
// SM70); there is no shared device descriptor to overwrite on the next call.
struct ScatterArgs {
  const void *sources[64];
  uint64_t moduli[max_scatter_basis];
  uint32_t count, coeffs, ranks, rank, q, limbs, local_q;
};
template <class T> __global__ void scatter_partial(ScatterArgs args, T *dst) {
  const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= args.coeffs) return;
  const uint32_t j = blockIdx.y;
  const uint32_t row = j < args.local_q ? args.rank + j * args.ranks : args.q + (j - args.local_q);
  const uint32_t src_offset = (blockIdx.z * args.limbs + row) * args.coeffs + x;
  const uint64_t mod = args.moduli[row];
  uint64_t sum = 0;
  for (uint32_t i = 0; i < args.count; ++i)
    sum = add_mod(sum, static_cast<const T *>(args.sources[i])[src_offset], mod);
  dst[(blockIdx.z * gridDim.y + j) * args.coeffs + x] = static_cast<T>(sum);
}
HefraStatus scatter_rank(const HefraCollective &c, size_t width, HefraChannelBytes &m,
                         uint32_t dst, cudaStream_t stream) {
  if (!receives(c, dst)) return result();
  ScatterArgs args{};
  args.rank = dst;
  args.ranks = c.rank_count;
  args.coeffs = static_cast<uint32_t>(c.coeffs);
  args.q = c.root;
  args.limbs = c.limbs;
  args.local_q = gather_limb_rows(args.q, args.ranks, dst);
  std::copy_n(c.moduli, c.limbs, args.moduli);
  const auto rows = scatter_rows(args.q, args.limbs, args.ranks, dst);
  const auto bytes_per_peer = 2 * rows * c.coeffs * width;
  HEFRA_TRACE(uint64_t remote = 0;)
  for (uint32_t src = 0; src < args.ranks; ++src) {
    if (!c.ranks[src].send) continue;
    args.sources[args.count++] = c.ranks[src].send;
    if (src != dst) {
      m.p2p += bytes_per_peer;
      HEFRA_TRACE(remote |= UINT64_C(1) << src;)
    }
  }
  const dim3 grid((args.coeffs + 255) / 256, rows, 2);
  // Remote reads are operands of this kernel, not CUDA memcpy activities.
  HEFRA_TRACE(profile::Activity launch(profile::Kind::Scatter, "ReduceScatterMod", bytes_per_peer, remote, dst);)
  if (width == 4)
    scatter_partial<<<grid, 256, 0, stream>>>(args, static_cast<uint32_t *>(c.ranks[dst].recv));
  else
    scatter_partial<<<grid, 256, 0, stream>>>(args, static_cast<uint64_t *>(c.ranks[dst].recv));
  const auto rc = cudaGetLastError();
  HEFRA_TRACE(if (rc != cudaSuccess) launch.failed();)
  return checked(rc, "cudaGetLastError()");
}
HefraStatus device_copy(const Rank &dst, void *to, const Rank &src, const void *from, size_t bytes,
                        HefraChannelBytes &m) {
  if (src.device == dst.device) {
    COPY_TRY("D2D", bytes, src.logical, dst.logical,
             cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, dst.stream));
    m.local_d2d += bytes;
  } else {
    COPY_TRY("P2P", bytes, src.logical, dst.logical,
             cudaMemcpyPeerAsync(to, dst.device, from, src.device, bytes, dst.stream));
    m.p2p += bytes;
  }
  return result();
}
// The caller selects the destination context. A borrowed HAL stream replaces
// the channel stream in this local copy only; scratch stays rank-owned.
HefraStatus peer_rank(const CudaChannel &h, const HefraCollective &c, size_t width, HefraChannelBytes &m,
                      uint32_t dst, cudaStream_t stream) {
  const size_t limb = c.coeffs * width, payload = c.limbs * limb;
  Rank r = h.ranks[dst];
  r.stream = stream;
  if (c.op == HEFRA_COLLECTIVE_GATHER_LIMBS) {
    if (dst != c.root)
      return result(); // HAL still records completion on every rank's stream.
    for (uint32_t l = 0; l < c.limbs; ++l) {
      auto row = gather_row(c, l, limb);
      auto s = device_copy(r, row.dst, h.ranks[row.rank], row.src, limb, m);
      if (s.code != HEFRA_STATUS_OK)
        return s;
    }
    return result();
  }
  if (c.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD) {
    auto s = device_copy(r, output(c, dst), r, input(c, dst), payload, m);
    if (s.code != HEFRA_STATUS_OK)
      return s;
  }
  for (uint32_t src = 0; src < c.rank_count; ++src) {
    if (c.op != HEFRA_COLLECTIVE_ALL_REDUCE_MOD) {
      if (c.op == HEFRA_COLLECTIVE_BROADCAST && src != c.root)
        continue;
      size_t off = c.op == HEFRA_COLLECTIVE_ALL_GATHER ? src * payload : 0;
      auto s = device_copy(r, output(c, dst, off), h.ranks[src], input(c, src), payload, m);
      if (s.code != HEFRA_STATUS_OK)
        return s;
      continue;
    }
    if (src == dst)
      continue;
    for (uint32_t l = 0; l < c.limbs; ++l) {
      for (size_t pos = 0; pos < limb; pos += chunk_bytes) {
        size_t len = std::min(limb - pos, chunk_bytes), off = l * limb + pos, n = len / width;
        auto s = device_copy(r, r.scratch, h.ranks[src], input(c, src, off), len, m);
        if (s.code != HEFRA_STATUS_OK)
          return s;
        // Same stream: next inbound chunk cannot overwrite the partial until
        // this local modular add is done. No unsigned wraparound reduction.
        auto *out = output(c, dst, off);
        unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        if (width == 4)
          add_partial<<<blocks, 256, 0, r.stream>>>(reinterpret_cast<uint32_t *>(out),
              static_cast<const uint32_t *>(r.scratch), n, c.moduli[l]);
        else
          add_partial<<<blocks, 256, 0, r.stream>>>(reinterpret_cast<uint64_t *>(out),
              static_cast<const uint64_t *>(r.scratch), n, c.moduli[l]);
        CUDA_TRY(cudaGetLastError());
      }
    }
  }
  return result();
}
HefraStatus peer_group(const CudaChannel &h, const HefraCollective &c, size_t width, HefraChannelBytes &m) {
  for (uint32_t dst = 0; dst < c.rank_count; ++dst) {
    const Rank &r = h.ranks[dst];
    CUDA_TRY(cudaSetDevice(r.device));
    auto s = peer_rank(h, c, width, m, dst, r.stream);
    if (s.code != HEFRA_STATUS_OK)
      return s;
  }
  return result();
}

// Bounded portable pinned staging, deliberately synchronous at chunk reuse
// boundaries. Host never reads DMA-in-flight data and no device sees a chunk
// overwritten by the next D2H. Forced staging takes this path even on PIX.
HefraStatus download(const Rank &r, void *host, const void *device, size_t len, HefraChannelBytes &m) {
  CUDA_TRY(cudaSetDevice(r.device));
  COPY_TRY("D2H", len, r.logical, profile::host,
           cudaMemcpyAsync(host, device, len, cudaMemcpyDeviceToHost, r.stream));
  CUDA_TRY(cudaStreamSynchronize(r.stream));
  m.d2h += len;
  return result();
}
HefraStatus staged_copy(const CudaChannel &h, const Transfer &t, HefraChannelBytes &m) {
  const auto &dst = h.ranks[t.dst_rank];
  for (size_t pos = 0; pos < t.bytes; pos += chunk_bytes) {
    const size_t len = std::min(t.bytes - pos, chunk_bytes);
    auto s = download(h.ranks[t.src_rank], h.pinned, static_cast<const unsigned char *>(t.src) + pos, len, m);
    if (s.code) return s;
    CUDA_TRY(cudaSetDevice(dst.device));
    COPY_TRY("H2D", len, profile::host, dst.logical,
             cudaMemcpyAsync(static_cast<unsigned char *>(t.dst) + pos, h.pinned, len,
                             cudaMemcpyHostToDevice, dst.stream));
    CUDA_TRY(cudaStreamSynchronize(dst.stream));
    m.h2d += len;
  }
  return result();
}
HefraStatus distribute(const CudaChannel &h, const HefraCollective &c, size_t off, size_t len,
                       HefraChannelBytes &m) {
  for (uint32_t dst = 0; dst < c.rank_count; ++dst) {
    const Rank &r = h.ranks[dst];
    CUDA_TRY(cudaSetDevice(r.device));
    COPY_TRY("H2D", len, profile::host, r.logical,
             cudaMemcpyAsync(output(c, dst, off), h.pinned, len, cudaMemcpyHostToDevice, r.stream));
    m.h2d += len;
  }
  for (const Rank &r : h.ranks) {
    CUDA_TRY(cudaSetDevice(r.device));
    CUDA_TRY(cudaStreamSynchronize(r.stream));
  }
  return result();
}
HefraStatus staged_group(const CudaChannel &h, const HefraCollective &c, size_t width, HefraChannelBytes &m) {
  const size_t limb = c.coeffs * width, payload = c.limbs * limb;
  if (c.op == HEFRA_COLLECTIVE_GATHER_LIMBS) {
    // Force staging even for root-local rows. Upload each chunk directly to
    // its final device offset; the host never assembles a complete payload.
    for (uint32_t l = 0; l < c.limbs; ++l) {
      auto row = gather_row(c, l, limb);
      auto s = staged_copy(h, {row.rank, c.root, row.src, row.dst, limb}, m);
      if (s.code) return s;
    }
    return result();
  }
  if (c.op != HEFRA_COLLECTIVE_ALL_REDUCE_MOD) {
    for (uint32_t src = 0; src < c.rank_count; ++src) {
      if (c.op == HEFRA_COLLECTIVE_BROADCAST && src != c.root)
        continue;
      size_t base = c.op == HEFRA_COLLECTIVE_ALL_GATHER ? src * payload : 0;
      for (size_t pos = 0; pos < payload; pos += chunk_bytes) {
        size_t len = std::min(payload - pos, chunk_bytes);
        auto s = download(h.ranks[src], h.pinned, input(c, src, pos), len, m);
        if (s.code != HEFRA_STATUS_OK)
          return s;
        s = distribute(h, c, base + pos, len, m);
        if (s.code != HEFRA_STATUS_OK)
          return s;
      }
    }
  } else {
    auto *partial = h.pinned + chunk_bytes;
    for (uint32_t l = 0; l < c.limbs; ++l) {
      for (size_t pos = 0; pos < limb; pos += chunk_bytes) {
        size_t len = std::min(limb - pos, chunk_bytes), off = l * limb + pos;
        for (uint32_t src = 0; src < c.rank_count; ++src) {
          auto s = download(h.ranks[src], src ? partial : h.pinned, input(c, src, off), len, m);
          if (s.code != HEFRA_STATUS_OK)
            return s;
          if (src && width == 4)
            accumulate<uint32_t>(h.pinned, partial, len / width, c.moduli[l]);
          if (src && width == 8)
            accumulate<uint64_t>(h.pinned, partial, len / width, c.moduli[l]);
        }
        auto s = distribute(h, c, off, len, m);
        if (s.code != HEFRA_STATUS_OK)
          return s;
      }
    }
  }
  return result();
}
} // namespace

HefraStatus create_cuda(uint32_t backend, uint32_t count, const int32_t *ordinals,
                        const uint64_t *peer_sources, CudaChannel *&out) {
  DeviceScope device;
  auto s = device.enter();
  if (s.code != HEFRA_STATUS_OK)
    return s;
  auto h = std::make_unique<CudaChannel>();
  h->backend = backend;
  s = init(*h, count, ordinals, peer_sources);
  if (s.code != HEFRA_STATUS_OK)
    h.reset(); // rollback on owning devices before restoring caller's device
  s = device.restore(s);
  if (s.code == HEFRA_STATUS_OK)
    out = h.release();
  return s;
}
HefraStatus validate_cuda(const CudaChannel &h, const HefraCollective &c) {
  DeviceScope device;
  auto s = device.enter();
  return s.code == HEFRA_STATUS_OK ? device.restore(check_ptrs(h, c)) : s;
}
template <class F>
static HefraStatus on_rank_stream(const Rank &rank, detail::NativeStream &stream, F issue) {
  return stream.enqueue([&](void *raw) {
    CUcontext owner = nullptr;
    if (!raw || cuStreamGetCtx(static_cast<CUstream>(raw), &owner) != CUDA_SUCCESS || owner != rank.context)
      return result(HEFRA_STATUS_DEVICE_ERROR, "communication HAL stream does not match its mapped rank");
    return issue(static_cast<cudaStream_t>(raw));
  });
}
HefraStatus enqueue_transfer(const CudaChannel &h, const Transfer &t, HefraChannelBytes &m,
                             detail::NativeStream &stream) {
  DeviceScope device;
  if (auto s = device.enter(); s.code) return s;
  if (auto s = device.restore(check_ptrs(h, t)); s.code) return s;
  Rank dst = h.ranks[t.dst_rank];
  return on_rank_stream(dst, stream, [&](cudaStream_t raw) {
    dst.stream = raw; // singleton target, even for a nonzero destination ordinal
    return device_copy(dst, t.dst, h.ranks[t.src_rank], t.src, t.bytes, m);
  });
}
HefraStatus enqueue_cuda(const CudaChannel &h, const HefraCollective &c, size_t width, HefraChannelBytes &m,
                         const std::vector<detail::NativeStream *> &streams) {
  // All producer waits are already in-stream. HAL, not CudaChannel::drain,
  // records completion and owns these streams even on a partial enqueue.
  for (uint32_t dst = 0; dst < c.rank_count; ++dst) {
    auto s = on_rank_stream(h.ranks[dst], *streams[dst], [&](cudaStream_t raw) {
      if (c.op == scatter_mod) return scatter_rank(c, width, m, dst, raw);
      return peer_rank(h, c, width, m, dst, raw);
    });
    if (s.code != HEFRA_STATUS_OK)
      return s;
  }
  return result();
}
HefraStatus run_staged(CudaChannel &h, const Transfer &t, HefraChannelBytes &m, std::atomic<bool> &poisoned) {
  DeviceScope device;
  if (auto s = device.enter(); s.code) return s;
  if (auto s = check_ptrs(h, t); s.code) return device.restore(s);
  poisoned = h.in_flight = true;
  auto s = staged_copy(h, t, m);
  keep_first(s, h.drain()); // retain pinned storage and operands if quiescence is uncertain
  s = device.restore(s);
  poisoned = s.code != HEFRA_STATUS_OK;
  return s;
}
HefraStatus run_cuda(CudaChannel &h, const HefraCollective &c, size_t width, HefraChannelBytes &m,
                     std::atomic<bool> &poisoned) {
  DeviceScope device;
  auto s = device.enter();
  if (s.code != HEFRA_STATUS_OK)
    return s;
  s = check_ptrs(h, c);
  if (s.code != HEFRA_STATUS_OK)
    return device.restore(s);
  poisoned = h.in_flight = true; // fail closed from first possible enqueue
  s = wait_ready(h, c);
  if (s.code == HEFRA_STATUS_OK)
    s = h.backend == HEFRA_CHANNEL_P2P ? peer_group(h, c, width, m) : staged_group(h, c, width, m);
  keep_first(s, h.drain()); // also drain every rank on partial submission failure
  s = device.restore(s);
  poisoned = s.code != HEFRA_STATUS_OK;
  return s;
}
HefraStatus destroy_cuda(CudaChannel *&h) {
  DeviceScope device;
  auto s = device.enter();
  if (s.code != HEFRA_STATUS_OK)
    return s;
  if (h->in_flight) {
    s = h->drain();
    if (s.code != HEFRA_STATUS_OK)
      return device.restore(s); // cannot prove DMA stopped: do not unpin/reuse storage
  }
  s = h->close();
  delete h;
  h = nullptr;
  return device.restore(s);
}
#undef CUDA_TRY
} // namespace hefra::rt::channel
