#define HEFRA_RT_CHANNEL_IMPL
#include "hefra_rt/channel.h"
#include "../profiler/trace.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <new>

namespace ch = hefra::rt::channel;
struct HefraChannel {
  uint32_t backend, count, format;
  uint64_t next_seq = 0;
  std::atomic<bool> poisoned{false}; // HAL may report a late group failure on its progress thread
  std::mutex mutex;
  ch::CudaChannel *cuda = nullptr;
};

namespace {
HefraStatus invalid(const char *why) { return ch::result(HEFRA_STATUS_INVALID_ARGUMENT, why); }
bool valid_span(const void *p, uint64_t capacity, size_t used, size_t alignment) {
  auto addr = reinterpret_cast<uintptr_t>(p);
  return p && !(addr % alignment) && used <= capacity && capacity <= UINTPTR_MAX - addr;
}
bool overlap(const void *a, size_t na, const void *b, size_t nb) {
  auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x < y + nb && y < x + na; // spans already checked for overflow
}
HefraStatus validate(const HefraChannel &h, const HefraCollective &c, size_t width, bool session_p2p = false) {
  if (c.seq_id == UINT64_MAX || c.seq_id != h.next_seq)
    return invalid("collective seq_id is not the channel's next sequence number");
  if (!c.ranks || c.rank_count != h.count || !c.coeffs || !c.limbs)
    return invalid("incomplete domain or empty collective payload");
  const bool gather_limbs = c.op == HEFRA_COLLECTIVE_GATHER_LIMBS;
  const bool scatter = session_p2p && c.op == ch::scatter_mod;
  if (c.op != HEFRA_COLLECTIVE_BROADCAST && c.op != HEFRA_COLLECTIVE_ALL_GATHER &&
      c.op != HEFRA_COLLECTIVE_ALL_REDUCE_MOD && !gather_limbs && !scatter)
    return ch::result(HEFRA_STATUS_UNSUPPORTED, "unknown collective op");
  if (scatter) {
    if (!c.root || c.root >= c.limbs || c.limbs > ch::max_scatter_basis || c.coeffs > 65536 || h.count > 64)
      return invalid("invalid reduce-scatter shape");
  } else if (c.root >= h.count || (c.root != 0 && c.op != HEFRA_COLLECTIVE_BROADCAST && !gather_limbs))
    return invalid("invalid collective root");
  if (c.coeffs > size_t(PTRDIFF_MAX) / width / c.limbs)
    return invalid("collective payload too large");
  const size_t row_bytes = c.coeffs * width, payload = row_bytes * c.limbs;
  size_t parts = c.op == HEFRA_COLLECTIVE_ALL_GATHER ? h.count : 1;
  if (payload > size_t(PTRDIFF_MAX) / parts)
    return invalid("collective output too large");
  size_t recv = parts * payload;
  // Check every byte-counter independently of user addresses, before enqueue.
  uint32_t peers = h.backend == HEFRA_CHANNEL_P2P && c.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD && h.count > 1
                       ? h.count - 1 : 1;
  const uint32_t outputs = gather_limbs ? 1 : h.count;
  if (recv > UINT64_MAX / outputs / peers)
    return invalid("collective byte count would overflow");
  if ((scatter || c.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD) != (c.moduli != nullptr))
    return invalid("only modular reductions require an ordered modulus array");
  auto output_bytes = [&](uint32_t rank) {
    if (scatter) return 2 * ch::scatter_rows(c.root, c.limbs, h.count, rank) * row_bytes;
    return ch::receives(c, rank) ? recv : 0;
  };
  const size_t rank_bytes = sizeof(HefraChannelRank) * h.count;
  const size_t moduli_bytes = sizeof(uint64_t) * c.limbs;
  if (!valid_span(c.ranks, rank_bytes, rank_bytes, alignof(HefraChannelRank)) ||
      (c.moduli && !valid_span(c.moduli, moduli_bytes, moduli_bytes, alignof(uint64_t))))
    return invalid("invalid rank or modulus array span");

  auto valid_operand = [&](const void *ptr, uint64_t capacity, uint32_t format, size_t used) {
    if (!used)
      return !ptr && !capacity && (!format || format == h.format);
    return format == h.format && valid_span(ptr, capacity, used, width);
  };
  for (uint32_t i = 0; i < h.count; ++i) {
    const auto &r = c.ranks[i];
    if (h.backend == HEFRA_CHANNEL_CPU_SIM && r.ready_event)
      return invalid("CPU channel cannot wait on CUDA events");
    const size_t output = output_bytes(i);
    if (!valid_operand(r.recv, r.recv_bytes, r.recv_format, output))
      return invalid("incorrect recv format, address or length");
    const size_t send = ch::send_rows(c, i) * row_bytes;
    // Preserve broadcast's ignored non-root sends, even if left uninitialized.
    if ((send || gather_limbs || scatter) && !valid_operand(r.send, r.send_bytes, r.send_format, send))
      return invalid("incorrect send format, address or length");
    if (output && (overlap(r.recv, output, &c, sizeof(c)) || overlap(r.recv, output, c.ranks, rank_bytes) ||
                   (c.moduli && overlap(r.recv, output, c.moduli, moduli_bytes))))
      return invalid("collective output overlaps its call descriptors");
  }
  for (uint32_t dst = 0; dst < h.count; ++dst) {
    if (!ch::receives(c, dst))
      continue;
    for (uint32_t i = 0; i < h.count; ++i) {
      const size_t send = ch::send_rows(c, i) * row_bytes;
      if ((send && overlap(c.ranks[dst].recv, output_bytes(dst), c.ranks[i].send, send)) ||
          (i < dst && ch::receives(c, i) &&
           overlap(c.ranks[dst].recv, output_bytes(dst), c.ranks[i].recv, output_bytes(i))))
        return invalid("collective operands overlap");
    }
  }
  if (c.moduli) {
    const uint64_t limit = UINT64_C(1) << (width == 4 ? 30 : 60);
    for (uint32_t l = 0; l < c.limbs; ++l) {
      const uint64_t q = c.moduli[l];
      if (q <= 2 || !(q & 1) || q >= limit)
        return invalid("modulus outside the channel's canonical prime profile");
    }
  }
  return ch::result();
}

HefraStatus validate(const HefraChannel &h, const ch::Transfer &t) {
  const size_t width = h.format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  if (t.src_rank >= h.count || t.dst_rank >= h.count || t.src_rank == t.dst_rank ||
      !t.bytes || t.bytes % width || !valid_span(t.src, t.bytes, t.bytes, width) ||
      !valid_span(t.dst, t.bytes, t.bytes, width) || overlap(t.src, t.bytes, t.dst, t.bytes))
    return invalid("invalid transfer endpoints or spans");
  if (h.poisoned)
    return ch::result(HEFRA_STATUS_DEVICE_ERROR, "channel failed; cannot submit a new transfer");
  return ch::result();
}

void run_cpu(const HefraCollective &c, size_t width, HefraChannelBytes &m) {
  const size_t row_bytes = c.coeffs * width, bytes = c.limbs * row_bytes;
  if (c.op == HEFRA_COLLECTIVE_GATHER_LIMBS) {
    for (uint32_t l = 0; l < c.limbs; ++l) {
      auto row = ch::gather_row(c, l, row_bytes);
      std::memcpy(row.dst, row.src, row_bytes);
    }
    m.cpu_copy += bytes;
    return;
  }
  auto copy = [&](void *dst, const void *src) {
    std::memcpy(dst, src, bytes);
    m.cpu_copy += bytes;
  };
  if (c.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD) {
    auto *sum = static_cast<unsigned char *>(c.ranks[0].recv);
    copy(sum, c.ranks[0].send);
    for (uint32_t src = 1; src < c.rank_count; ++src) {
      auto *p = static_cast<const unsigned char *>(c.ranks[src].send);
      for (uint32_t l = 0; l < c.limbs; ++l) {
        size_t off = l * c.coeffs * width;
        if (width == 4)
          ch::accumulate<uint32_t>(sum + off, p + off, c.coeffs, c.moduli[l]);
        else
          ch::accumulate<uint64_t>(sum + off, p + off, c.coeffs, c.moduli[l]);
      }
    }
    for (uint32_t dst = 1; dst < c.rank_count; ++dst)
      copy(c.ranks[dst].recv, sum);
    return;
  }
  for (uint32_t dst = 0; dst < c.rank_count; ++dst) {
    auto *p = static_cast<unsigned char *>(c.ranks[dst].recv);
    if (c.op == HEFRA_COLLECTIVE_BROADCAST)
      copy(p, c.ranks[c.root].send);
    else
      for (uint32_t src = 0; src < c.rank_count; ++src)
        copy(p + src * bytes, c.ranks[src].send);
  }
}
} // namespace

HefraStatus hefra_channel_create(uint32_t backend, uint32_t count, const int32_t *ordinals,
                                 uint32_t format, HefraChannel **out) {
  return ch::create(backend, count, ordinals, format, nullptr, out);
}

HefraStatus ch::create(uint32_t backend, uint32_t count, const int32_t *ordinals, uint32_t format,
                       const uint64_t *peer_sources, HefraChannel **out) try {
  if (!out)
    return invalid("missing channel result");
  *out = nullptr;
  if (!count || (peer_sources && count > 64) ||
      (format != HEFRA_FORMAT_CANONICAL_U32_LE && format != HEFRA_FORMAT_CANONICAL_U64_LE))
    return invalid("unsupported rank count or channel format");
  if (backend != HEFRA_CHANNEL_CPU_SIM && backend != HEFRA_CHANNEL_P2P && backend != HEFRA_CHANNEL_HOST_STAGED)
    return ch::result(HEFRA_STATUS_UNSUPPORTED, "unknown collective transport");
  if ((backend != HEFRA_CHANNEL_CPU_SIM) != (ordinals != nullptr))
    return invalid("CUDA channels require an explicit rank-to-device mapping; CPU_SIM has none");
  auto h = std::make_unique<HefraChannel>();
  h->backend = backend;
  h->format = format;
  h->count = count;
  if (backend != HEFRA_CHANNEL_CPU_SIM) {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    auto s = ch::create_cuda(backend, count, ordinals, peer_sources, h->cuda);
    if (s.code != HEFRA_STATUS_OK)
      return s;
#else
    return ch::result(HEFRA_STATUS_UNSUPPORTED, "CUDA transport not built");
#endif
  }
  *out = h.release();
  return ch::result();
} catch (const std::bad_alloc &) {
  return ch::result(HEFRA_STATUS_OUT_OF_MEMORY, "could not reserve channel resources");
} catch (...) {
  return ch::result(HEFRA_STATUS_INTERNAL, "channel creation failed");
}

HefraStatus hefra_channel_collective(HefraChannel *h, const HefraCollective *c, HefraChannelBytes *bytes) try {
  if (bytes)
    *bytes = {};
  if (!h || !c)
    return invalid("null channel or collective");
  std::lock_guard<std::mutex> lock(h->mutex);
  if (h->poisoned)
    return ch::result(HEFRA_STATUS_DEVICE_ERROR, "channel failed; destroy it before releasing operands");
  size_t width = h->format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  auto s = validate(*h, *c, width);
  if (s.code != HEFRA_STATUS_OK)
    return s;
  HefraChannelBytes copied{};
  if (h->backend == HEFRA_CHANNEL_CPU_SIM)
    run_cpu(*c, width, copied);
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  else {
    s = ch::run_cuda(*h->cuda, *c, width, copied, h->poisoned);
    if (s.code != HEFRA_STATUS_OK)
      return s;
  }
#endif
  ++h->next_seq;
  if (bytes)
    *bytes = copied;
  return ch::result();
} catch (...) {
  return ch::result(HEFRA_STATUS_INTERNAL, "collective failed");
}

HefraStatus ch::run_transfer(HefraChannel &h, const Transfer &t, HefraChannelBytes &bytes) {
  std::lock_guard<std::mutex> lock(h.mutex);
  if (auto s = validate(h, t); s.code) return s;
  if (h.backend == HEFRA_CHANNEL_CPU_SIM) {
    HEFRA_TRACE(hefra::rt::profile::Span copy(hefra::rt::profile::Kind::Copy, "CPU copy", t.bytes,
                                             t.src_rank, t.dst_rank);)
    std::memcpy(t.dst, t.src, t.bytes);
    bytes.cpu_copy += t.bytes;
    return result();
  }
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  if (h.backend == HEFRA_CHANNEL_HOST_STAGED)
    return run_staged(*h.cuda, t, bytes, h.poisoned);
#endif
  return invalid("P2P transfers require a HAL group");
}

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
namespace {
// h aliases the Session's Domain, keeping descriptors, both endpoints and
// counters alive through retirement or quarantine. Never borrow a VM stack
// result: queue_execute_group may return before the enqueue even starts.
template <class Enqueue>
HefraStatus submit_p2p(hefra::rt::HalRuntime &hal, const std::shared_ptr<HefraChannel> &h,
                       const std::vector<hefra::rt::QueueTarget> &targets,
                       std::vector<hefra::rt::HefraFence> &signals, HefraChannelBytes &totals, Enqueue enqueue) {
  auto copied = std::make_shared<HefraChannelBytes>();
  auto issue = [h, enqueue, copied](const auto &streams) { return enqueue(*h->cuda, *copied, streams); };
  auto submitted = [copied, &totals]() noexcept {
    totals.local_d2d += copied->local_d2d;
    totals.p2p += copied->p2p;
  };
  // CUDA copies have no cancellation API. Fail closed without taking the
  // submitter's mutex; HAL drains or quarantines every affected stream.
  auto abort = [h]() noexcept { h->poisoned = true; };
  return hal.queue_execute_group(targets, std::move(issue), std::move(abort), signals, std::move(submitted));
}
} // namespace
#endif

HefraStatus ch::queue_transfer(HalRuntime &hal, const std::shared_ptr<HefraChannel> &h, const Transfer &t,
                               const QueueTarget &target, HefraFence &done, HefraChannelBytes &totals) {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  if (!h || h->backend != HEFRA_CHANNEL_P2P) return invalid("expected a P2P channel");
  std::lock_guard<std::mutex> lock(h->mutex);
  if (auto s = validate(*h, t); s.code) return s;
  std::vector<HefraFence> signals;
  auto s = submit_p2p(hal, h, {target}, signals, totals, [t](const auto &cuda, auto &copied, const auto &streams) {
    return enqueue_transfer(cuda, t, copied, *streams.front());
  });
  if (!s.code) done = std::move(signals.front());
  return s;
#else
  return result(HEFRA_STATUS_UNSUPPORTED, "CUDA transport not built");
#endif
}

HefraStatus ch::queue_p2p(HalRuntime &hal, const std::shared_ptr<HefraChannel> &h, const HefraCollective &c,
                          const std::vector<QueueTarget> &targets, std::vector<HefraFence> &signals,
                          HefraChannelBytes &totals) {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  if (!h || h->backend != HEFRA_CHANNEL_P2P || targets.size() != h->count)
    return invalid("incomplete HAL P2P group");
  std::lock_guard<std::mutex> lock(h->mutex);
  if (h->poisoned)
    return result(HEFRA_STATUS_DEVICE_ERROR, "channel failed; cannot submit a new collective");
  size_t width = h->format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  auto s = validate(*h, c, width, true);
  if (s.code != HEFRA_STATUS_OK)
    return s;
  for (uint32_t i = 0; i < h->count; ++i)
    if (c.ranks[i].ready_event)
      return invalid("Session collectives require HAL fence dependencies");
  s = submit_p2p(hal, h, targets, signals, totals, [c, width](const auto &cuda, auto &copied, const auto &streams) {
    if (auto st = validate_cuda(cuda, c); st.code) return st;
    return enqueue_cuda(cuda, c, width, copied, streams);
  });
  if (s.code != HEFRA_STATUS_OK)
    return s;
  ++h->next_seq;
  return result();
#else
  return result(HEFRA_STATUS_UNSUPPORTED, "CUDA transport not built");
#endif
}

HefraStatus hefra_channel_destroy(HefraChannel **handle) try {
  if (!handle)
    return invalid("missing channel handle");
  HefraStatus s = ch::result();
  HefraChannel *h = *handle;
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  if (h && h->cuda) {
    h->poisoned = true;
    s = ch::destroy_cuda(h->cuda);
    if (h->cuda) // unconfirmed drain; quarantine operands, staging and links
      return s;
  }
#endif
  delete h;
  *handle = nullptr;
  return s;
} catch (...) {
  return ch::result(HEFRA_STATUS_INTERNAL, "channel destruction failed");
}
