#include "hefra_rt/param_store.h"
#include "../profiler/trace.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <future>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <sys/stat.h>
#include <unistd.h>

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
#include <cuda.h>
#endif

namespace hefra::rt {
namespace {
using Descriptor = HefraParamDescriptor;
using Requirement = HefraParamRequirement;
HefraStatus bad(const char *why) { return status(HEFRA_STATUS_VERIFICATION_FAILED, why); }
HefraStatus invalid(const char *why) { return status(HEFRA_STATUS_INVALID_ARGUMENT, why); }
HefraStatus io_error(const char *op) {
  const int err = errno;
  HefraStatus s = status(err == ENOENT ? HEFRA_STATUS_NOT_FOUND : HEFRA_STATUS_DEVICE_ERROR);
  std::snprintf(s.message, sizeof(s.message), "%s: errno %d", op, err);
  return s;
}
#define PARAM_TRY(call)                                                                                    \
  do {                                                                                                     \
    auto st_ = (call);                                                                                     \
    if (st_.code) return st_;                                                                              \
  } while (false)
template <class F> HefraStatus checked(F &&f) noexcept {
  try {
    return f();
  } catch (const std::bad_alloc &) {
    return status(HEFRA_STATUS_OUT_OF_MEMORY, "parameter allocation failed");
  } catch (const std::length_error &) {
    return invalid("parameter allocation too large");
  } catch (...) {
    return status(HEFRA_STATUS_INTERNAL, "unexpected parameter store failure");
  }
}
bool digest(const std::string &s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
           return ('a' <= c && c <= 'f') || ('0' <= c && c <= '9');
         });
}
bool optional_name(const std::string &s) {
  return s.empty() || (s.size() <= 255 && s.front() != '.' && std::all_of(s.begin(), s.end(), [](char c) {
                         return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') ||
                                ('0' <= c && c <= '9') || c == '.' || c == '_' || c == '-';
                       }));
}
bool distinct(const std::vector<uint32_t> &v) {
  return std::set<uint32_t>(v.begin(), v.end()).size() == v.size();
}
HefraBindingFormat format(const Descriptor &d) {
  if (d.scope == "raw") {
    if (d.dtype == "f64_le") return HEFRA_FORMAT_F64_LE;
    if (d.dtype == "f32_le") return HEFRA_FORMAT_F32_LE;
    return HEFRA_FORMAT_RAW_BYTES;
  }
  if (d.scope == "coeff") return HEFRA_FORMAT_I64_LE;
  return d.residue_format == "canonical_u32_le" ? HEFRA_FORMAT_CANONICAL_U32_LE
                                                : HEFRA_FORMAT_CANONICAL_U64_LE;
}
size_t width(const Descriptor &d) {
  switch (format(d)) {
  case HEFRA_FORMAT_RAW_BYTES:
    return 1;
  case HEFRA_FORMAT_F32_LE:
  case HEFRA_FORMAT_CANONICAL_U32_LE:
    return 4;
  default:
    return 8;
  }
}
HefraStatus check_descriptor(const Descriptor &d) {
  const bool raw = d.scope == "raw", coeff = d.scope == "coeff", pt = d.scope == "pt",
             evk = d.scope == "evk";
  if (!(raw || coeff || pt || evk) || !digest(d.content_id) || !d.byte_length)
    return bad("invalid parameter identity, scope or length");
  for (auto s :
       {&d.context_id, &d.keyset_id, &d.encoder_convention, &d.slot_order, &d.gadget, &d.evk_direction})
    if (!optional_name(*s)) return bad("invalid descriptor identifier");
  if (!raw && d.context_id.empty()) return bad("missing context_id");
  if ((coeff || pt) && (d.encoder_convention.empty() || !d.scale_bits || d.slot_order.empty()))
    return bad("missing parameter encoding metadata");
  if (d.scale_bits >= UINT64_C(0x7ff0000000000000)) return bad("scale_bits not positive finite");
  if (pt || evk) {
    if ((d.residue_format != "canonical_u32_le" && d.residue_format != "canonical_u64_le") || !d.level ||
        d.ordered_prime_ids.empty())
      return bad("incomplete RNS descriptor");
  } else if (!d.residue_format.empty())
    return bad("raw and coeff do not contain residues");
  if (evk && (d.keyset_id.empty() || d.digit_ids.empty() || d.gadget.empty() || d.evk_direction.empty()))
    return bad("incomplete EVK descriptor");
  if (!distinct(d.ordered_prime_ids) || !distinct(d.digit_ids))
    return bad("duplicate descriptor coordinates");
  if (d.byte_length % width(d)) return bad("partial element in parameter source");
  if (!d.dtype.empty() || !d.shape.empty()) {
    if (!raw || (d.dtype != "f32_le" && d.dtype != "f64_le") || d.shape.empty())
      return bad("invalid raw tensor metadata");
    uint64_t bytes = width(d);
    for (uint64_t n : d.shape) {
      if (!n || n > UINT64_MAX / bytes) return bad("invalid raw tensor shape");
      bytes *= n;
    }
    if (bytes != d.byte_length) return bad("shape disagrees with source length");
  }
  return status();
}
auto fields(const Descriptor &d) {
  return std::tie(d.scope, d.content_id, d.byte_length, d.context_id, d.keyset_id, d.encoder_convention,
                  d.residue_format, d.level, d.scale_bits, d.slot_order, d.gadget, d.evk_direction,
                  d.ordered_prime_ids, d.digit_ids, d.dtype, d.shape);
}
// File and memory payload reads are metered at the read site. A phase flag is
// thread-local: validation on another thread cannot charge an in-flight load
// to the validator. fstat/descriptor comparisons are metadata, never payload.
thread_local unsigned validation_depth = 0;
struct Validating {
  Validating() { ++validation_depth; }
  ~Validating() { --validation_depth; }
};
struct Meters {
  std::atomic<uint64_t> file{0}, validation{0}, h2d{0};
  void read(size_t bytes, bool from_file) {
    if (from_file) file.fetch_add(bytes, std::memory_order_relaxed);
    if (validation_depth) validation.fetch_add(bytes, std::memory_order_relaxed);
  }
};
// Physical bytes only. Logical metadata lives in the catalog key, so sharing
// a file never substitutes one parameter's encoding for another's.
struct Source {
  int fd = -1;
  const uint8_t *memory = nullptr;
  bool pinned = false;
  void (*release)(void *) = nullptr;
  void *owner = nullptr;
  ~Source() {
    if (fd >= 0) ::close(fd);
    if (release) release(owner);
  }
  HefraStatus check_file_size(uint64_t bytes, struct stat *info = nullptr) const {
    if (fd < 0) return status();
    struct stat st{};
    if (fstat(fd, &st) != 0) return io_error("fstat");
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) != bytes)
      return bad("expected regular parameter file of exact manifest length");
    if (info) *info = st;
    return status();
  }
  HefraStatus read(uint64_t off, uint8_t *dst, size_t n, Meters &meters,
                   [[maybe_unused]] bool background = false) const {
    if (memory) {
      std::memcpy(dst, memory + off, n);
      meters.read(n, false);
      return status();
    }
    // Bounds against fstat(st_size) were checked before the first transfer.
    // Use the mounted fd, never re-open a path on a loader/worker thread.
    HEFRA_TRACE(profile::Span read_span(profile::Kind::Read, "pread", n, off, background);)
    while (n) {
      ssize_t got = pread(fd, dst, std::min(n, size_t(1) << 30), static_cast<off_t>(off));
      if (got < 0 && errno == EINTR) continue;
      if (got < 0) return io_error("pread");
      if (!got) return bad("short read from immutable parameter file");
      meters.read(size_t(got), true);
      dst += got;
      n -= got;
      off += got;
    }
    return status();
  }
};
using Handle = std::shared_ptr<Source>;

// One task per chunk, not per file. Admission is bounded by the staging
// rings: the VM awaits the previous DMA before scheduling another refill.
// Readers never enter the HAL, wait for a GPU, or borrow a Session object.
class FileReaders {
  using Task = std::packaged_task<HefraStatus()>;
  std::mutex mu_;
  std::condition_variable ready_;
  std::deque<Task> queue_;
  std::vector<std::thread> threads_;
  bool stopping_ = false;

  void loop() {
    for (;;) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return; // drain accepted reads even if the store dies before its DMA
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      task();
    }
  }
public:
  void start(size_t count) {
    for (size_t i = 0; i < count; ++i) threads_.emplace_back([this] { loop(); });
  }
  ~FileReaders() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (auto &thread : threads_) thread.join();
  }
  template <class F> std::shared_future<HefraStatus> schedule(F read) {
    Task task(std::move(read));
    auto result = task.get_future().share();
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(std::move(task));
    }
    ready_.notify_one();
    return result;
  }
};

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
HefraStatus driver(CUresult r, const char *op) {
  if (r == CUDA_SUCCESS) return status();
  auto s = status(r == CUDA_ERROR_OUT_OF_MEMORY ? HEFRA_STATUS_OUT_OF_MEMORY : HEFRA_STATUS_DEVICE_ERROR);
  std::snprintf(s.message, sizeof(s.message), "%s: CUDA error %d", op, int(r));
  return s;
}
#endif
// DMA callbacks retain this independent allocation, NOT the store or a
// pointer to its session. No resizing, registering/unregistering per load,
// pageable fallback on CUDA errors, or freeing in-flight quarantined chunks.
struct Slab {
  uint8_t *base = nullptr;
  std::unique_ptr<uint8_t[]> cpu;
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  std::unique_ptr<detail::NativeStream> context; // pins primary context; used only to enter it
  ~Slab() {
    if (context && base) {
      auto s = context->enqueue([this](void *) { return driver(cuMemFreeHost(base), "cuMemFreeHost"); });
      if (s.code) std::fprintf(stderr, "hefra staging cleanup: %s\n", s.message);
    }
  }
#endif
  HefraStatus allocate(const Device &dev, size_t n) {
    if (!dev->is_cuda()) {
      cpu.reset(new uint8_t[n]()); // no DMA/page-locking for CPU-only sessions
      base = cpu.get();
      return status();
    }
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    PARAM_TRY(dev->backend()->stream(context));
    return context->enqueue([&](void *) {
      void *p = nullptr;
      auto st = driver(cuMemHostAlloc(&p, n, CU_MEMHOSTALLOC_PORTABLE), "cuMemHostAlloc");
      if (!st.code) base = static_cast<uint8_t *>(p);
      return st;
    });
#else
    return status(HEFRA_STATUS_UNSUPPORTED, "CUDA staging not built");
#endif
  }
};
HefraStatus transfer(void *stream, const uint8_t *src, const Buffer &dst, uint64_t off, size_t n,
                     [[maybe_unused]] Meters &meters) {
  auto p = reinterpret_cast<uintptr_t>(dst->device_ptr) + off;
  if (!dst->owner_device->is_cuda()) {
    HEFRA_TRACE(profile::Span move(profile::Kind::Copy, "CPU copy", n, profile::host, profile::host);)
    std::memmove(reinterpret_cast<void *>(p), src, n);
    return status();
  }
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  HEFRA_TRACE(profile::Activity copy(profile::Kind::Copy, "H2D", n, profile::host, profile::host);)
  auto st = driver(cuMemcpyHtoDAsync(p, src, n, static_cast<CUstream>(stream)), "cuMemcpyHtoDAsync");
  HEFRA_TRACE(if (st.code) copy.failed();)
  if (!st.code) meters.h2d.fetch_add(n, std::memory_order_relaxed);
  return st;
#else
  (void)stream;
  return status(HEFRA_STATUS_UNSUPPORTED, "CUDA parameter transfer not built");
#endif
}
HefraStatus submit(const Device &dev, uint32_t queue, const HefraFence &wait, QueueCallback fn,
                   HefraFence &signal) {
  auto cb = std::make_shared<HefraCommandBuffer>(dev);
  PARAM_TRY(cb->begin());
  PARAM_TRY(cb->callback(std::move(fn)));
  PARAM_TRY(cb->finalize());
  return dev->queue_execute(queue, wait, std::move(cb), signal);
}
} // namespace

bool HefraParamDescriptor::operator==(const Descriptor &other) const {
  return fields(*this) == fields(other);
}
bool HefraParamDescriptor::operator<(const Descriptor &other) const {
  return fields(*this) < fields(other);
}

HefraStatus check_param_requirement(const Requirement &r) {
  return checked([&] {
    const auto &d = r.descriptor;
    PARAM_TRY(check_descriptor(d));
    const bool ranked = !r.rank_spans.empty();
    if (ranked != r.spans.empty() || r.slot_bytes % width(d) || !r.slot_bytes)
      return bad("invalid parameter spans or slot length");
    if (ranked && (d.scope != "evk" || r.rank_spans.size() < 2 || r.rank_spans.size() > 64))
      return bad("invalid ranked EVK layout");
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    uint64_t peak = 0;
    for (size_t rank = 0; rank < (ranked ? r.rank_spans.size() : 1); ++rank) {
      const auto &spans = ranked ? r.rank_spans[rank] : r.spans;
      intervals.clear();
      uint64_t end = 0;
      for (auto [src, dst, n] : spans) {
        if (!n || src > d.byte_length || n > d.byte_length - src || dst > r.slot_bytes ||
            n > r.slot_bytes - dst)
          return bad("parameter span out of bounds");
        if ((src | dst | n) % width(d)) return bad("parameter span splits a physical element");
        if (ranked) {
          if (dst != end) return bad("ranked EVK spans must fill a compact prefix");
          end += n;
        } else {
          intervals.emplace_back(dst, dst + n);
        }
      }
      peak = std::max(peak, end);
      std::sort(intervals.begin(), intervals.end());
      for (size_t i = 1; i < intervals.size(); ++i)
        if (intervals[i - 1].second > intervals[i].first) return bad("overlapping parameter destinations");
    }
    if (ranked && peak != r.slot_bytes) return bad("incorrect ranked EVK slot length");
    return status();
  });
}

struct HefraParamStore::Impl {
  std::mutex catalog;
  std::map<Descriptor, Handle> entries;
  // Only logical entries and in-flight transfers own sources. Never share a
  // memory lease or infer file equivalence from just a path or content ID.
  using FileKey = std::tuple<dev_t, ino_t, std::string, uint64_t>;
  std::map<FileKey, std::weak_ptr<Source>> files;
  // Captured by submitted transfers; never capture the ParamStore itself.
  std::shared_ptr<Meters> meters = std::make_shared<Meters>();
  std::mutex producer;
  HalRuntime *runtime = nullptr;
  std::shared_ptr<Slab> slab;
  bool portable = false, failed = false;
  struct Rings {
    size_t chunk_bytes, depth;
    std::vector<size_t> next;
    std::vector<HefraFence> dma_fences;
    Rings(size_t ranks, size_t chunks, size_t bytes)
        : chunk_bytes(bytes), depth(chunks), next(ranks), dma_fences(ranks * chunks) {}
  } rings{0, 0, 0};
  std::optional<Rings> inference;
  std::unique_ptr<FileReaders> pool;

  HefraStatus insert(const Descriptor &d, Handle h, void (*release)(void *) = nullptr) {
    struct stat st{};
    PARAM_TRY(h->check_file_size(d.byte_length, &st));
    std::lock_guard<std::mutex> l(catalog);
    auto pos = entries.lower_bound(d);
    if (pos != entries.end() && pos->first == d) return invalid("duplicate immutable parameter mount");
    if (h->fd >= 0) {
      auto &file = files[{st.st_dev, st.st_ino, d.content_id, d.byte_length}];
      if (auto held = file.lock())
        h = std::move(held);
      else
        file = h;
    }
    entries.emplace_hint(pos, d, h);
    if (release) h->release = release; // adopt a memory lease only after insertion succeeded
    return status();
  }
  HefraStatus resolve(const Requirement &r, HefraBindingFormat binding, Handle &h) {
    PARAM_TRY(check_param_requirement(r));
    if (format(r.descriptor) != binding) return bad("kernel/parameter binding format mismatch");
    {
      std::lock_guard<std::mutex> l(catalog);
      const auto &d = r.descriptor;
      auto it = entries.lower_bound(d);
      if (it == entries.end() || !(it->first == d)) {
        // fields() orders by (scope, content_id) first. Preserve the distinction
        // between an incompatible descriptor and a missing content object.
        auto same_content = [&](const Descriptor &other) {
          return other.scope == d.scope && other.content_id == d.content_id;
        };
        if ((it != entries.end() && same_content(it->first)) ||
            (it != entries.begin() && same_content(std::prev(it)->first)))
          return bad("parameter manifest disagrees with plan descriptor");
        return status(HEFRA_STATUS_NOT_FOUND, "parameter is not mounted");
      }
      h = it->second;
    }
    return h->check_file_size(r.descriptor.byte_length);
  }
};
HefraParamStore::HefraParamStore() : impl_(std::make_unique<Impl>()) {}
HefraParamStore::~HefraParamStore() = default;

HefraStatus HefraParamStore::mount_file(const Descriptor &d, const char *path) {
  return checked([&] {
    Validating phase;
    if (!path || !*path) return invalid("missing deployment path");
    PARAM_TRY(check_descriptor(d));
    auto h = std::make_shared<Source>();
    h->fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (h->fd < 0) return io_error("open");
    return impl_->insert(d, std::move(h));
  });
}
HefraStatus HefraParamStore::mount_memory_entry(const Descriptor &d, const void *ptr, uint64_t bytes,
                                                bool pinned, void (*release)(void *), void *owner) {
  return checked([&] {
    Validating phase;
    if (!ptr || !release || bytes != d.byte_length ||
        bytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(ptr))
      return invalid("invalid immutable memory range or lease");
    PARAM_TRY(check_descriptor(d));
    auto h = std::make_shared<Source>();
    h->memory = static_cast<const uint8_t *>(ptr);
    h->pinned = pinned;
    h->owner = owner;
    return impl_->insert(d, std::move(h), release);
  });
}
HefraStatus HefraParamStore::validate(const Requirement &r, HefraBindingFormat binding) const {
  return checked([&] {
    Validating phase;
    Handle h;
    return impl_->resolve(r, binding, h);
  });
}
uint64_t HefraParamStore::file_bytes_read() const noexcept {
  return impl_->meters->file.load(std::memory_order_relaxed);
}
uint64_t HefraParamStore::validation_bytes_read() const noexcept {
  return impl_->meters->validation.load(std::memory_order_relaxed);
}
uint64_t HefraParamStore::h2d_bytes_submitted() const noexcept {
  return impl_->meters->h2d.load(std::memory_order_relaxed);
}
HefraStatus HefraParamStore::reserve_staging(HalRuntime &runtime, Device dev, size_t chunks, size_t bytes) {
  return reserve_rank_staging(runtime, std::move(dev), 1, chunks, bytes);
}
HefraStatus HefraParamStore::reserve_rank_staging(HalRuntime &runtime, Device dev, size_t ranks,
                                                 size_t chunks, size_t bytes, size_t initial_chunks,
                                                 size_t initial_bytes) {
  return checked([&] {
    if (!dev || !ranks || !chunks || !bytes || chunks > size_t(PTRDIFF_MAX) / bytes / ranks ||
        bool(initial_chunks) != bool(initial_bytes) ||
        (initial_chunks && initial_bytes > ranks * chunks * bytes / initial_chunks))
      return invalid("invalid staging capacity");
    auto &s = *impl_;
    std::lock_guard<std::mutex> l(s.producer);
    if (s.slab) return invalid("staging already reserved");
    Impl::Rings rings(ranks, chunks, bytes);
    std::optional<Impl::Rings> initial;
    if (initial_chunks) initial.emplace(1, initial_chunks, initial_bytes);
    auto slab = std::make_shared<Slab>();
    PARAM_TRY(slab->allocate(dev, ranks * chunks * bytes));
    s.slab = std::move(slab);
    if (initial) {
      s.rings = std::move(*initial);
      s.inference = std::move(rings);
    } else {
      s.rings = std::move(rings);
    }
    s.portable = dev->is_cuda();
    s.runtime = &runtime;
    return status();
  });
}
HefraStatus HefraParamStore::start_readers(size_t threads) {
  return checked([&] {
    auto &s = *impl_;
    std::lock_guard<std::mutex> lock(s.producer);
    const auto &target = s.inference ? *s.inference : s.rings;
    if (!s.slab || s.pool || !threads || threads > 64 || threads > target.dma_fences.size())
      return invalid("invalid staging reader count");
    if (s.inference) {
      // Repartitioning changes chunk boundaries. Retire every old DMA first.
      for (const auto &f : s.rings.dma_fences) PARAM_TRY(s.runtime->await(f));
    }
    auto pool = std::make_unique<FileReaders>();
    try {
      pool->start(threads);
    } catch (const std::system_error &) {
      return status(HEFRA_STATUS_UNSUPPORTED, "cannot create staging reader threads");
    }
    // No publication on partial thread creation: the shared layout remains usable.
    if (s.inference) {
      s.rings = std::move(*s.inference);
      s.inference.reset();
    }
    s.pool = std::move(pool);
    return status();
  });
}
void HefraParamStore::stop_readers() {
  std::lock_guard<std::mutex> lock(impl_->producer);
  impl_->pool.reset();
}
HefraStatus HefraParamStore::async_load_spans(Device dev, uint32_t queue, const Requirement &r,
                                              const HefraFence &wait, Buffer dst, HefraFence &out, size_t rank) {
  return checked([&] {
    if (!dev || !dst || dst->owner_device != dev || !(dst->usage_flags & HEFRA_BUFFER_USAGE_TRANSFER) ||
        r.slot_bytes > dst->byte_length)
      return invalid("invalid destination parameter slot");
    auto &s = *impl_;
    Handle h;
    PARAM_TRY(s.resolve(r, dst->format, h));
    if (!r.rank_spans.empty() && (rank >= r.rank_spans.size() || r.rank_spans[rank].empty()))
      return invalid("no EVK projection for this rank");
    const auto &spans = r.rank_spans.empty() ? r.spans : r.rank_spans[rank];
    if (!dev->is_cuda() && h->memory) {
      auto src = reinterpret_cast<uintptr_t>(h->memory),
           slot = reinterpret_cast<uintptr_t>(dst->device_ptr);
      // A tenant can also mount a host-mapped CPU allocation as a source.
      // Don't invalidate that mount via an alias of the destination buffer.
      for (const auto &span : spans) {
        auto off = slot + span.dst_byte_offset;
        if (off < src + r.descriptor.byte_length && src < off + span.byte_length)
          return invalid("destination aliases immutable parameter source");
      }
    }
    std::lock_guard<std::mutex> l(s.producer);
    auto &rings = s.rings;
    const size_t ring = rings.next.size() == 1 ? 0 : rank;
    if (!h->pinned && (!s.slab || ring >= rings.next.size() || (dev->is_cuda() && !s.portable)))
      return invalid("no suitable staging pool reserved");
    if (s.failed) return status(HEFRA_STATUS_DEVICE_ERROR, "failed parameter transfer: drain required");
    // Fail closed even for allocation failures between submissions. In
    // particular a driver submission failure need not provide a fence for a
    // partially enqueued DMA. The HAL ticket retains its source and slab.
    s.failed = true;
    if (h->pinned) {
      PARAM_TRY(submit(
          dev, queue, wait,
          [h, dst, spans, meters = s.meters](void *stream) {
            for (auto [src, off, n] : spans) {
              PARAM_TRY(transfer(stream, h->memory + src, dst, off, n, *meters));
            }
            return status();
          },
          out));
    } else {
      const HefraFence *dependency = &wait;
      for (auto [src, off, remaining] : spans) {
        while (remaining) {
          const size_t i = ring * rings.depth + rings.next[ring];
          const size_t n = std::min<uint64_t>(rings.chunk_bytes, remaining);
          auto &reader = rings.dma_fences[i];
          // Host-side refill, so a queue wait alone would NOT suffice. Await
          // only this chunk's previous reader, not the whole ring/device.
          {
            HEFRA_TRACE(profile::Span refill(profile::Kind::HostWait, "Staging reuse", i);)
            PARAM_TRY(s.runtime->await(reader));
          }
          uint8_t *p = s.slab->base + i * rings.chunk_bytes;
          std::shared_future<HefraStatus> filled;
          if (s.pool && !h->memory) {
            filled = s.pool->schedule(
                [h, slab = s.slab, meters = s.meters, offset = src, p, n HEFRA_TRACE(, trace = profile::current)] {
                  (void)slab;
                  HEFRA_TRACE(profile::Bind bind(trace);)
                  return h->read(offset, p, n, *meters, true);
                });
          } else {
            PARAM_TRY(h->read(src, p, n, *s.meters));
          }
          PARAM_TRY(submit(
              dev, queue, *dependency,
              [h, slab = s.slab, meters = s.meters, dst, p, dst_offset = off, n, filled](void *stream) {
                (void)h;
                (void)slab; // event-owned through completion/quarantine
                if (filled.valid()) {
                  HEFRA_TRACE(profile::Span refill(profile::Kind::HostWait, "Staging fill");)
                  PARAM_TRY(filled.get());
                }
                return transfer(stream, p, dst, dst_offset, n, *meters);
              },
              reader));
          rings.next[ring] = (rings.next[ring] + 1) % rings.depth;
          dependency = &reader; // same-queue FIFO after first dependency
          src += n;
          off += n;
          remaining -= n;
        }
      }
      out = *dependency;
    }
    s.failed = false;
    return status();
  });
}
#undef PARAM_TRY
} // namespace hefra::rt
