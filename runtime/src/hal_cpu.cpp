#include "hefra_rt/hal.h"
#include "../profiler/trace.h"
#include "hefra_rt/bundle.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <list>
#include <new>
#include <set>
#include <thread>

namespace hefra::rt {
namespace {
HefraStatus invalid(const char *msg) { return status(HEFRA_STATUS_INVALID_ARGUMENT, msg); }
HefraStatus malformed(const char *msg) { return status(HEFRA_STATUS_VERIFICATION_FAILED, msg); }
template<class F> HefraStatus checked(F &&f) noexcept {
  try { return f(); }
  catch (const std::bad_alloc &) { return status(HEFRA_STATUS_OUT_OF_MEMORY, "HAL host allocation failed"); }
  catch (const std::exception &e) { return status(HEFRA_STATUS_INTERNAL, e.what()); }
  catch (...) { return status(HEFRA_STATUS_INTERNAL, "exception in HAL operation"); }
}
bool power_of_two(uint32_t n) { return n && !(n & (n - 1)); }
unsigned element_bytes(uint32_t f) {
  switch (f) {
  case HEFRA_FORMAT_RAW_BYTES: return 1;
  case HEFRA_FORMAT_CANONICAL_U32_LE: case HEFRA_FORMAT_F32_LE: return 4;
  case HEFRA_FORMAT_CANONICAL_U64_LE: case HEFRA_FORMAT_I64_LE: case HEFRA_FORMAT_F64_LE: return 8;
  default: return 0;
  }
}
bool in_range(uint64_t size, uint64_t off, uint64_t bytes) { return off <= size && bytes <= size - off; }
uint64_t next_root_id() {
  static std::atomic<uint64_t> last{0};
  auto n = last.load(std::memory_order_relaxed);
  while (n != UINT64_MAX) {
    if (last.compare_exchange_weak(n, n + 1, std::memory_order_relaxed)) return n + 1;
  }
  return 0;
}
void *at(const Buffer &buffer, uint64_t offset) {
  // allocate checked base+root_length; all offsets passed here are within
  // the parent view. Use byte addresses (including for opaque CUDA pointers).
  return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(buffer->device_ptr) + offset);
}
HefraStatus aligned_allocate(uint64_t bytes, uint32_t alignment, void *&p) {
  if (posix_memalign(&p, std::max<size_t>(sizeof(void *), alignment), bytes) != 0)
    return status(HEFRA_STATUS_OUT_OF_MEMORY, "aligned host allocation failed");
  return status();
}

// A bounded device-local pool. Queue workers wait for their entire dispatch;
// no workgroup can outlive the ABI state or scratch passed to it. Jobs are
// constructed before the splice (no partial publication on allocation error).
class Workers {
  using Job = std::function<void(unsigned)>;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::list<Job> jobs_;
  std::vector<std::thread> threads_;
  bool stop_ = false;
  void loop(unsigned id) {
    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> l(mutex_);
        changed_.wait(l, [&] { return stop_ || !jobs_.empty(); });
        if (stop_) return;
        job = std::move(jobs_.front());
        jobs_.pop_front();
      }
      job(id);
    }
  }
  void shutdown() {
    { std::lock_guard<std::mutex> l(mutex_); stop_ = true; }
    changed_.notify_all();
    for (auto &t : threads_) t.join();
  }
public:
  Workers() {
    unsigned count = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    threads_.reserve(count);
    try { for (unsigned i = 0; i != count; ++i) threads_.emplace_back(&Workers::loop, this, i); }
    catch (...) { shutdown(); throw; }
  }
  ~Workers() { shutdown(); }
  template<class F> void parallel(uint64_t groups, F &&work) {
    const unsigned lanes = static_cast<unsigned>(std::min<uint64_t>(groups, threads_.size()));
    std::mutex m;
    std::condition_variable cv;
    unsigned remaining = lanes;
    std::list<Job> batch;
    for (unsigned i = 0; i != lanes; ++i) {
      batch.emplace_back([&, i](unsigned worker) {
        work(worker, i, lanes); // noexcept
        std::lock_guard<std::mutex> l(m);
        if (!--remaining) cv.notify_one();
      });
    }
    { std::lock_guard<std::mutex> l(mutex_); jobs_.splice(jobs_.end(), batch); }
    changed_.notify_all();
    std::unique_lock<std::mutex> l(m);
    cv.wait(l, [&] { return !remaining; });
  }
};

class CpuBackend final : public detail::Backend {
  std::once_flag started_;
  std::unique_ptr<Workers> workers_;
public:
  Workers &workers() {
    std::call_once(started_, [&] { workers_ = std::make_unique<Workers>(); });
    return *workers_;
  }
  bool cuda() const noexcept override { return false; }
  HefraStatus allocate(uint64_t bytes, uint32_t align, void *&p) override { return aligned_allocate(bytes, align, p); }
  void free(void *p) noexcept override { std::free(p); }
  HefraStatus copy(void *, void *dst, const void *src, uint64_t bytes) override {
    if (dst != src) std::memcpy(dst, src, bytes);
    return status();
  }
  HefraStatus fill(void *, void *dst, uint64_t bytes, uint64_t pattern) override {
    auto *p = static_cast<uint8_t *>(dst);
    for (; bytes >= 8; bytes -= 8, p += 8) std::memcpy(p, &pattern, 8);
    std::memcpy(p, &pattern, bytes);
    return status();
  }
  HefraStatus stream(std::unique_ptr<detail::NativeStream> &) override { return invalid("not a CUDA device"); }
  HefraStatus event(std::unique_ptr<detail::NativeEvent> &) override { return invalid("not a CUDA device"); }
};

template<class Meta>
HefraStatus contract(const Meta &m, const uint32_t (&fixed)[3], const std::vector<LengthRule> *lengths,
                     KernelContract &k) {
  if (!m.entry_name || !*m.entry_name || (lengths && lengths->size() != m.binding_count) ||
      (m.binding_count && (!m.binding_access || !m.binding_format || !m.binding_min_align)) ||
      (m.in_place_pair_count && !m.in_place_pairs)) return malformed("incomplete kernel contract");
  k.name = m.entry_name;
  k.constants = m.constant_count;
  std::copy_n(fixed, 3, k.fixed_block.begin());
  if (k.fixed_block != Dim3{} && (!fixed[0] || !fixed[1] || !fixed[2])) return malformed("partially fixed block size");
  for (uint32_t i = 0; i < m.binding_count; ++i) {
    if (lengths && (m.binding_format[i] != (*lengths)[i].format ||
                    ((*lengths)[i].multiplier && (*lengths)[i].index >= k.constants)))
      return malformed("plan/native binding format or length rule mismatch");
    if (m.binding_access[i] > HEFRA_BINDING_RW || !element_bytes(m.binding_format[i]) ||
        !power_of_two(m.binding_min_align[i]))
      return malformed("invalid binding contract");
    k.access.push_back(m.binding_access[i]);
    k.format.push_back(m.binding_format[i]);
    k.alignment.push_back(m.binding_min_align[i]);
  }
  if (lengths) k.lengths = *lengths;
  for (uint32_t i = 0; i < m.in_place_pair_count; ++i) {
    auto a = m.in_place_pairs[i][0], b = m.in_place_pairs[i][1];
    if (a >= k.access.size() || b >= k.access.size() || k.access[a] != HEFRA_BINDING_RO ||
        k.access[b] != HEFRA_BINDING_RW || k.format[a] != k.format[b]) return malformed("invalid (RO,RW) in-place pair");
    k.in_place.emplace_back(std::min(a,b), std::max(a,b));
  }
  std::sort(k.in_place.begin(), k.in_place.end());
  if (std::adjacent_find(k.in_place.begin(), k.in_place.end()) != k.in_place.end()) return malformed("duplicate in-place pair");
  return status();
}

bool product(const Dim3 &v, uint64_t &result) {
  result = 1;
  for (auto n : v) {
    if (!n || result > UINT64_MAX / n) return false;
    result *= n;
  }
  return true;
}
struct CpuEntry { HefraCpuKernelFn fn; uint32_t scratch_bytes, scratch_align; };
class CpuExecutable final : public HefraExecutable {
  std::vector<CpuEntry> entries_;
  std::shared_ptr<void> code_owner_;
public:
  CpuExecutable(Device d, std::vector<KernelContract> k, std::vector<CpuEntry> e, std::shared_ptr<void> owner)
    : HefraExecutable(std::move(d), std::move(k)), entries_(std::move(e)), code_owner_(std::move(owner)) {}
  HefraStatus validate_geometry(uint32_t ordinal, const Launch &l) const override {
    uint64_t n;
    if (ordinal >= kernels.size() || !product(l.grid, n) || !product(l.block, n) || l.shared ||
        (kernels[ordinal].fixed_block != Dim3{} && l.block != kernels[ordinal].fixed_block))
      return invalid("invalid CPU launch geometry");
    return status();
  }
  HefraStatus launch(void *, uint32_t ordinal, const Launch &l) const override {
    if (auto s = validate_geometry(ordinal, l); s.code) return s;
    if (l.pointers.size() != kernels[ordinal].access.size() || l.lengths.size() != l.pointers.size() ||
        l.constants.size() != kernels[ordinal].constants) return invalid("invalid CPU dispatch state");
    HefraCpuDispatchState ds{};
    ds.abi_version = HEFRA_DISPATCH_ABI_VERSION;
    ds.struct_size = sizeof(ds);
    std::copy_n(l.grid.data(), 3, ds.workgroup_count);
    std::copy_n(l.block.data(), 3, ds.workgroup_size);
    ds.binding_count = static_cast<uint32_t>(l.pointers.size());
    ds.constant_count = static_cast<uint32_t>(l.constants.size());
    ds.binding_ptrs = l.pointers.data(); ds.binding_lengths = l.lengths.data(); ds.constants = l.constants.data();
    const auto &e = entries_[ordinal];
    uint64_t groups;
    product(l.grid, groups);
    std::atomic<int32_t> first_error{0};
    auto work = [&](unsigned worker, unsigned lane, unsigned lanes) noexcept {
      auto s = checked([&] {
        HefraCpuWorkgroupState wg{};
        wg.struct_size = sizeof(wg); wg.worker_id = worker; wg.local_scratch_bytes = e.scratch_bytes;
        if (e.scratch_bytes) {
          if (auto alloc = aligned_allocate(e.scratch_bytes, e.scratch_align, wg.local_scratch); alloc.code) return alloc;
        }
        std::unique_ptr<void, decltype(&std::free)> scratch(wg.local_scratch, &std::free);
        for (uint64_t i = lane; !first_error.load(std::memory_order_relaxed);) {
          const uint64_t yz = i / l.grid[0];
          wg.workgroup_id[0] = uint32_t(i % l.grid[0]);
          wg.workgroup_id[1] = uint32_t(yz % l.grid[1]);
          wg.workgroup_id[2] = uint32_t(yz / l.grid[1]);
          const auto rc = e.fn(&ds, &wg);
          if (rc) return status(rc > 0 && rc <= HEFRA_STATUS_INTERNAL ? static_cast<HefraStatusCode>(rc)
                                                                     : HEFRA_STATUS_INTERNAL);
          if (groups - i <= lanes) break;
          i += lanes;
        }
        return status();
      });
      if (s.code) {
        int32_t ok = 0;
        first_error.compare_exchange_strong(ok, s.code, std::memory_order_relaxed);
      }
    };
    if (groups == 1) work(0, 0, 1);
    else static_cast<CpuBackend &>(*device->backend()).workers().parallel(groups, work);
    auto rc = first_error.load();
    return status(static_cast<HefraStatusCode>(rc), rc ? "CPU workgroup failed" : "");
  }
};
} // namespace

std::shared_ptr<detail::Backend> detail::make_cpu_backend() { return std::make_shared<CpuBackend>(); }
HefraStatus detail::read_contract(const HefraCudaKernelMeta &m, const std::vector<LengthRule> *lengths, KernelContract &out) {
  KernelContract k;
  if (auto s = contract(m, m.fixed_block_dim, lengths, k); s.code) return s;
  k.max_shared = m.max_dynamic_shared_bytes;
  out = std::move(k);
  return status();
}

// A null rules pointer is exclusive to HDS1: invariant native contracts here,
// call-site length rules at record time. Empty legacy sidecars still fail closed.
static HefraStatus link_cpu_table(Device dev, const HefraCpuExportTable *table, uint64_t target_hash,
                                  const LengthRules *rules, Executable &out, std::shared_ptr<void> owner) {
  if (!dev || dev->is_cuda() || !table) return invalid("expected CPU device and export table");
  if (table->abi_version != HEFRA_DISPATCH_ABI_VERSION || table->struct_size != sizeof(*table) || table->reserved ||
      !table->kernel_count || !table->kernels ||
      (rules ? rules->size() != table->kernel_count : table->kernel_count > 16384))
    return malformed("invalid CPU export table");
  if (target_hash != table->target_triple_hash) return status(HEFRA_STATUS_UNSUPPORTED, "CPU triple/ISA fingerprint mismatch");
  return checked([&] {
    std::vector<KernelContract> ks(table->kernel_count);
    std::vector<CpuEntry> es;
    std::set<std::string> names;
    for (uint32_t i = 0; i != table->kernel_count; ++i) {
      const auto &m = table->kernels[i];
      if (!m.fn || ((m.local_scratch_bytes || m.local_scratch_align) && !power_of_two(m.local_scratch_align)))
        return malformed("invalid CPU function or scratch contract");
      if (!rules && (m.binding_count > 4096 || m.constant_count > 64))
        return malformed("CPU export exceeds HDS1 arity bounds");
      if (auto s = contract(m, m.expected_block_dim, rules ? &(*rules)[i] : nullptr, ks[i]); s.code) return s;
      uint64_t threads;
      if (ks[i].fixed_block != Dim3{} && !product(ks[i].fixed_block, threads))
        return malformed("invalid fixed block dimensions");
      ks[i].cpu_local_scratch_bytes = m.local_scratch_bytes;
      if (!names.insert(ks[i].name).second) return malformed("duplicate CPU entry");
      es.push_back({m.fn, m.local_scratch_bytes, m.local_scratch_align});
    }
    out = std::make_shared<CpuExecutable>(std::move(dev), std::move(ks), std::move(es), std::move(owner));
    return status();
  });
}

HefraStatus load_cpu_table(Device dev, const HefraCpuExportTable *table, uint64_t hash,
                           const LengthRules &rules, Executable &out, std::shared_ptr<void> owner) {
  return link_cpu_table(std::move(dev), table, hash, &rules, out, std::move(owner));
}
static HefraStatus link_cpu_dso(Device dev, const char *path, uint64_t hash, const LengthRules *rules, Executable &out) {
  if (!dev || dev->is_cuda() || !path || !*path) return invalid("expected trusted CPU DSO path");
  return checked([&] {
    void *p = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!p) return status(HEFRA_STATUS_NOT_FOUND, dlerror());
    std::shared_ptr<void> owner(p, dlclose);
    dlerror();
    auto query = reinterpret_cast<HefraCpuQueryLibraryFn>(dlsym(p, HEFRA_CPU_DSO_QUERY_SYMBOL));
    const char *error = dlerror();
    if (error || !query) return status(HEFRA_STATUS_NOT_FOUND, error ? error : "missing CPU query function");
    return link_cpu_table(std::move(dev), query(), hash, rules, out, std::move(owner));
  });
}
HefraStatus load_cpu_dso(Device dev, const char *path, uint64_t hash, const LengthRules &rules, Executable &out) {
  return link_cpu_dso(std::move(dev), path, hash, &rules, out);
}
HefraStatus load_scheduled_cpu_dso(Device dev, const char *path, uint64_t hash, Executable &out) {
  return link_cpu_dso(std::move(dev), path, hash, nullptr, out);
}
#if !defined(HEFRA_ENABLE_CUDA) || !HEFRA_ENABLE_CUDA
HefraStatus load_scheduled_cuda_cubin(Device, const void *, size_t, const HefraCudaKernelMeta *, uint32_t, Executable &) {
  return status(HEFRA_STATUS_UNSUPPORTED, "CUDA backend not enabled");
}
HefraStatus load_cuda_cubin(Device, const void *, size_t, const HefraCudaKernelMeta *, uint32_t, const LengthRules &, Executable &) {
  return status(HEFRA_STATUS_UNSUPPORTED, "CUDA backend not enabled");
}
#endif

HefraBuffer::HefraBuffer(uint64_t id, uint64_t offset, uint64_t bytes, uint32_t usage, HefraBindingFormat type,
                         Device owner, void *ptr, std::shared_ptr<void> allocation, Root root)
    : HefraVmRefBase(HEFRA_REF_BUFFER, [](HefraVmRef *p) noexcept { delete static_cast<HefraBuffer *>(p); }),
      root_alloc_id(id), checked_abs_offset(offset), byte_length(bytes), usage_flags(usage), format(type),
      owner_device(std::move(owner)), device_ptr(ptr), allocation_(std::move(allocation)), root_(std::move(root)) {}

HefraStatus HefraDevice::allocate(uint64_t bytes, uint32_t alignment, uint32_t usage, HefraBindingFormat type, Buffer &out) {
  constexpr uint32_t known = HEFRA_BUFFER_USAGE_TRANSFER | HEFRA_BUFFER_USAGE_DISPATCH_RO | HEFRA_BUFFER_USAGE_DISPATCH_RW |
                             HEFRA_BUFFER_USAGE_HOST_MAP | HEFRA_BUFFER_USAGE_COLLECTIVE;
  auto width = element_bytes(type);
  if (!bytes || !width || bytes % width || !power_of_two(alignment) || !usage || (usage & ~known))
    return invalid("invalid buffer size, format, alignment or usage");
  if (is_cuda() && (usage & HEFRA_BUFFER_USAGE_HOST_MAP)) return invalid("device memory is not host-mappable");
  return checked([&] {
    auto owner = shared_from_this();
    uint64_t id = next_root_id();
    if (!id) return status(HEFRA_STATUS_INTERNAL, "root allocation IDs exhausted");
    void *ptr = nullptr;
    if (auto s = backend_->allocate(bytes, std::max(alignment,width), ptr); s.code) return s;
    ++live_;
    // shared_ptr runs the deleter even if allocating its control block fails.
    std::shared_ptr<void> allocation(ptr, [owner](void *p) { owner->backend_->free(p); --owner->live_; });
    auto addr = reinterpret_cast<uintptr_t>(ptr);
    if (!addr || addr % alignment || bytes > UINTPTR_MAX - addr) return invalid("invalid root allocation address");
    out = Buffer::adopt(new HefraBuffer(id, 0, bytes, usage, type, owner, ptr, std::move(allocation)));
    return status();
  });
}
HefraStatus HefraBuffer::subspan(uint64_t off, uint64_t bytes, Buffer &out) const { return subspan(off, bytes, format, out); }
HefraStatus HefraBuffer::subspan(uint64_t off, uint64_t bytes, HefraBindingFormat type, Buffer &out) const {
  auto width = element_bytes(type);
  if (!width || (format != HEFRA_FORMAT_RAW_BYTES && type != format) || !in_range(byte_length, off, bytes))
    return invalid("invalid subspan range or type");
  auto addr = reinterpret_cast<uintptr_t>(device_ptr) + off;
  if (addr % width || bytes % width) return invalid("subspan splits a physical element");
  return checked([&] {
    out = Buffer::adopt(new HefraBuffer(root_alloc_id, checked_abs_offset + off, bytes, usage_flags, type, owner_device,
                                        reinterpret_cast<void *>(addr), {}, root_ ? root_ : Root::retain(this)));
    return status();
  });
}

HefraStatus HefraCommandBuffer::begin() {
  std::lock_guard<std::mutex> l(mutex_);
  if (!device_ || state_ != State::Init) return invalid("begin requires an initialized command buffer");
  state_ = State::Recording;
  return status();
}
HefraStatus HefraCommandBuffer::callback(QueueCallback fn) {
  std::lock_guard<std::mutex> l(mutex_);
  if (state_ != State::Recording || !fn) return invalid("callback requires recording state and nonempty function");
  return checked([&] { commands_.push_back(std::move(fn)); return status(); });
}
HefraStatus HefraCommandBuffer::finalize() {
  std::lock_guard<std::mutex> l(mutex_);
  if (state_ != State::Recording) return invalid("finalize requires recording state");
  state_ = State::Finalized;
  return status();
}
HefraStatus HefraCommandBuffer::take(const Device &dev, QueueCallback &out) {
  std::lock_guard<std::mutex> l(mutex_);
  if (state_ != State::Finalized || dev != device_) return invalid("submission requires finalized commands for this device");
  return checked([&] {
    auto ops = std::make_shared<std::vector<QueueCallback>>();
    out = [ops](void *stream) {
      for (const auto &op : *ops) if (auto s = op(stream); s.code) return s;
      return status();
    };
    ops->swap(commands_);
    state_ = State::Submitted;
    return status();
  });
}
HefraStatus HefraCommandBuffer::copy_buffer(Buffer src, uint64_t so, Buffer dst, uint64_t d, uint64_t bytes) {
  if (!src || !dst || src->owner_device != device_ || dst->owner_device != device_ ||
      !(src->usage_flags & dst->usage_flags & HEFRA_BUFFER_USAGE_TRANSFER) ||
      !in_range(src->byte_length, so, bytes) || !in_range(dst->byte_length, d, bytes)) return invalid("invalid copy spans");
  const auto a = so + src->checked_abs_offset, b = d + dst->checked_abs_offset;
  if (src->root_alloc_id == dst->root_alloc_id && a != b && (a < b ? b - a : a - b) < bytes)
    return invalid("overlapping copy spans");
  return checked([&] { return callback([=](void *stream) {
    HEFRA_TRACE(profile::Activity activity(profile::Kind::Copy, stream ? "D2D" : "CPU copy",
                                          a == b ? 0 : bytes, profile::host, profile::host);)
    auto st = src->owner_device->backend()->copy(stream, at(dst,d), at(src,so), bytes);
    HEFRA_TRACE(if (st.code) activity.failed();)
    return st;
  }); });
}
HefraStatus HefraCommandBuffer::fill_buffer(Buffer dst, uint64_t off, uint64_t bytes, uint64_t pattern) {
  if (!dst || dst->owner_device != device_ || !(dst->usage_flags & HEFRA_BUFFER_USAGE_TRANSFER) ||
      !in_range(dst->byte_length, off, bytes)) return invalid("invalid fill span");
  return checked([&] { return callback([=](void *stream) {
    // A nonuniform CUDA fill may expand to several ordered D2D copies.
    HEFRA_TRACE(profile::Activity activity(profile::Kind::Fill, "Fill", bytes);)
    return dst->owner_device->backend()->fill(stream, at(dst,off), bytes, pattern);
  }); });
}

HefraStatus HefraCommandBuffer::dispatch(Executable exe, uint32_t ordinal, Dim3 grid, Dim3 block, uint32_t shared,
                                         const std::vector<HefraBindingSpan> &bindings, const std::vector<uint64_t> &constants) {
  if (!exe || device_ != exe->device || ordinal >= exe->kernels.size()) return invalid("invalid executable or entry");
  const auto &k = exe->kernels[ordinal];
  if (bindings.size() != k.access.size() || constants.size() != k.constants) return invalid("wrong dispatch arity");
  return checked([&] {
    Launch launch{grid, block, shared, {}, {}, constants};
    if (auto s = exe->validate_geometry(ordinal, launch); s.code) return s;
    std::vector<uint64_t> absolute;
    for (size_t i = 0; i != bindings.size(); ++i) {
      const auto &b = bindings[i];
      uint32_t usage = k.access[i] == HEFRA_BINDING_RW ? HEFRA_BUFFER_USAGE_DISPATCH_RW : HEFRA_BUFFER_USAGE_DISPATCH_RO;
      if (!b.buffer || b.buffer->owner_device != device_ || !(b.buffer->usage_flags & usage) ||
          b.buffer->format != k.format[i] || !in_range(b.buffer->byte_length,b.offset,b.length))
        return invalid("binding device, access, format or range mismatch");
      if (!k.lengths.empty()) { // legacy per-kernel rules; HDS1 rules live on the site
        const auto &r = k.lengths[i];
        if (!covers_binding_minimum(b.length, r.base, r.multiplier, r.multiplier ? constants[r.index] : 0))
          return invalid("binding below required byte length");
      }
      auto ptr = at(b.buffer, b.offset);
      unsigned width = element_bytes(k.format[i]);
      if (reinterpret_cast<uintptr_t>(ptr) % std::max(width,k.alignment[i]) || b.length % width)
        return invalid("binding alignment or element size mismatch");
      absolute.push_back(b.buffer->checked_abs_offset + b.offset);
      for (size_t j = 0; j < i; ++j) {
        const auto &other = bindings[j];
        if (b.buffer->root_alloc_id != other.buffer->root_alloc_id || (!k.access[i] && !k.access[j]) ||
            !b.length || !other.length || absolute[i] >= absolute[j] + other.length || absolute[j] >= absolute[i] + b.length) continue;
        if (absolute[i] == absolute[j] && b.length == other.length && i <= UINT16_MAX &&
            std::binary_search(k.in_place.begin(), k.in_place.end(), std::make_pair(uint16_t(j), uint16_t(i)))) continue;
        return invalid("undeclared or partial writable binding overlap");
      }
      launch.pointers.push_back(ptr); launch.lengths.push_back(b.length);
    }
    // Binding handles (not just the ABI pointer slots) and code live in the
    // command's captures. Even a caller discarding its signal cannot unpin them.
    return callback([exe = std::move(exe), ordinal, launch = std::move(launch), retained = bindings
                     HEFRA_TRACE(, site = profile::recording_site)](void *stream) {
      (void)retained;
      HEFRA_TRACE(profile::Activity activity(profile::Kind::Launch, stream ? "Kernel launch" : "CPU kernel",
                                            ordinal, site);)
      return exe->launch(stream, ordinal, launch);
    });
  });
}
} // namespace hefra::rt
