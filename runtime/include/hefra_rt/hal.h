// Internal C++ HAL. Only the declarations in runtime.h cross the kernel ABI.
#ifndef HEFRA_RT_HAL_H
#define HEFRA_RT_HAL_H
#include "hefra_rt/vm.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace hefra::rt {
inline HefraStatus status(HefraStatusCode code = HEFRA_STATUS_OK, const char *msg = "") noexcept {
  HefraStatus s{}; s.code = code; std::snprintf(s.message, sizeof(s.message), "%s", msg); return s;
}
enum HefraBufferUsage : uint32_t {
  HEFRA_BUFFER_USAGE_TRANSFER = 1u << 0, HEFRA_BUFFER_USAGE_DISPATCH_RO = 1u << 1,
  HEFRA_BUFFER_USAGE_DISPATCH_RW = 1u << 2, HEFRA_BUFFER_USAGE_HOST_MAP = 1u << 3,
  HEFRA_BUFFER_USAGE_COLLECTIVE = 1u << 4
};
using Dim3 = std::array<uint32_t, 3>;
class HefraDevice;
class HefraBuffer;
class HefraExecutable;
class HefraCommandBuffer;
using Device = std::shared_ptr<HefraDevice>;
namespace detail {
// One VM strong reference per handle, including command captures and subspan
// roots. adopt consumes a +1; retain starts from a borrowed, live pointer.
template<class T> class VmRefPtr {
  T *ptr_ = nullptr;
  explicit VmRefPtr(T *p) noexcept : ptr_(p) {}
  // VM reference counting is logically const even for an immutable root.
  HefraVmRef *ref() const noexcept { return const_cast<HefraVmRef *>(static_cast<const HefraVmRef *>(ptr_)); }
public:
  VmRefPtr(std::nullptr_t = nullptr) noexcept {}
  static VmRefPtr adopt(T *p) noexcept { return VmRefPtr(p); }
  static VmRefPtr retain(T *p) noexcept {
    VmRefPtr result(p);
    hefra_vm_ref_retain(result.ref());
    return result;
  }
  VmRefPtr(const VmRefPtr &p) noexcept : ptr_(p.ptr_) { hefra_vm_ref_retain(ref()); }
  VmRefPtr(VmRefPtr &&p) noexcept : ptr_(std::exchange(p.ptr_, nullptr)) {}
  ~VmRefPtr() { hefra_vm_ref_release(ref()); }
  VmRefPtr &operator=(VmRefPtr p) noexcept { swap(p); return *this; }
  void swap(VmRefPtr &p) noexcept { std::swap(ptr_, p.ptr_); }
  void reset() noexcept { VmRefPtr{}.swap(*this); }
  T *get() const noexcept { return ptr_; }
  T *operator->() const noexcept { return ptr_; }
  T &operator*() const noexcept { return *ptr_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }
  friend bool operator==(const VmRefPtr &a, const VmRefPtr &b) noexcept { return a.ptr_ == b.ptr_; }
  friend bool operator!=(const VmRefPtr &a, const VmRefPtr &b) noexcept { return !(a == b); }
};
} // namespace detail
using Buffer = detail::VmRefPtr<HefraBuffer>;
using Executable = std::shared_ptr<HefraExecutable>;
using CommandBuffer = std::shared_ptr<HefraCommandBuffer>;
struct HefraBindingSpan { Buffer buffer; uint64_t offset, length; };
// A sidecar may require base + multiplier * constants[index] bytes. With
// multiplier == 0 the minimum is static. Arithmetic is checked at record time.
struct LengthRule {
  uint64_t base = 0, multiplier = 0;
  uint32_t index = 0;
  // Physical type of the plan operand, checked against each native export at link time.
  HefraBindingFormat format = HEFRA_FORMAT_RAW_BYTES;
};
using LengthRules = std::vector<std::vector<LengthRule>>; // entry then binding
struct KernelContract {
  std::string name;
  std::vector<uint8_t> access, format;
  std::vector<uint32_t> alignment;
  std::vector<LengthRule> lengths;
  std::vector<std::pair<uint16_t,uint16_t>> in_place;
  uint32_t constants = 0, max_shared = 0, cpu_local_scratch_bytes = 0;
  Dim3 fixed_block{};
};
struct Launch {
  Dim3 grid, block;
  uint32_t shared;
  std::vector<void*> pointers;
  std::vector<uint64_t> lengths, constants;
};
// Internal callbacks run on a CPU queue worker or enqueue on the indicated
// CUDA stream (with its context current). Never retain the stream or re-enter
// the scheduler here. Capture owning handles by value; captures live until
// hardware completion, not just until this function returns.
using QueueCallback = std::function<HefraStatus(void *native_stream)>;
namespace detail {
struct NativeEvent {
  virtual ~NativeEvent() = default;
  virtual HefraStatus query(bool &ready) = 0;
  virtual HefraStatus synchronize() = 0;
};
struct NativeStream {
  virtual ~NativeStream() = default;
  virtual HefraStatus wait(NativeEvent &) = 0;
  virtual HefraStatus enqueue(const QueueCallback &) = 0;
  virtual HefraStatus record(NativeEvent &) = 0;
  virtual HefraStatus synchronize() = 0;
};
struct Backend {
  virtual ~Backend() = default;
  virtual bool cuda() const noexcept = 0;
  // Borrowed while the device (and hence its primary-context retain) is live.
  virtual void *cuda_context() const noexcept { return nullptr; }
  virtual HefraStatus allocate(uint64_t bytes, uint32_t alignment, void *&ptr) = 0;
  virtual void free(void *ptr) noexcept = 0;
  virtual HefraStatus copy(void *stream, void *dst, const void *src, uint64_t bytes) = 0;
  virtual HefraStatus fill(void *stream, void *dst, uint64_t bytes, uint64_t pattern) = 0;
  // CPU queues/events are implemented by the scheduler, not by Backend.
  virtual HefraStatus stream(std::unique_ptr<NativeStream> &) = 0;
  virtual HefraStatus event(std::unique_ptr<NativeEvent> &) = 0;
};
class Scheduler;
HefraStatus make_cuda_backend(int ordinal, std::shared_ptr<Backend> &out);
HefraStatus read_contract(const HefraCudaKernelMeta &, const std::vector<LengthRule> *, KernelContract &);
} // namespace detail
class HefraBuffer final : public HefraVmRefBase {
public:
  const uint64_t root_alloc_id, checked_abs_offset, byte_length;
  const uint32_t usage_flags;
  const HefraBindingFormat format;
  const Device owner_device;
  void *const device_ptr;
  HefraStatus subspan(uint64_t offset, uint64_t length, Buffer &out) const;
  // Type a region of a raw arena; a typed buffer cannot be reinterpreted.
  HefraStatus subspan(uint64_t offset, uint64_t length, HefraBindingFormat type, Buffer &out) const;
  HefraBuffer(const HefraBuffer &) = delete;
private:
  friend class HefraDevice;
  using Root = detail::VmRefPtr<const HefraBuffer>;
  ~HefraBuffer() = default; // destroyed only by the VM's final release
  HefraBuffer(uint64_t id, uint64_t offset, uint64_t bytes, uint32_t usage,
              HefraBindingFormat type, Device owner, void *ptr, std::shared_ptr<void> allocation,
              Root root = {});
  const std::shared_ptr<void> allocation_; // only the root owns the backend allocation
  const Root root_; // flattened even for nested subspans
};
class HefraExecutable {
public:
  virtual ~HefraExecutable() = default;
  const Device device;
  const std::vector<KernelContract> kernels;
protected:
  friend class HefraCommandBuffer;  // all dispatch goes through span/alias validation
  virtual HefraStatus validate_geometry(uint32_t ordinal, const Launch &) const = 0;
  virtual HefraStatus launch(void *stream, uint32_t ordinal, const Launch &) const = 0;
  HefraExecutable(Device dev, std::vector<KernelContract> meta) : device(std::move(dev)), kernels(std::move(meta)) {}
};
// target_hash is the already probed/validated deployment CPU triple/ISA
// fingerprint. DSO loader resolves the query symbol against that handle only.
HefraStatus load_cpu_table(Device, const HefraCpuExportTable *, uint64_t target_hash,
                           const LengthRules &, Executable &, std::shared_ptr<void> code_owner = {});
HefraStatus load_cpu_dso(Device, const char *trusted_path, uint64_t target_hash, const LengthRules &, Executable &);
HefraStatus load_cuda_cubin(Device, const void *image, size_t bytes, const HefraCudaKernelMeta *entries,
                            uint32_t entry_count, const LengthRules &, Executable &);
class HefraCommandBuffer {
public:
  explicit HefraCommandBuffer(Device device) : device_(std::move(device)) {}
  HefraStatus begin();
  HefraStatus dispatch(Executable, uint32_t ordinal, Dim3 grid, Dim3 block, uint32_t shared,
                       const std::vector<HefraBindingSpan> &, const std::vector<uint64_t> &constants);
  HefraStatus copy_buffer(Buffer src, uint64_t src_off, Buffer dst, uint64_t dst_off, uint64_t bytes);
  HefraStatus fill_buffer(Buffer dst, uint64_t dst_off, uint64_t bytes, uint64_t pattern);
  HefraStatus callback(QueueCallback);
  HefraStatus finalize();
private:
  friend class detail::Scheduler;
  // Atomically consumes finalized commands; releases all captures from the
  // now-spent shell even if its caller keeps a reference to it indefinitely.
  HefraStatus take(const Device &, QueueCallback &out);
  enum class State { Init, Recording, Finalized, Submitted } state_ = State::Init;
  Device device_;
  std::mutex mutex_;
  std::vector<QueueCallback> commands_;
};
class HefraFence {
public:
  using Point = std::pair<uint32_t,uint64_t>;
  uint64_t instance_id() const noexcept { return id_; }
  const std::vector<Point> &points() const noexcept { return points_; }
private:
  friend class detail::Scheduler;
  friend HefraStatus fence_join(const HefraFence &, const HefraFence &, HefraFence &);
  uint64_t id_ = 0; // default constructed fence is the empty wait
  std::vector<Point> points_;
};
HefraStatus fence_join(const HefraFence &, const HefraFence &, HefraFence &);
class HefraDevice : public std::enable_shared_from_this<HefraDevice> {
public:
  bool is_cuda() const noexcept { return backend_->cuda(); }
  const std::shared_ptr<detail::Backend> &backend() const noexcept { return backend_; }
  size_t live_allocs() const noexcept { return live_.load(); }
  HefraStatus allocate(uint64_t bytes, uint32_t alignment, uint32_t usage, HefraBindingFormat, Buffer &out);
  HefraStatus queue_execute(uint32_t queue_idx, const HefraFence &wait, CommandBuffer cb, HefraFence &signal);
private:
  friend class HalRuntime;
  friend class detail::Scheduler;
  HefraDevice(std::shared_ptr<detail::Backend> b) : backend_(std::move(b)) {}
  std::shared_ptr<detail::Backend> backend_;
  std::atomic<size_t> live_{0};
  std::weak_ptr<detail::Scheduler> scheduler_;
  std::vector<uint32_t> queue_ids_;
};
struct QueueTarget { Device device; uint32_t queue_idx; HefraFence wait; };
// Internal collective provider: called once, after ALL waits and before ANY
// signals. Enqueue on each borrowed stream via NativeStream::enqueue (context
// current), and return only after the complete group is in-stream. Capture
// all rank buffers and channel owners by value. abort must be nonthrowing;
// neither callback may reenter the scheduler.
using GroupEnqueue = std::function<HefraStatus(const std::vector<detail::NativeStream *> &)>;
// In PerQueue mode each installed queue has its own event_capacity slots;
// otherwise all queues share event_capacity slots. Zero capacity rejects
// submissions without waiting. pool_free() reports the total available slots.
enum class EventPoolMode { Global, PerQueue };
// The runtime owns the event pool and progress engine. Its destructor stops
// admission and drains; surviving output allocations still own their backend.
class HalRuntime {
public:
  explicit HalRuntime(size_t event_capacity); // shared global pool
  HalRuntime(size_t event_capacity, EventPoolMode mode);
  ~HalRuntime();
  HalRuntime(const HalRuntime &) = delete;
  HalRuntime &operator=(const HalRuntime &) = delete;
  HefraStatus cpu_device(uint32_t queue_count, Device &out);
  HefraStatus cuda_device(int ordinal, uint32_t queue_count, Device &out);
  // Session-only opt-in after initialization/drain. From then on, submissions
  // return issued points; await/drain also report deferred submission failures.
  // The last queue of each device, if private, is exclusively for groups.
  HefraStatus start_cuda_workers(const std::vector<Device> &devices, bool private_comm);
  // submitted runs once after all records succeed, before publication. Like
  // abort it must not throw or call back into the scheduler.
  HefraStatus queue_execute_group(const std::vector<QueueTarget> &, GroupEnqueue,
                                  std::function<void()> abort, std::vector<HefraFence> &signals,
                                  std::function<void()> submitted = {});
  HefraStatus await(const HefraFence &);
  HefraStatus drain();
  // Session owner only: stop admission, drain and join before channel teardown.
  HefraStatus close();
  size_t pool_free() const;
  // Backend registration (also used by in-process backend fixtures).
  HefraStatus add(std::shared_ptr<detail::Backend>, uint32_t queue_count, Device &out);
private:
  std::shared_ptr<detail::Scheduler> scheduler_;
};
namespace detail { std::shared_ptr<Backend> make_cpu_backend(); }
} // namespace hefra::rt
#endif
