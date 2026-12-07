#include "hefra_rt/hal.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <map>
#include <stdexcept>
#include <thread>

namespace hefra::rt {
namespace {
// In particular, translate exceptions from a user callback even if it has
// already enqueued work. The caller must treat that case as a device failure.
template<class F> HefraStatus checked(F &&f) noexcept {
  try { return f(); }
  catch (const std::bad_alloc &) { return status(HEFRA_STATUS_OUT_OF_MEMORY, "HAL allocation failed"); }
  catch (const std::exception &e) { return status(HEFRA_STATUS_INTERNAL, e.what()); }
  catch (...) { return status(HEFRA_STATUS_INTERNAL, "HAL operation threw"); }
}

uint64_t instance_id() {
  static std::atomic<uint64_t> last{0};
  uint64_t n = last.load(std::memory_order_relaxed);
  for (;;) {
    if (n == UINT64_MAX) throw std::overflow_error("HAL runtime IDs exhausted");
    if (last.compare_exchange_weak(n, n + 1, std::memory_order_relaxed)) return n + 1;
  }
}
}

HefraStatus fence_join(const HefraFence &a, const HefraFence &b, HefraFence &out) {
  if (a.id_ && b.id_ && a.id_ != b.id_)
    return status(HEFRA_STATUS_INVALID_ARGUMENT, "cannot join fences from different runtimes");
  return checked([&] {
    HefraFence f;
    f.id_ = a.id_ ? a.id_ : b.id_;
    auto i = a.points_.begin(), j = b.points_.begin();
    while (i != a.points_.end() || j != b.points_.end()) {
      if (j == b.points_.end() || (i != a.points_.end() && i->first < j->first))
        f.points_.push_back(*i++);
      else if (i == a.points_.end() || j->first < i->first)
        f.points_.push_back(*j++);
      else {
        f.points_.emplace_back(i->first, std::max(i->second, j->second));
        ++i; ++j;
      }
    }
    out = std::move(f); // also supports aliasing either input
    return status();
  });
}

namespace detail {
class Scheduler : public std::enable_shared_from_this<Scheduler> {
  struct Queue;
  struct Group {
    GroupEnqueue enqueue;
    std::function<void()> abort;
    bool aborted = false; // submitter before publication, then solely the progress thread
    void cancel() noexcept {
      if (!aborted) { aborted = true; abort(); }
    }
  };
  struct Slot {
    std::shared_ptr<Group> group;
    // The native handle survives reuse on its creating backend. Change the
    // backend only on an exclusive reservation, destroying the old event first.
    std::shared_ptr<Backend> event_owner;
    std::unique_ptr<NativeEvent> event;
    Queue *queue = nullptr;
    uint64_t epoch = 0, generation = 0; // diagnostic tags, never a substitute for pins
    size_t pins = 0;
    bool retired = true, needs_sync = false;
    QueueCallback commands;
    std::vector<Slot *> upstream;
  };

  struct Pool {
    std::vector<Slot> slots; // fixed addresses; free never grows beyond capacity
    std::vector<Slot *> free;
    explicit Pool(size_t capacity) : slots(capacity) {
      free.reserve(capacity);
      for (Slot &slot : slots) free.push_back(&slot);
    }
    Pool(const Pool &) = delete;
  };
  using Pending = std::map<uint64_t, Slot *>;
  struct Queue {
    std::shared_ptr<Backend> backend;
    std::unique_ptr<NativeStream> stream; // null for CPU
    std::mutex submit;
    uint64_t published = 0, completed = 0;
    Pending pending;
    std::thread worker;
    Pool local;
    explicit Queue(size_t capacity) : local(capacity) {}
  };

  const uint64_t id_ = instance_id();
  const size_t capacity_;
  const bool per_queue_;
  // Shared *metadata* lock: pin vs detach is atomic on every source. Never
  // held over a driver call, a callback, releasing captures, or acquiring a
  // submit lock. Queue::submit exclusively orders just one destination stream.
  mutable std::mutex mu_;
  std::condition_variable changed_;
  std::vector<std::unique_ptr<Queue>> queues_; // append-only; queue addresses stable
  Pool global_;
  size_t submitters_ = 0, unsettled_ = 0, gpu_pending_ = 0;
  bool closed_ = false, stop_ = false;
  HefraStatus error_ = status();
  // Only set when even stream synchronization fails. In that case there is no
  // proof that DMA stopped. Keep the context/streams/events, affected commands
  // and their pins alive for process lifetime rather than freeing live memory.
  std::shared_ptr<Scheduler> quarantine_;
  std::thread progress_;

  void fail_locked(HefraStatus err) {
    if (!error_.code) error_ = err;
    changed_.notify_all();
  }
  struct Admission {
    Scheduler *s = nullptr;
    ~Admission() {
      if (s) {
        std::lock_guard<std::mutex> l(s->mu_);
        --s->submitters_;
        s->changed_.notify_all();
      }
    }
  };
  HefraStatus admit(Admission &a) {
    std::lock_guard<std::mutex> l(mu_);
    if (error_.code) return error_;
    if (closed_) return status(HEFRA_STATUS_DEVICE_ERROR, "runtime is closed");
    ++submitters_;
    a.s = this;
    return status();
  }

  struct Reservation {
    Scheduler &s;
    Slot *slot = nullptr;
    explicit Reservation(Scheduler &s) : s(s) {}
    Reservation(const Reservation &) = delete;
    Reservation(Reservation &&r) noexcept : s(r.s), slot(std::exchange(r.slot, nullptr)) {}
    ~Reservation() { // unpublished, definitely not enqueued
      if (slot) s.release(*slot, slot->commands, slot->upstream);
    }
  };
  Pool &pool_for(Queue &q) { return per_queue_ ? q.local : global_; }
  // Each destination occurs at most once (validated by group_execute).
  bool fits(size_t count) const { return per_queue_ ? capacity_ != 0 : count <= capacity_; }
  HefraStatus reserve(Queue *const *queues, Reservation *rs, size_t count) {
    if (!fits(count)) return status(HEFRA_STATUS_OUT_OF_MEMORY, "event pool smaller than submission group");
    std::unique_lock<std::mutex> l(mu_);
    // All destinations or none. Never hold a reservation, pin or submit lock
    // while waiting for another queue's pool (including overlapping groups).
    changed_.wait(l, [&] {
      if (error_.code) return true;
      if (!per_queue_) return global_.free.size() >= count;
      return std::all_of(queues, queues + count, [](const Queue *q) { return !q->local.free.empty(); });
    });
    if (error_.code) return error_;
    for (size_t i = 0; i < count; ++i) {
      const auto &free = pool_for(*queues[i]).free;
      if (free[free.size() - 1 - (per_queue_ ? 0 : i)]->generation == UINT64_MAX) {
        fail_locked(status(HEFRA_STATUS_DEVICE_ERROR, "event generation exhausted"));
        return error_;
      }
    }
    for (size_t i = 0; i < count; ++i) {
      auto &free = pool_for(*queues[i]).free;
      Slot *slot = rs[i].slot = free.back();
      free.pop_back();
      assert(slot->retired && !slot->pins && slot->upstream.empty() && !slot->commands && !slot->group);
      slot->retired = slot->needs_sync = false;
      slot->queue = queues[i];
      ++slot->generation;
    }
    unsettled_ += count;
    return status();
  }
  // The caller uniquely owns these captures (unpublished reservation, or
  // detached FIFO head). `unsettled_` includes this entire lock-external phase.
  void release(Slot &slot, QueueCallback &commands, std::vector<Slot *> &upstream) {
    commands = nullptr;
    slot.group.reset();  // last rank releases all collective captures, still lock-external
    std::lock_guard<std::mutex> l(mu_);
    for (Slot *src : upstream) {
      assert(src->pins);
      if (!--src->pins && src->retired) pool_for(*src->queue).free.push_back(src);
    }
    upstream.clear();
    slot.retired = true;
    if (!slot.pins) pool_for(*slot.queue).free.push_back(&slot);
    --unsettled_;
    changed_.notify_all();
  }

  // Pin all *published* dependencies before taking the destination lock. A
  // pinned slot's queue, epoch and native event cannot change until unpin.
  HefraStatus pin(const HefraFence &f, Slot &dst) {
    dst.upstream.reserve(f.points_.size());
    for (auto [id, epoch] : f.points_) {
      std::lock_guard<std::mutex> l(mu_);
      if (error_.code) return error_;
      if (id >= queues_.size() || !epoch || epoch > queues_[id]->published)
        return status(HEFRA_STATUS_INVALID_ARGUMENT, "unpublished fence point");
      Queue &src = *queues_[id];
      if (&src == dst.queue || epoch <= src.completed) continue;
      auto i = src.pending.find(epoch);
      if (i == src.pending.end()) return status(HEFRA_STATUS_INTERNAL, "missing pending epoch");
      ++i->second->pins;
      dst.upstream.push_back(i->second);
    }
    return status();
  }
  // CPU destinations wait on their own workers. A GPU destination only needs
  // a host bridge for CPU sources; wait outside *all* submit locks in that case.
  HefraStatus host_wait(const Slot &slot) {
    std::unique_lock<std::mutex> l(mu_);
    changed_.wait(l, [&] {
      if (error_.code) return true;
      for (Slot *src : slot.upstream) {
        if (slot.queue->stream && src->queue->stream) continue;
        if (src->epoch > src->queue->completed) return false;
      }
      return true;
    });
    return error_;
  }

  // One completion consumer per queue. Detach the *whole* ticket under the
  // metadata lock; pins on this event confer NO ownership of its commands or
  // upstream pins. No await/submit thread ever touches those after publication.
  void finish(Slot &slot, HefraStatus result, bool stopped) {
    QueueCallback commands;
    std::vector<Slot *> upstream;
    {
      std::lock_guard<std::mutex> l(mu_);
      Queue &q = *slot.queue;
      assert(q.pending.begin()->second == &slot);
      q.pending.erase(q.pending.begin());
      if (q.stream) --gpu_pending_;
      if (result.code) fail_locked(result);
      else if (q.completed == slot.epoch - 1) q.completed = slot.epoch;
      if (stopped) {
        commands.swap(slot.commands);
        upstream.swap(slot.upstream);
      } else {
        quarantine_ = shared_from_this();
        --unsettled_; // permanently quarantined, NOT available for reuse
      }
      changed_.notify_all();
    }
    if (stopped) release(slot, commands, upstream);
  }
  void cpu_loop(Queue &q) {
    for (;;) {
      Slot *slot;
      {
        std::unique_lock<std::mutex> l(mu_);
        changed_.wait(l, [&] { return stop_ || !q.pending.empty(); });
        if (stop_) return;
        slot = q.pending.begin()->second;
      }
      auto st = host_wait(*slot);
      if (!st.code) st = checked([&] { return slot->commands(nullptr); });
      finish(*slot, st, true);
    }
  }
  bool poll(Slot &slot) {
    bool ready = false;
    auto st = slot.needs_sync ? status(HEFRA_STATUS_DEVICE_ERROR, "partial stream submission")
                              : checked([&] { return slot.event->query(ready); });
    if (!st.code && !ready) return false;
    bool stopped = true;
    if (st.code) {
      {
        std::lock_guard<std::mutex> l(mu_);
        fail_locked(st);
      }
      // No new work can enter. Wait for any concurrent enqueue on this
      // stream to publish its ticket before draining a possibly partial batch.
      if (slot.group) slot.group->cancel();
      Queue &q = *slot.queue;
      std::lock_guard<std::mutex> submit(q.submit);
      stopped = !checked([&] { return q.stream->synchronize(); }).code;
    }
    finish(slot, st, stopped);
    return true;
  }
  void progress_loop() {
    std::unique_lock<std::mutex> l(mu_);
    for (;;) {
      changed_.wait(l, [&] { return stop_ || gpu_pending_; });
      if (stop_) return;
      bool advanced = false;
      const size_t n = queues_.size();
      for (size_t i = 0; i < n; ++i) {
        Queue &q = *queues_[i];
        if (!q.stream || q.pending.empty()) continue;
        Slot *slot = q.pending.begin()->second;
        l.unlock();
        advanced |= poll(*slot);
        l.lock();
      }
      if (!advanced && gpu_pending_) changed_.wait_for(l, std::chrono::milliseconds(1));
    }
  }

  HefraStatus prepare(const HefraFence &wait, Slot &slot) {
    if (auto st = pin(wait, slot); st.code) return st;
    const auto &dst = *slot.queue;
    if (!dst.stream) return status();
    if (auto st = host_wait(slot); st.code) return st;
    if (slot.event_owner != dst.backend) {
      slot.event.reset();
      slot.event_owner = dst.backend;
    }
    if (!slot.event) {
      if (auto st = dst.backend->event(slot.event); st.code) return st;
      if (!slot.event) return status(HEFRA_STATUS_INTERNAL, "missing native event");
    }
    return status();
  }
  static HefraStatus stream_waits(const Slot &slot) {
    for (Slot *src : slot.upstream) {
      if (!src->queue->stream) continue;
      if (auto w = slot.queue->stream->wait(*src->event); w.code) return w;
    }
    return status();
  }
  void publish_locked(Reservation &r, Pending::node_type node, bool needs_sync) {
    auto &slot = *r.slot;
    auto &dst = *slot.queue;
    slot.needs_sync = needs_sync;
    if (!needs_sync) dst.published = slot.epoch;
    dst.pending.insert(std::move(node));
    if (dst.stream) ++gpu_pending_;
    r.slot = nullptr; // also owns partial enqueues until sync or quarantine
  }

public:
  Scheduler(size_t capacity, EventPoolMode mode)
      : capacity_(capacity), per_queue_(mode == EventPoolMode::PerQueue), global_(per_queue_ ? 0 : capacity) {
    progress_ = std::thread([this] { progress_loop(); });
  }
  HefraStatus install(const Device &dev, uint32_t count) {
    Admission a;
    if (auto st = admit(a); st.code) return st;
    if (!count) return status(HEFRA_STATUS_INVALID_ARGUMENT, "device needs at least one queue");
    std::vector<std::unique_ptr<Queue>> batch;
    batch.reserve(count);
    dev->queue_ids_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      auto q = std::make_unique<Queue>(per_queue_ ? capacity_ : 0);
      q->backend = dev->backend();
      if (q->backend->cuda()) {
        auto st = q->backend->stream(q->stream);
        if (st.code) return st;
        if (!q->stream) return status(HEFRA_STATUS_INTERNAL, "missing native stream");
      }
      batch.push_back(std::move(q));
    }
    std::lock_guard<std::mutex> l(mu_);
    if (error_.code) return error_;
    if (queues_.size() + count > uint64_t(UINT32_MAX) + 1)
      return status(HEFRA_STATUS_OUT_OF_MEMORY, "queue IDs exhausted");
    queues_.reserve(queues_.size() + count);
    for (auto &q : batch) {
      dev->queue_ids_.push_back(static_cast<uint32_t>(queues_.size()));
      queues_.push_back(std::move(q));
    }
    dev->scheduler_ = shared_from_this();
    return status();
  }

  HefraStatus execute(const Device &dev, uint32_t index, const HefraFence &wait,
                      const CommandBuffer &cb, HefraFence &out) {
    Admission a;
    if (auto st = admit(a); st.code) return st;
    if (!cb || index >= dev->queue_ids_.size() || (wait.id_ && wait.id_ != id_))
      return status(HEFRA_STATUS_INVALID_ARGUMENT, "invalid submission or foreign fence");
    uint32_t id = dev->queue_ids_[index];
    Queue *dst;
    {
      std::lock_guard<std::mutex> l(mu_);
      dst = queues_[id].get();
    }
    Reservation r{*this};
    if (auto st = reserve(&dst, &r, 1); st.code) return st;
    Slot &slot = *r.slot;
    if (auto st = prepare(wait, slot); st.code) return st;

    // No allocating publication steps are allowed after touching the stream.
    Pending staging;
    auto node = staging.extract(staging.emplace(0, &slot).first);
    HefraFence signal;
    signal.id_ = id_;
    signal.points_.emplace_back(id, 0);

    std::lock_guard<std::mutex> submit(dst->submit);
    {
      std::lock_guard<std::mutex> l(mu_);
      if (error_.code) return error_;
      if (dst->published == UINT64_MAX) {
        fail_locked(status(HEFRA_STATUS_DEVICE_ERROR, "queue epoch exhausted"));
        return error_;
      }
      signal.points_[0].second = node.key() = slot.epoch = dst->published + 1;
    }
    if (!dst->stream && !dst->worker.joinable())
      dst->worker = std::thread([this, dst] { cpu_loop(*dst); });
    if (auto st = cb->take(dev, slot.commands); st.code) return st;

    auto st = checked([&] {
      if (!dst->stream) return status();
      if (auto w = stream_waits(slot); w.code) return w;
      if (auto e = dst->stream->enqueue(slot.commands); e.code) return e;
      return dst->stream->record(*slot.event);
    });
    {
      std::lock_guard<std::mutex> l(mu_);
      if (st.code) fail_locked(st);
      publish_locked(r, std::move(node), st.code != HEFRA_STATUS_OK);
      if (!error_.code) out = std::move(signal);
      changed_.notify_all();
      return error_;
    }
  }

  HefraStatus group_execute(const std::vector<QueueTarget> &targets, GroupEnqueue enqueue,
                            std::function<void()> abort, std::vector<HefraFence> &out) {
    Admission a;
    if (auto st = admit(a); st.code) return st;
    const size_t n = targets.size();
    if (!n || !enqueue || !abort) return status(HEFRA_STATUS_INVALID_ARGUMENT, "missing collective group or callbacks");
    if (!fits(n)) return status(HEFRA_STATUS_OUT_OF_MEMORY, "event pool smaller than collective group");
    auto group = std::make_shared<Group>(Group{std::move(enqueue), std::move(abort)});
    std::vector<Reservation> rs;
    rs.reserve(n);
    for (size_t i = 0; i < n; ++i) rs.emplace_back(*this);
    std::vector<Queue *> queues(n);
    std::vector<NativeStream *> streams(n);
    std::vector<HefraFence> signals(n);
    {
      std::lock_guard<std::mutex> l(mu_);
      for (size_t i = 0; i < n; ++i) {
        const auto &t = targets[i];
        if (!t.device || t.device->scheduler_.lock().get() != this || !t.device->is_cuda() ||
            t.queue_idx >= t.device->queue_ids_.size() || (t.wait.id_ && t.wait.id_ != id_))
          return status(HEFRA_STATUS_INVALID_ARGUMENT, "invalid CUDA group target");
        const auto id = t.device->queue_ids_[t.queue_idx];
        queues[i] = queues_[id].get();
        streams[i] = queues[i]->stream.get();
        signals[i].id_ = id_;
        signals[i].points_.emplace_back(id, 0);
      }
    }
    auto ordered = queues;
    std::sort(ordered.begin(), ordered.end(), std::less<Queue *>{});
    if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
      return status(HEFRA_STATUS_INVALID_ARGUMENT, "duplicate group destination");
    if (auto st = reserve(queues.data(), rs.data(), n); st.code) return st;
    Pending staging;
    std::vector<Pending::node_type> nodes(n);
    for (size_t i = 0; i < n; ++i) {
      if (auto st = prepare(targets[i].wait, *rs[i].slot); st.code) return st;
      rs[i].slot->group = group;
      nodes[i] = staging.extract(staging.emplace(0, rs[i].slot).first);
    }
    // No source locks or pool waits from here. Total destination lock order
    // also serializes overlapping groups with different logical rank order.
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(n);
    for (auto *q : ordered) locks.emplace_back(q->submit);
    {
      std::lock_guard<std::mutex> l(mu_);
      if (error_.code) return error_;
      for (size_t i = 0; i < n; ++i) {
        if (queues[i]->published == UINT64_MAX) {
          fail_locked(status(HEFRA_STATUS_DEVICE_ERROR, "queue epoch exhausted"));
          return error_;
        }
        signals[i].points_[0].second = nodes[i].key() = rs[i].slot->epoch = queues[i]->published + 1;
      }
    }
    auto st = checked([&] {
      for (auto &r : rs) if (auto w = stream_waits(*r.slot); w.code) return w;
      if (auto e = group->enqueue(streams); e.code) return e;
      for (size_t i = 0; i < n; ++i) if (auto e = streams[i]->record(*rs[i].slot->event); e.code) return e;
      return status();
    });
    if (st.code) group->cancel();
    std::lock_guard<std::mutex> l(mu_);
    if (st.code) fail_locked(st);
    for (size_t i = 0; i < n; ++i) publish_locked(rs[i], std::move(nodes[i]), st.code != HEFRA_STATUS_OK);
    if (!error_.code) out = std::move(signals);
    changed_.notify_all();
    return error_;
  }

  HefraStatus await(const HefraFence &f) {
    std::unique_lock<std::mutex> l(mu_);
    if (f.id_ && f.id_ != id_) return status(HEFRA_STATUS_INVALID_ARGUMENT, "foreign fence");
    for (auto [id, epoch] : f.points_)
      if (id >= queues_.size() || !epoch || epoch > queues_[id]->published)
        return status(HEFRA_STATUS_INVALID_ARGUMENT, "unpublished fence point");
    changed_.wait(l, [&] {
      if (error_.code) return true;
      for (auto [id, epoch] : f.points_) if (epoch > queues_[id]->completed) return false;
      return true;
    });
    return error_;
  }
  HefraStatus drain() {
    std::unique_lock<std::mutex> l(mu_);
    changed_.wait(l, [&] { return !submitters_ && !unsettled_; });
    return error_;
  }
  size_t pool_free() const {
    std::lock_guard<std::mutex> l(mu_);
    if (!per_queue_) return global_.free.size();
    size_t total = 0;
    for (const auto &q : queues_) total += q->local.free.size();
    return total;
  }
  void close() {
    {
      std::unique_lock<std::mutex> l(mu_);
      closed_ = true;
      changed_.wait(l, [&] { return !submitters_ && !unsettled_; });
      stop_ = true;
      changed_.notify_all();
    }
    for (auto &q : queues_) if (q->worker.joinable()) q->worker.join();
    progress_.join();
  }
};
} // namespace detail

HalRuntime::HalRuntime(size_t capacity) : HalRuntime(capacity, EventPoolMode::Global) {}
HalRuntime::HalRuntime(size_t capacity, EventPoolMode mode)
    : scheduler_(std::make_shared<detail::Scheduler>(capacity, mode)) {}
HalRuntime::~HalRuntime() { scheduler_->close(); }
HefraStatus HalRuntime::add(std::shared_ptr<detail::Backend> backend, uint32_t count, Device &out) {
  if (!backend) return status(HEFRA_STATUS_INTERNAL, "missing backend");
  Device dev(new HefraDevice(std::move(backend)));
  if (auto st = scheduler_->install(dev, count); st.code) return st;
  out = std::move(dev);
  return status();
}
HefraStatus HalRuntime::cpu_device(uint32_t count, Device &out) {
  return checked([&] { return add(detail::make_cpu_backend(), count, out); });
}
HefraStatus HalRuntime::cuda_device(int ordinal, uint32_t count, Device &out) {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  return checked([&] {
    std::shared_ptr<detail::Backend> backend;
    if (auto st = detail::make_cuda_backend(ordinal, backend); st.code) return st;
    return add(std::move(backend), count, out);
  });
#else
  (void)ordinal; (void)count; (void)out;
  return status(HEFRA_STATUS_UNSUPPORTED, "CUDA backend not enabled");
#endif
}
HefraStatus HalRuntime::queue_execute_group(const std::vector<QueueTarget> &targets, GroupEnqueue enqueue,
                                            std::function<void()> abort, std::vector<HefraFence> &signals) {
  return checked([&] { return scheduler_->group_execute(targets, std::move(enqueue), std::move(abort), signals); });
}
HefraStatus HalRuntime::await(const HefraFence &f) { return scheduler_->await(f); }
HefraStatus HalRuntime::drain() { return scheduler_->drain(); }
size_t HalRuntime::pool_free() const { return scheduler_->pool_free(); }

HefraStatus HefraDevice::queue_execute(uint32_t index, const HefraFence &wait,
                                       CommandBuffer cb, HefraFence &out) {
  auto s = scheduler_.lock();
  if (!s) return status(HEFRA_STATUS_DEVICE_ERROR, "runtime is closed");
  return checked([&] { return s->execute(shared_from_this(), index, wait, cb, out); });
}
} // namespace hefra::rt
