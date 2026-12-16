#include "hefra_rt/hal.h"
#include "../profiler/trace.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <deque>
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
    std::function<void()> abort, submitted;
    bool aborted = false; // submitter before publication, then solely the progress thread
    void cancel() noexcept {
      if (!aborted) { aborted = true; abort(); }
    }
  };
  struct Slot {
    HEFRA_TRACE(profile::Context trace{};)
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
  // One FIFO per public stream; one shared FIFO for the entire P2P domain.
  // Only values/captures here: no Event reservations or upstream pins yet.
  struct Job {
    HefraFence wait;
    std::function<HefraStatus(const HefraFence &)> submit;
    HEFRA_TRACE(profile::Context trace{};)
  };
  struct Worker {
    explicit Worker(size_t count) : lanes(count) {}
    std::vector<std::deque<Job>> lanes;
    size_t next = 0;
    std::condition_variable wake;
    std::thread thread;
  };
  using Pending = std::map<uint64_t, Slot *>;
  HEFRA_TRACE(uint32_t next_rank_ = 0;)
  struct Queue {
    HEFRA_TRACE(uint32_t id = 0, rank = 0;)
    std::shared_ptr<Backend> backend;
    std::unique_ptr<NativeStream> stream; // null for CPU
    std::mutex submit;
    uint64_t issued = 0, published = 0, completed = 0;
    Worker *owner = nullptr;
    size_t lane = 0;
    std::vector<Worker *> waiters; // sparse local subscriptions, preallocated once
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
  std::vector<std::unique_ptr<Worker>> workers_;
  Worker *comm_ = nullptr;
  bool group_waiting_ = false; // only the single comm worker sets this, after its dependencies publish
  size_t outstanding_ = 0; // includes dequeued jobs until their captures are released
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
    for (auto &w : workers_) w->wake.notify_one();
    changed_.notify_all();
  }
  // All edges must point backwards in VM issue order. This also rules out
  // cycles involving lane FIFO order and the single group FIFO. No new
  // logical timeline is needed for chunked loads: each physical enqueue gets
  // a point, and ParamStore already returns the final chunk's fence.
  HefraStatus issue(Job job, Queue *const *dst, size_t count, HefraFence *signals) {
    auto &w = *dst[0]->owner;
    auto &fifo = w.lanes[dst[0]->lane];
    std::unique_lock<std::mutex> l(mu_);
    for (auto [id, epoch] : job.wait.points_)
      if (id >= queues_.size() || !epoch || epoch > queues_[id]->issued)
        return status(HEFRA_STATUS_INVALID_ARGUMENT, "unissued fence point");
    // Bound retained command buffers even for a VM loop with discarded
    // signals. Backpressure never holds a reservation or a submission lock.
    if (fifo.size() >= capacity_) {
      HEFRA_TRACE(profile::Span blocked(profile::Kind::HostWait, "FIFO full", dst[0]->id);)
      changed_.wait(l, [&] { return error_.code || fifo.size() < capacity_; });
    }
    if (error_.code) return error_;
    for (size_t i = 0; i < count; ++i) {
      if (dst[i]->issued == UINT64_MAX) {
        fail_locked(status(HEFRA_STATUS_DEVICE_ERROR, "queue epoch exhausted"));
        return error_;
      }
    }
    fifo.push_back(std::move(job));
    for (size_t i = 0; i < count; ++i)
      signals[i].points_[0].second = ++dst[i]->issued;
    HEFRA_TRACE(
      auto &tail = fifo.back();
      tail.trace = profile::job(&w == comm_ ? "Comm" : "Worker", dst[0]->id, dst[0]->rank, count);
      if (tail.trace.store) {
        profile::Bind binding(tail.trace);
        for (size_t i = 0; i < count; ++i)
          profile::record(profile::Kind::Issue, "Issue", dst[i]->id, dst[i]->issued, fifo.size());
        for (auto [q, epoch] : tail.wait.points_)
          profile::record(profile::Kind::Need, "Dependency", q, epoch);
      }
    )
    ++outstanding_;
    if (fifo.size() == 1) w.wake.notify_one();
    return status();
  }

  bool take_locked(Worker &w, Job &job) {
    for (size_t i = 0; i < w.lanes.size(); ++i) {
      const auto lane = (w.next + i) % w.lanes.size();
      auto &fifo = w.lanes[lane];
      if (fifo.empty()) continue;
      if (!error_.code) {
        // Subscribe to the first missing source. Recheck the entire head on
        // wake. Registration and sleep use the same mutex as publication.
        bool ready = true;
        for (auto [id, epoch] : fifo.front().wait.points_) {
          auto &src = *queues_[id];
          if (src.published >= epoch) continue;
          auto &list = src.waiters;
          if (std::find(list.begin(), list.end(), &w) == list.end()) list.push_back(&w);
          ready = false;
          break;
        }
        if (!ready) continue;
      }
      job = std::move(fifo.front());
      if (fifo.size() == capacity_) changed_.notify_all();
      fifo.pop_front();
      HEFRA_TRACE(if (job.trace.store) {
        profile::Bind binding(job.trace);
        profile::record(error_.code ? profile::Kind::Cancel : profile::Kind::Take,
                        error_.code ? "Cancelled" : "Take", fifo.size());
      })
      w.next = (lane + 1) % w.lanes.size();
      return true;
    }
    return false;
  }

  void submit_loop(Worker &w) {
    std::unique_lock<std::mutex> l(mu_);
    for (;;) {
      Job job;
      w.wake.wait(l, [&] { return stop_ || take_locked(w, job); });
      if (stop_) return;
      const bool cancel = error_.code != 0;
      l.unlock();
      auto st = cancel ? status() : checked([&] {
        HEFRA_TRACE(profile::Bind binding(job.trace);
                    profile::Span submit(profile::Kind::Submit, "Submit");)
        return job.submit(job.wait);
      });
      HEFRA_TRACE(if (st.code) {
        profile::Bind binding(job.trace);
        profile::record(profile::Kind::Failure, "Submit failed", st.code);
      })
      job = {}; // never release captures under the scheduler mutex
      l.lock();
      if (st.code) fail_locked(st);
      if (!--outstanding_) changed_.notify_all();
    }
  }

  struct Admission {
    Scheduler *s = nullptr;
    ~Admission() {
      if (s) {
        std::lock_guard<std::mutex> l(s->mu_);
        if (!--s->submitters_ && !s->outstanding_) s->changed_.notify_all();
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
    // Once a ready group is waiting for the shared pool, let returned slots
    // accumulate instead of continually handing them to smaller requests.
    const bool comm = comm_ && queues[0]->owner == comm_;
    if (comm) group_waiting_ = true;
    HEFRA_TRACE(profile::Span reservation(profile::Kind::PoolWait,
      !comm && group_waiting_ ? "Comm priority" : global_.free.size() < count && !per_queue_ ?
      "Pool exhausted" : "Reserve", count, global_.free.size());)
    changed_.wait(l, [&] {
      if (error_.code) return true;
      if (!per_queue_) return (comm || !group_waiting_) && global_.free.size() >= count;
      return std::all_of(queues, queues + count, [](const Queue *q) { return !q->local.free.empty(); });
    });
    if (comm) {
      group_waiting_ = false;
      if (global_.free.size() > count) changed_.notify_all();
    }
    if (error_.code) return error_;
    for (size_t i = 0; i < count; ++i) {
      auto &free = pool_for(*queues[i]).free;
      const size_t pos = free.size() - 1 - (per_queue_ ? 0 : i);
      // Concurrent ranks return slots interleaved. Prefer an idle event from
      // this context, without partitioning the pool or touching pinned slots.
      if (queues[i]->owner && free[pos]->event_owner != queues[i]->backend) {
        const auto limit = std::min(pos, 2 * workers_.size());
        size_t best = pos;
        for (size_t j = 1; j <= limit; ++j) {
          const auto &owner = free[pos - j]->event_owner;
          if (owner == queues[i]->backend) { best = pos - j; break; }
          if (!owner && free[best]->event_owner) best = pos - j;
        }
        std::swap(free[pos], free[best]);
      }
      if (free[pos]->generation == UINT64_MAX) {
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
      HEFRA_TRACE(slot->trace = {};)
      slot->queue = queues[i];
      ++slot->generation;
    }
    HEFRA_TRACE(if (!per_queue_) profile::record(profile::Kind::PoolFree, "Pool free", global_.free.size());)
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
    HEFRA_TRACE(
      if (slot.trace.store)
        profile::record(profile::Kind::Retire, "Release", slot.queue->id, slot.epoch, slot.pins);
      if (!per_queue_) profile::record(profile::Kind::PoolFree, "Pool free", global_.free.size());
    )
    --unsettled_;
    changed_.notify_all();
  }

  // Pin all *published* dependencies before taking the destination lock. A
  // pinned slot's queue, epoch and native event cannot change until unpin.
  HefraStatus pin(const HefraFence &f, Slot &dst) {
    dst.upstream.reserve(f.points_.size());
    std::lock_guard<std::mutex> l(mu_);
    if (error_.code) return error_;
    for (auto [id, epoch] : f.points_) {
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
    HEFRA_TRACE(profile::Bind binding(slot.trace);)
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
      HEFRA_TRACE(profile::record(result.code ? profile::Kind::Failure : profile::Kind::Complete,
                                  result.code ? "Completion failed" : "Complete", q.id, slot.epoch);)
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
      if (!st.code) st = checked([&] {
        HEFRA_TRACE(profile::Bind binding(slot->trace);
                    profile::Span execute(profile::Kind::CpuExecute, "CPU execute", slot->queue->id);)
        return slot->commands(nullptr);
      });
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
      // Worker queues may have already issued the entire tail. With no more
      // host submissions to wake us, a 1ms sleep can dominate a short DMA.
      if (!advanced && gpu_pending_)
        changed_.wait_for(l, std::chrono::microseconds(workers_.empty() ? 1000 : 50));
    }
  }

  HefraStatus prepare(const HefraFence &wait, Slot &slot) {
    if (auto st = pin(wait, slot); st.code) return st;
    const auto &dst = *slot.queue;
    if (!dst.stream) return status();
    // Worker sessions only contain CUDA sources; no CPU bridge is needed.
    if (!dst.owner) {
      if (auto st = host_wait(slot); st.code) return st;
    }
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
      HEFRA_TRACE(profile::Span wait(profile::Kind::StreamWait, "StreamWaitEvent",
                                    src->queue->id, src->epoch, slot.queue->id);)
      if (auto w = slot.queue->stream->wait(*src->event); w.code) return w;
    }
    return status();
  }
  void publish_locked(Reservation &r, Pending::node_type node, bool needs_sync) {
    auto &slot = *r.slot;
    auto &dst = *slot.queue;
    slot.needs_sync = needs_sync;
    HEFRA_TRACE(slot.trace = profile::current;)
    if (!needs_sync) {
      HEFRA_TRACE(profile::record(profile::Kind::Publish, "Publish", dst.id, slot.epoch);)
      dst.published = slot.epoch;
      if (!dst.owner) dst.issued = dst.published;
      assert(dst.published <= dst.issued);
      for (auto *w : dst.waiters) w->wake.notify_one();
      dst.waiters.clear();
    }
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
    if (!workers_.empty()) return status(HEFRA_STATUS_INVALID_ARGUMENT, "CUDA worker topology is frozen");
    if (queues_.size() + count > uint64_t(UINT32_MAX) + 1)
      return status(HEFRA_STATUS_OUT_OF_MEMORY, "queue IDs exhausted");
    queues_.reserve(queues_.size() + count);
    HEFRA_TRACE(const auto trace_rank = next_rank_++;)
    for (auto &q : batch) {
      HEFRA_TRACE(q->rank = trace_rank; q->id = static_cast<uint32_t>(queues_.size());)
      dev->queue_ids_.push_back(static_cast<uint32_t>(queues_.size()));
      queues_.push_back(std::move(q));
    }
    dev->scheduler_ = shared_from_this();
    return status();
  }

  HefraStatus start_workers(const std::vector<Device> &devices, bool private_comm) {
    std::lock_guard<std::mutex> l(mu_);
    if (error_.code) return error_;
    // Private streams need not participate in a single group. Session
    // preflights the plan; group_execute checks the actual target count.
    if (closed_ || submitters_ || unsettled_ || !workers_.empty() || devices.empty() || per_queue_ || !fits(1))
      return status(HEFRA_STATUS_INVALID_ARGUMENT, "expected idle CUDA session with a sufficient shared pool");
    size_t count = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
      const auto &dev = devices[i];
      if (!dev || dev->scheduler_.lock().get() != this || !dev->is_cuda() ||
          dev->queue_ids_.size() <= size_t(private_comm) ||
          std::find(devices.begin(), devices.begin() + i, dev) != devices.begin() + i)
        return status(HEFRA_STATUS_INVALID_ARGUMENT, "invalid CUDA worker topology");
      count += dev->queue_ids_.size();
    }
    if (count != queues_.size()) return status(HEFRA_STATUS_INVALID_ARGUMENT, "missing CUDA worker device");
    // Thread startup can fail partway through. No jobs are admitted until
    // success; close joins the prefix just like a fully started session.
    auto st = checked([&] {
      for (auto &q : queues_) q->waiters.reserve(devices.size() + private_comm);
      if (private_comm) comm_ = workers_.emplace_back(std::make_unique<Worker>(1)).get();
      for (const auto &dev : devices) {
        const auto &ids = dev->queue_ids_;
        const auto n = ids.size() - private_comm;
        auto *w = workers_.emplace_back(std::make_unique<Worker>(n)).get();
        for (size_t i = 0; i < n; ++i) {
          queues_[ids[i]]->owner = w;
          queues_[ids[i]]->lane = i;
        }
        if (private_comm) queues_[ids.back()]->owner = comm_;
      }
      for (auto &w : workers_) w->thread = std::thread([this, p = w.get()] { submit_loop(*p); });
      return status();
    });
    if (st.code) fail_locked(st);
    return st;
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
    HefraFence signal;
    signal.id_ = id_;
    signal.points_.emplace_back(id, 0);
    if (dst->owner) {
      if (dst->owner == comm_) return status(HEFRA_STATUS_INVALID_ARGUMENT, "private communication queue");
      QueueCallback commands;
      if (auto st = cb->take(dev, commands); st.code) return st;
      Job job{wait, [this, dst, commands = std::move(commands)](const HefraFence &deps) mutable {
        Reservation r{*this};
        if (auto st = reserve(&dst, &r, 1); st.code) return st;
        if (auto st = prepare(deps, *r.slot); st.code) return st;
        r.slot->commands = std::move(commands);
        return submit_one(r, nullptr);
      }};
      if (auto st = issue(std::move(job), &dst, 1, &signal); st.code) return st;
    } else {
      HEFRA_TRACE(profile::Bind binding(profile::job("Direct", id, dst->rank));
                  profile::Span submit(profile::Kind::Submit, "Submit");
                  if (profile::current.store) for (auto [q, epoch] : wait.points_)
                    profile::record(profile::Kind::Need, "Dependency", q, epoch);)
      Reservation r{*this};
      if (auto st = reserve(&dst, &r, 1); st.code) return st;
      if (auto st = prepare(wait, *r.slot); st.code) return st;
      if (auto st = cb->take(dev, r.slot->commands); st.code) return st;
      if (auto st = submit_one(r, &signal); st.code) return st;
    }
    out = std::move(signal);
    return status();
  }

  HefraStatus submit_one(Reservation &r, HefraFence *signal) {
    Slot &slot = *r.slot;
    Queue *dst = slot.queue;
    // No allocating publication steps are allowed after touching the stream.
    Pending staging;
    auto node = staging.extract(staging.emplace(0, &slot).first);

    std::lock_guard<std::mutex> submit(dst->submit);
    {
      std::lock_guard<std::mutex> l(mu_);
      if (error_.code) return error_;
      if (dst->published == UINT64_MAX) {
        fail_locked(status(HEFRA_STATUS_DEVICE_ERROR, "queue epoch exhausted"));
        return error_;
      }
      node.key() = slot.epoch = dst->published + 1;
      if (signal) signal->points_[0].second = slot.epoch;
    }
    if (!dst->stream && !dst->worker.joinable())
      dst->worker = std::thread([this, dst] { cpu_loop(*dst); });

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
      changed_.notify_all();
      return error_;
    }
  }

  HefraStatus group_execute(const std::vector<QueueTarget> &targets, GroupEnqueue enqueue,
                            std::function<void()> abort, std::vector<HefraFence> &out,
                            std::function<void()> submitted) {
    Admission a;
    if (auto st = admit(a); st.code) return st;
    const size_t n = targets.size();
    if (!n || !enqueue || !abort) return status(HEFRA_STATUS_INVALID_ARGUMENT, "missing collective group or callbacks");
    if (!fits(n)) return status(HEFRA_STATUS_OUT_OF_MEMORY, "event pool smaller than collective group");
    auto group = std::make_shared<Group>(Group{std::move(enqueue), std::move(abort), std::move(submitted)});
    std::vector<Queue *> queues(n);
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
        if (queues[i]->owner && queues[i]->owner != comm_)
          return status(HEFRA_STATUS_INVALID_ARGUMENT, "group requires private communication queues");
        signals[i].id_ = id_;
        signals[i].points_.emplace_back(id, 0);
      }
    }
    auto ordered = queues;
    std::sort(ordered.begin(), ordered.end(), std::less<Queue *>{});
    if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
      return status(HEFRA_STATUS_INVALID_ARGUMENT, "duplicate group destination");
    if (comm_) {
      HefraFence deps;
      for (const auto &t : targets)
        if (auto st = fence_join(deps, t.wait, deps); st.code) return st;
      Job job{std::move(deps), [this, targets, group, queues, ordered](const HefraFence &) {
        return submit_group(targets, group, queues, ordered, nullptr);
      }};
      if (auto st = issue(std::move(job), queues.data(), n, signals.data()); st.code) return st;
      out = std::move(signals);
      return status();
    }
    HEFRA_TRACE(profile::Bind binding(profile::job("Direct", queues[0]->id, queues[0]->rank, n));
                profile::Span submit(profile::Kind::Submit, "Submit");
                if (profile::current.store) for (const auto &t : targets)
                  for (auto [q, epoch] : t.wait.points_)
                    profile::record(profile::Kind::Need, "Dependency", q, epoch);)
    auto st = submit_group(targets, group, queues, ordered, &signals);
    if (!st.code) out = std::move(signals);
    return st;
  }

  HefraStatus submit_group(const std::vector<QueueTarget> &targets, const std::shared_ptr<Group> &group,
                           const std::vector<Queue *> &queues, const std::vector<Queue *> &ordered,
                           std::vector<HefraFence> *signals) {
    const auto n = targets.size();
    std::vector<Reservation> rs;
    std::vector<NativeStream *> streams(n);
    rs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      rs.emplace_back(*this);
      streams[i] = queues[i]->stream.get();
    }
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
        nodes[i].key() = rs[i].slot->epoch = queues[i]->published + 1;
        if (signals) (*signals)[i].points_[0].second = rs[i].slot->epoch;
      }
    }
    auto st = checked([&] {
      for (auto &r : rs) if (auto w = stream_waits(*r.slot); w.code) return w;
      HEFRA_TRACE(profile::Activity group_scope(profile::Kind::Launch, "Group enqueue");)
      if (auto e = group->enqueue(streams); e.code) return e;
      for (size_t i = 0; i < n; ++i) if (auto e = streams[i]->record(*rs[i].slot->event); e.code) return e;
      if (group->submitted) group->submitted();
      return status();
    });
    if (st.code) group->cancel();
    std::lock_guard<std::mutex> l(mu_);
    if (st.code) fail_locked(st);
    for (size_t i = 0; i < n; ++i) publish_locked(rs[i], std::move(nodes[i]), st.code != HEFRA_STATUS_OK);
    changed_.notify_all();
    return error_;
  }

  HefraStatus await(const HefraFence &f) {
    HEFRA_TRACE(profile::Span span(profile::Kind::HostWait, "Await", f.points_.size());
                if (span.event) for (auto [q, epoch] : f.points_)
                  profile::record(profile::Kind::AwaitPoint, "Await point", q, epoch, span.event->id);)
    std::unique_lock<std::mutex> l(mu_);
    if (f.id_ && f.id_ != id_) return status(HEFRA_STATUS_INVALID_ARGUMENT, "foreign fence");
    for (auto [id, epoch] : f.points_)
      if (id >= queues_.size() || !epoch || epoch > queues_[id]->issued)
        return status(HEFRA_STATUS_INVALID_ARGUMENT, "unissued fence point");
    changed_.wait(l, [&] {
      if (error_.code) return true;
      for (auto [id, epoch] : f.points_) if (epoch > queues_[id]->completed) return false;
      return true;
    });
    return error_;
  }
  HefraStatus drain() {
    HEFRA_TRACE(profile::Span drain_span(profile::Kind::HostWait, "Drain");)
    std::unique_lock<std::mutex> l(mu_);
    changed_.wait(l, [&] { return !submitters_ && !outstanding_ && !unsettled_; });
    return error_;
  }
  size_t pool_free() const {
    std::lock_guard<std::mutex> l(mu_);
    if (!per_queue_) return global_.free.size();
    size_t total = 0;
    for (const auto &q : queues_) total += q->local.free.size();
    return total;
  }
  HefraStatus close() {
    {
      std::unique_lock<std::mutex> l(mu_);
      if (stop_) return error_;
      closed_ = true;
      changed_.wait(l, [&] { return !submitters_ && !outstanding_ && !unsettled_; });
      stop_ = true;
      for (auto &w : workers_) w->wake.notify_one();
      changed_.notify_all();
    }
    for (auto &w : workers_) if (w->thread.joinable()) w->thread.join();
    for (auto &q : queues_) if (q->worker.joinable()) q->worker.join();
    progress_.join();
    return error_;
  }
};
} // namespace detail

HalRuntime::HalRuntime(size_t capacity) : HalRuntime(capacity, EventPoolMode::Global) {}
HalRuntime::HalRuntime(size_t capacity, EventPoolMode mode)
    : scheduler_(std::make_shared<detail::Scheduler>(capacity, mode)) {}
HalRuntime::~HalRuntime() { close(); }
HefraStatus HalRuntime::close() { return scheduler_->close(); }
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
HefraStatus HalRuntime::start_cuda_workers(const std::vector<Device> &devices, bool private_comm) {
  return scheduler_->start_workers(devices, private_comm);
}
HefraStatus HalRuntime::queue_execute_group(const std::vector<QueueTarget> &targets, GroupEnqueue enqueue,
                                            std::function<void()> abort, std::vector<HefraFence> &signals,
                                            std::function<void()> submitted) {
  return checked([&] {
    return scheduler_->group_execute(targets, std::move(enqueue), std::move(abort), signals, std::move(submitted));
  });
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
