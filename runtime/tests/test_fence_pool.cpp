#ifndef HEFRA_TEST_CHANNEL_MAIN
/* Standalone build/run from the repo root (bash, SM89 as CUDA device 0):
   d=/tmp/hefra-fence-sm89; mkdir -p "$d"
   t=runtime/tests/test_fence_pool.cpp; src=(runtime/src/{fence,hal_cpu,vm}.cpp)
   cxx=${CXX:-g++}; cuda=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
   "$cxx" -std=c++17 -Iruntime/include "$t" "${src[@]}" -pthread -ldl -o "$d/cpu" && "$d/cpu"

   flags=(-std=c++17 -DHEFRA_ENABLE_CUDA=1 -Iruntime/include)
   for sm in 89 86; do
     nvcc -ccbin "$cxx" "${flags[@]}" -arch=sm_$sm -x cu -cubin -DHEFRA_TEST_BUILD_PROBE=1 \
       "$t" -o "$d/probe$sm.cubin"
   done
   nvcc -ccbin "$cxx" "${flags[@]}" -arch=sm_89 -c runtime/cuda/hal_cuda.cu -o "$d/hal_cuda.o"
   "$cxx" "${flags[@]}" -DHEFRA_TEST_CUDA_DRIVER=1 -I"$cuda/include" "$t" "${src[@]}" \
     "$d/hal_cuda.o" -pthread -ldl -L"$cuda/lib64" -lcuda -lcudart -o "$d/test"
   HEFRA_TEST_CUBIN="$d/probe89.cubin" HEFRA_TEST_WRONG_SM_CUBIN="$d/probe86.cubin" "$d/test"

   HEFRA_TEST_CUBIN must name a trusted offline fixture; the second (wrong-SM
   image) is optional. CUDA group and lifetime tests need no offline image.
*/
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA && defined(HEFRA_TEST_BUILD_PROBE) && HEFRA_TEST_BUILD_PROBE
#include <stdint.h>
extern "C" __global__ void fence_probe(const uint64_t *input, uint64_t *output, uint64_t salt) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = input[i] + salt + i;
}
#else
#include "hefra_rt/hal.h"
#ifdef HEFRA_ENABLE_PROFILER
#include "../profiler/store.h"
#include <filesystem>
#endif

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA && defined(HEFRA_TEST_CUDA_DRIVER) && HEFRA_TEST_CUDA_DRIVER
#define HEFRA_HAS_DRIVER_TEST 1
#include <cuda.h>
#include <fstream>
#include <iterator>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <thread>

namespace {
using namespace hefra::rt;

[[noreturn]] void fail(int line, const char *expr, const char *why = "") {
  std::fprintf(stderr, "%s:%d: %s %s\n", __FILE__, line, expr, why);
  std::abort();
}
#define CHECK(expr) do { if (!(expr)) fail(__LINE__, #expr); } while (false)
#define OK(expr) do { const auto s_ = (expr); if (s_.code != HEFRA_STATUS_OK) \
  fail(__LINE__, #expr, s_.message); } while (false)
#define REJECT(expr) CHECK((expr).code != HEFRA_STATUS_OK)

// A callback can announce its arrival and stay in flight until the test opens
// the gate. No interleaving in these tests is established by sleeping.
struct Gate {
  std::promise<void> arrival, release;
  std::future<void> arrived = arrival.get_future(), opened = release.get_future();
  void pause() { arrival.set_value(); opened.wait(); }
  void open() { release.set_value(); }
};

Device cpu(HalRuntime &rt, uint32_t queues) {
  Device d;
  OK(rt.cpu_device(queues, d));
  return d;
}

constexpr uint32_t kUsage = HEFRA_BUFFER_USAGE_TRANSFER | HEFRA_BUFFER_USAGE_HOST_MAP |
                            HEFRA_BUFFER_USAGE_DISPATCH_RO | HEFRA_BUFFER_USAGE_DISPATCH_RW;
Buffer allocate(const Device &d, uint64_t bytes, HefraBindingFormat format) {
  Buffer b;
  OK(d->allocate(bytes, 64, kUsage, format, b));
  return b;
}

CommandBuffer recording(const Device &d) {
  auto cb = std::make_shared<HefraCommandBuffer>(d);
  OK(cb->begin());
  return cb;
}
CommandBuffer command(const Device &d, QueueCallback fn) {
  auto cb = recording(d);
  OK(cb->callback(std::move(fn)));
  OK(cb->finalize());
  return cb;
}
HefraFence submit(const Device &d, uint32_t q, const HefraFence &wait, const CommandBuffer &cb) {
  HefraFence signal;
  OK(d->queue_execute(q, wait, cb, signal));
  return signal;
}

void one_event_chain() {
  HalRuntime rt(1);
  auto d = cpu(rt, 3);
  auto src = allocate(d, 64, HEFRA_FORMAT_RAW_BYTES);
  auto dst = allocate(d, 64, HEFRA_FORMAT_RAW_BYTES);
  constexpr uint64_t pattern = UINT64_C(0xdeadbeef12345678);
  auto a = recording(d), b = recording(d);
  OK(a->fill_buffer(src, 0, 64, pattern));
  OK(a->finalize());
  OK(b->copy_buffer(src, 0, dst, 0, 64));
  OK(b->finalize());
  Gate gate;
  auto c = command(d, [dst, &gate](void *) {
    gate.pause();
    uint64_t words[8];
    std::memcpy(words, dst->device_ptr, sizeof(words));
    for (auto w : words) CHECK(w == pattern);
    return status();
  });
  src.reset();
  dst.reset();
  auto fa = submit(d, 0, {}, a);
  const auto held_b = submit(d, 1, fa, b);
  auto last = submit(d, 2, held_b, c);
  gate.arrived.wait();
  // C is now using the only event. Waiting for old B must NOT wait for C,
  // nor can the retained B fence or spent B shell keep its source alive.
  CHECK(rt.pool_free() == 0);
  OK(rt.await(held_b));
  CHECK(d->live_allocs() == 1);
  gate.open();

  std::atomic<unsigned> count{0};
  constexpr unsigned submits = 320;
  for (unsigned i = 0; i != submits; ++i) {
    last = submit(d, 1, last, command(d, [i, &count](void *) {
      CHECK(count.fetch_add(1) == i);
      return status();
    }));
  }
  CHECK(last.points()[0].first == held_b.points()[0].first);
  CHECK(last.points()[0].second == held_b.points()[0].second + submits);
  OK(rt.await(last));
  OK(rt.await(held_b));
  OK(rt.drain());
  CHECK(count == submits);
  CHECK(d->live_allocs() == 0);
  CHECK(rt.pool_free() == 1);
}

// Pause execution, not just submission. On CUDA the gate itself must run in
// stream order, after all waits and before the ticket's completion event.
QueueCallback pause_queue(Gate &gate) {
  return [&gate](void *stream) {
#ifdef HEFRA_HAS_DRIVER_TEST
    if (stream) {
      CHECK(cuLaunchHostFunc(static_cast<CUstream>(stream), [](void *p) { static_cast<Gate *>(p)->pause(); },
                             &gate) == CUDA_SUCCESS);
      return status();
    }
#endif
    CHECK(!stream);
    gate.pause();
    return status();
  };
}

void per_queue_chain(HalRuntime &rt, const Device &d) {
  const auto noop = [](void *) { return status(); };
  CHECK(rt.pool_free() == 3);
  Gate a, c, later_b;
  auto token = std::make_shared<int>(123);
  std::weak_ptr<int> b_capture = token;
  auto fa = submit(d, 0, {}, command(d, pause_queue(a)));
  a.arrived.wait();
  const auto held_b = submit(d, 1, fa, command(d, [token = std::move(token)](void *) {
    CHECK(*token == 123); return status();
  }));
  auto last = submit(d, 2, held_b, command(d, pause_queue(c)));
  CHECK(rt.pool_free() == 0); // C pins B, B pins A; none could have completed yet
  a.open();
  c.arrived.wait();
  OK(rt.await(held_b));
  // With C still in flight its pin prevents reuse of B's event, but B must
  // already be able to release its captures and its pin on A. Reuse A now.
  OK(rt.await(submit(d, 0, held_b, command(d, noop))));
  CHECK(b_capture.expired());
  c.open();

  constexpr unsigned cycles = 320; // >300 re-records of each individual slot
  for (unsigned i = 0; i < 3 * cycles; ++i)
    last = submit(d, i % 3, last, command(d, noop));
  auto current_b = submit(d, 1, last, command(d, pause_queue(later_b)));
  CHECK(current_b.points()[0].second == held_b.points()[0].second + cycles + 1);
  later_b.arrived.wait();
  OK(rt.await(held_b)); // same physical B slot, a different, still-busy generation
  later_b.open();
  OK(rt.await(current_b));
  OK(rt.drain());
  CHECK(rt.pool_free() == 3);
}

void zero_capacity() {
  for (auto mode : {EventPoolMode::Global, EventPoolMode::PerQueue}) {
    HalRuntime rt(0, mode);
    auto d = cpu(rt, 2);
    HefraFence f;
    CHECK(d->queue_execute(1, {}, command(d, [](void *) { return status(); }), f).code == HEFRA_STATUS_OUT_OF_MEMORY);
    OK(rt.drain());
    CHECK(f.points().empty() && rt.pool_free() == 0);
  }
}

void fifo_and_join() {
  HalRuntime rt(4);
  auto d = cpu(rt, 2);
  Gate gate;
  std::atomic<int> phase{0};
  auto first = command(d, [&](void *) {
    gate.pause();
    CHECK(phase.fetch_add(1) == 0);
    return status();
  });
  const auto f1 = submit(d, 0, {}, first);
  gate.arrived.wait();
  // No explicit wait: queue order alone must serialize these commands.
  const auto f2 = submit(d, 0, {}, command(d, [&](void *) {
    CHECK(phase.fetch_add(1) == 1);
    return status();
  }));
  gate.open();
  const auto noop = [](void *) { return status(); };
  const auto other_queue = submit(d, 1, {}, command(d, noop));
  CHECK(f1.points().size() == 1 && f2.points().size() == 1 && other_queue.points().size() == 1);
  CHECK(f1.points()[0].first == f2.points()[0].first);
  CHECK(f1.points()[0].second < f2.points()[0].second);
  CHECK(f2.points()[0].first != other_queue.points()[0].first);
  HefraFence merged, joined;
  OK(fence_join(f2, f1, merged));
  CHECK(merged.points() == f2.points());
  OK(fence_join(other_queue, merged, joined));
  auto expected = f2.points();
  expected.push_back(other_queue.points()[0]);
  std::sort(expected.begin(), expected.end());
  CHECK(joined.points() == expected);
  CHECK(joined.instance_id() == f1.instance_id());
  OK(rt.await(joined));
  CHECK(phase == 2);

  HefraFence unused;
  REJECT(d->queue_execute(0, {}, first, unused));  // healthy queue, already submitted
  REJECT(first->begin());
  HalRuntime separate(1);
  auto foreign = cpu(separate, 1);
  const auto foreign_f = submit(foreign, 0, {}, command(foreign, noop));
  CHECK(f1.instance_id() != foreign_f.instance_id());
  REJECT(fence_join(f1, foreign_f, unused));
  REJECT(rt.await(foreign_f));
  REJECT(d->queue_execute(0, foreign_f, command(d, noop), unused));
  OK(rt.drain());
  OK(separate.drain());
  CHECK(rt.pool_free() == 4 && separate.pool_free() == 1);
}

void pinned_retirement() {
  HalRuntime rt(3);
  auto d = cpu(rt, 2);
  Gate a, b, cleanup;
  // On retiring A, its last capture announces its destruction and blocks. B
  // has already pinned A's event. Neither pin nor lock may hold A's captures.
  auto held = std::shared_ptr<int>(new int(42), [&](int *p) { delete p; cleanup.pause(); });
  auto fa = submit(d, 0, {}, command(d, [held = std::move(held), &a](void *) {
    a.pause(); return status();
  }));
  a.arrived.wait();
  auto fb = submit(d, 1, fa, command(d, [&](void *) { b.pause(); return status(); }));
  a.open();
  cleanup.arrived.wait();
  b.arrived.wait();
  OK(rt.await(fa)); // logical success published; lock-external retirement still in flight
  CHECK(rt.pool_free() == 1);
  cleanup.open();
  OK(rt.await(submit(d, 0, fa, command(d, [](void *) { return status(); }))));
  b.open();
  OK(rt.await(fb));
  OK(rt.drain());
  CHECK(rt.pool_free() == 3);
}

void asynchronous_error(EventPoolMode mode) {
  constexpr size_t queues = 3;
  HalRuntime rt(mode == EventPoolMode::Global ? queues : 1, mode);
  auto d = cpu(rt, 3);
  Gate gate;
  std::atomic<unsigned> ran{0};
  auto buf = allocate(d, 64, HEFRA_FORMAT_RAW_BYTES);
  auto failing = command(d, [buf, &gate](void *) {
    gate.pause();
    CHECK(buf->byte_length == 64);
    return status(HEFRA_STATUS_DEVICE_ERROR, "injected CPU failure");
  });
  buf.reset();
  auto mark = [&ran](void *) { ++ran; return status(); };
  const auto failed = submit(d, 0, {}, failing);
  gate.arrived.wait();
  std::future<HefraStatus> next;
  if (mode == EventPoolMode::PerQueue) {
    // Queue 0 must not borrow either idle queue's slot. Its submitter can
    // only return the injected error, without publishing another epoch.
    std::promise<void> starting;
    auto started = starting.get_future();
    next = std::async(std::launch::async, [&, starting = std::move(starting)]() mutable {
      HefraFence signal;
      starting.set_value();
      auto st = d->queue_execute(0, {}, command(d, mark), signal);
      CHECK(signal.points().empty());
      return st;
    });
    started.wait();
  }
  const auto pending = submit(d, 1, failed, command(d, mark));
  const auto downstream = submit(d, 2, pending, command(d, mark));
  CHECK(d->live_allocs() == 1 && rt.pool_free() == 0);
  gate.open();
  if (next.valid()) CHECK(next.get().code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(rt.await(failed).code == HEFRA_STATUS_DEVICE_ERROR);
  REJECT(rt.await(pending));
  REJECT(rt.await(downstream));
  HefraFence unused;
  REJECT(d->queue_execute(2, failed, command(d, mark), unused));
  // Drain must finish reclamation even though the runtime reports failure.
  CHECK(rt.drain().code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(ran == 0);
  CHECK(d->live_allocs() == 0);
  CHECK(rt.pool_free() == queues);
}

constexpr Dim3 kGrid{2, 2, 2}, kBlock{4, 2, 1};
constexpr uint64_t kSalt = UINT64_C(0x100000007);
constexpr auto kFormat = HEFRA_FORMAT_CANONICAL_U64_LE;
constexpr uint64_t kScratch = 64;

int32_t sum_group(const HefraCpuDispatchState *s, const HefraCpuWorkgroupState *w) {
  CHECK(s && w);
  CHECK(s->abi_version == HEFRA_DISPATCH_ABI_VERSION && s->struct_size == sizeof(*s));
  CHECK(w->struct_size == sizeof(*w));
  CHECK(s->binding_count == 3 && s->constant_count == 2);
  CHECK(s->binding_ptrs && s->binding_lengths && s->constants);
  CHECK(s->constants[0] == 7 && s->constants[1] == kSalt);
  for (unsigned axis = 0; axis < 3; ++axis) {
    CHECK(s->workgroup_count[axis] == kGrid[axis] && s->workgroup_size[axis] == kBlock[axis]);
    CHECK(w->workgroup_id[axis] < kGrid[axis]);
  }
  const unsigned i = w->workgroup_id[0] + kGrid[0] * (w->workgroup_id[1] + kGrid[1] * w->workgroup_id[2]);
  CHECK(w->local_scratch && w->local_scratch_bytes >= kScratch);
  CHECK(reinterpret_cast<uintptr_t>(w->local_scratch) % 64 == 0);
  for (unsigned j = 0; j < 3; ++j) {
    CHECK(s->binding_ptrs[j] && reinterpret_cast<uintptr_t>(s->binding_ptrs[j]) % 32 == 0);
    CHECK(s->binding_lengths[j] >= (i + 1) * sizeof(uint64_t));
  }
  auto scratch = static_cast<uint64_t *>(w->local_scratch);
  scratch[7] = static_cast<const uint64_t *>(s->binding_ptrs[0])[i];
  static_cast<uint64_t *>(s->binding_ptrs[2])[i] = scratch[7] +
      2 * static_cast<const uint64_t *>(s->binding_ptrs[1])[i] + s->constants[1] + s->binding_lengths[i % 3];
  return HEFRA_STATUS_OK;
}

Executable load_sum(const Device &d, std::shared_ptr<void> owner = {}) {
  static const uint8_t access[] = {HEFRA_BINDING_RO, HEFRA_BINDING_RO, HEFRA_BINDING_RW};
  static const uint8_t formats[] = {kFormat, kFormat, kFormat};
  static const uint32_t align[] = {32, 32, 32};
  static const uint16_t in_place[][2] = {{0, 2}};
  static const HefraCpuKernelMeta entry{"sum_group", sum_group, 3, 2, access, formats, align,
                                         {4, 2, 1}, kScratch, 64, 1, in_place};
  static const HefraCpuExportTable table{HEFRA_DISPATCH_ABI_VERSION, sizeof(HefraCpuExportTable),
                                          0x1234, 1, 0, &entry};
  const LengthRules rules{{{8, 8, 0, kFormat}, {64, 0, 0, kFormat}, {8, 8, 0, kFormat}}};
  Executable exe;
  auto mismatch = rules;
  mismatch[0][1].format = HEFRA_FORMAT_CANONICAL_U32_LE;
  REJECT(load_cpu_table(d, &table, table.target_triple_hash, mismatch, exe));
  REJECT(load_cpu_table(d, &table, table.target_triple_hash + 1, rules, exe));
  OK(load_cpu_table(d, &table, table.target_triple_hash, rules, exe, std::move(owner)));
  return exe;
}

void dispatch_results_and_lifetime() {
  HalRuntime rt(2);
  auto d = cpu(rt, 1);
  auto owner = std::make_shared<int>(123);
  std::weak_ptr<void> weak_code = owner;
  auto exe = load_sum(d, std::move(owner));
  auto input = allocate(d, 384, kFormat), output = allocate(d, 192, kFormat);
  auto in = static_cast<uint64_t *>(input->device_ptr);
  auto out = static_cast<uint64_t *>(output->device_ptr);
  for (unsigned i = 0; i != 48; ++i) in[i] = 100 + i;
  std::fill_n(out, 24, UINT64_MAX);
  Buffer view;
  OK(input->subspan(32, 256, view));

  Gate gate;
  auto cb = recording(d);
  // A callback can return before the ticket completes (for example, after
  // enqueuing a copy). Its captures must survive the rest of the submission.
  auto capture = std::make_shared<int>(42);
  std::weak_ptr<int> weak_capture = capture;
  OK(cb->callback([capture = std::move(capture)](void *) {
    CHECK(*capture == 42);
    return status();
  }));
  OK(cb->callback([&gate](void *) { gate.pause(); return status(); }));
  {
    std::vector<HefraBindingSpan> spans{{view, 32, 64}, {view, 160, 80}, {output, 32, 96}};
    std::vector<uint64_t> constants{7, kSalt};
    OK(cb->dispatch(exe, 0, kGrid, kBlock, 0, spans, constants));
    constants.assign(2, 0);
    spans.clear();
  }
  OK(cb->finalize());
  exe.reset();
  view.reset();
  input.reset();
  const auto fence = submit(d, 0, {}, cb);
  gate.arrived.wait();
  CHECK(!weak_capture.expired() && !weak_code.expired() && d->live_allocs() == 2);
  gate.open();
  OK(rt.await(fence));
  const uint64_t lengths[] = {64, 80, 96};
  for (unsigned i = 0; i != 24; ++i) {
    if (i < 4 || i >= 12) CHECK(out[i] == UINT64_MAX);
    else {
      const unsigned group = i - 4;
      CHECK(out[i] == (108 + group) + 2 * (124 + group) + kSalt + lengths[group % 3]);
    }
  }
  output.reset();
  OK(rt.drain());
  CHECK(weak_capture.expired() && weak_code.expired());
  CHECK(d->live_allocs() == 0 && rt.pool_free() == 2);
}

void failure_in_workgroup() {
  HalRuntime rt(1);
  auto d = cpu(rt, 1);
  HefraCpuKernelMeta k{};
  k.entry_name = "injected_workgroup_failure";
  k.fn = [](const HefraCpuDispatchState *, const HefraCpuWorkgroupState *w) -> int32_t {
    return w->workgroup_id[0] == 17 ? HEFRA_STATUS_DEVICE_ERROR : HEFRA_STATUS_OK;
  };
  HefraCpuExportTable table{HEFRA_DISPATCH_ABI_VERSION, sizeof(table), 42, 1, 0, &k};
  Executable exe;
  OK(load_cpu_table(d, &table, 42, {{}}, exe));
  auto cb = recording(d);
  OK(cb->dispatch(exe, 0, {64,2,1}, {1,1,1}, 0, {}, {}));
  OK(cb->callback([](void *) { fail(__LINE__, "ran command after failed dispatch"); return status(); }));
  OK(cb->finalize());
  CHECK(rt.await(submit(d, 0, {}, cb)).code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(rt.drain().code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(rt.pool_free() == 1);
}

void output_outlives_runtime() {
  Buffer output;
  const auto baseline = hefra_vm_live_refs();
  std::weak_ptr<HefraDevice> dev;
  {
    HalRuntime rt(1);
    auto d = cpu(rt, 1);
    dev = d;
    auto b = allocate(d, 64, HEFRA_FORMAT_RAW_BYTES);
    HefraVmRef *raw = b.get();
    CHECK(hefra_vm_ref_type_of(raw) == HEFRA_REF_BUFFER && raw->ref_count == 1);
    hefra_vm_ref_retain(raw);
    Buffer copy = b;
    CHECK(raw->ref_count == 3);
    b.reset();
    copy.reset();
    CHECK(raw->ref_count == 1); // the VM is now the sole owner
    OK(static_cast<HefraBuffer *>(raw)->subspan(3, 48, output));
    CHECK(raw->ref_count == 2);
    hefra_vm_ref_release(raw); // the subspan alone owns the root
    OK(output->subspan(4, 12, output)); // alias the output argument; flatten to root
    auto cb = recording(d);
    OK(cb->fill_buffer(output, 0, 12, UINT64_C(0x8877665544332211)));
    OK(cb->finalize());
    submit(d, 0, {}, cb); // discard the logical fence; closing still drains
  }
  CHECK(hefra_vm_live_refs() == baseline + 2 && !dev.expired() && output->owner_device->live_allocs() == 1);
  uint64_t word;
  std::memcpy(&word, output->device_ptr, sizeof(word));
  CHECK(word == UINT64_C(0x8877665544332211));
  auto *leaf = output.get();
  hefra_vm_ref_retain(leaf);
  output.reset();
  CHECK(!dev.expired() && leaf->ref_count == 1 && leaf->owner_device->live_allocs() == 1);
  hefra_vm_ref_release(leaf);
  CHECK(hefra_vm_live_refs() == baseline && dev.expired());
}

void dispatch_validation() {
  HalRuntime rt(1);
  auto d = cpu(rt, 1);
  auto exe = load_sum(d);
  auto arena = allocate(d, 1024, HEFRA_FORMAT_RAW_BYTES);
  Buffer typed, inner;
  OK(arena->subspan(64, 512, kFormat, typed));
  OK(typed->subspan(32, 384, inner));
  CHECK(inner->root_alloc_id == arena->root_alloc_id && inner->checked_abs_offset == 96);
  auto wrong_format = allocate(d, 512, HEFRA_FORMAT_CANONICAL_U32_LE);
  using Spans = std::vector<HefraBindingSpan>;
  const Spans valid{{inner, 0, 64}, {inner, 128, 80}, {inner, 224, 96}};
  auto record = [&](Spans spans, std::vector<uint64_t> constants = {7, kSalt},
                    Dim3 grid = kGrid, Dim3 block = kBlock, uint32_t shared = 0) {
    return recording(d)->dispatch(exe, 0, grid, block, shared, spans, constants);
  };
  OK(record(valid));
  REJECT(record(valid, {7}));
  REJECT(record(valid, {7, kSalt}, {2, 0, 2}));
  REJECT(record(valid, {7, kSalt}, kGrid, {4, 1, 1}));
  REJECT(record(valid, {7, kSalt}, kGrid, kBlock, 1));
  REJECT(record(valid, {UINT64_MAX / 8 + 1, kSalt})); // multiplier overflows
  REJECT(record(valid, {UINT64_MAX / 8, kSalt}));     // base addition overflows

  auto replace = [&](size_t slot, HefraBindingSpan span) {
    auto spans = valid;
    spans[slot] = std::move(span);
    return record(std::move(spans));
  };
  REJECT(replace(0, {wrong_format, 0, 64}));
  REJECT(replace(0, {inner, 8, 64}));     // element aligned, not contract aligned
  REJECT(replace(0, {inner, 0, 56}));     // less than 8 + 8*7
  REJECT(replace(1, {inner, 128, 56}));   // less than static minimum
  REJECT(replace(2, {inner, 352, 64}));   // within arena, outside inner view
  REJECT(replace(2, {inner, 128, 80}));   // undeclared exact RO/RW alias
  REJECT(replace(2, {typed, 64, 64}));    // declared pair, only partial overlap
  REJECT(replace(2, {typed, 32, 96}));    // same address but not same span
  OK(replace(2, {typed, 32, 64}));        // exact declared alias, different handles
  OK(replace(1, {typed, 64, 80}));        // partial overlap with binding 0: both RO
}

#ifdef HEFRA_HAS_DRIVER_TEST
void check_cuda(int line, const char *expr, CUresult r) {
  if (r == CUDA_SUCCESS) return;
  const char *why = nullptr;
  cuGetErrorName(r, &why);
  fail(line, expr, why ? why : "CUDA driver failure");
}
#define CUDA_OK(expr) check_cuda(__LINE__, #expr, (expr))

std::vector<char> read_cubin(const char *path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail(__LINE__, "cannot open CUBIN", path);
  std::vector<char> image{std::istreambuf_iterator<char>(f), {}};
  CHECK(!image.empty() && !f.bad());
  return image;
}

constexpr unsigned kProbeBlock = 8, kProbeGroups = 2;
constexpr size_t kProbeBytes = kProbeBlock * kProbeGroups * sizeof(uint64_t);
Executable load_probe(const Device &d) {
  const uint8_t access[] = {HEFRA_BINDING_RO, HEFRA_BINDING_RW}, formats[] = {kFormat, kFormat};
  const uint32_t align[] = {8, 8};
  CUdevice gpu;
  int major, minor;
  CUDA_OK(cuDeviceGet(&gpu, 0));
  CUDA_OK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gpu));
  CUDA_OK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu));
  const unsigned sm = static_cast<unsigned>(major * 10 + minor);
  const HefraCudaKernelMeta meta{HEFRA_DISPATCH_ABI_VERSION, sizeof(HefraCudaKernelMeta), "fence_probe",
                                 sm, 0, 2, 1, access, formats, align, {kProbeBlock, 1, 1}, 0, 0, nullptr};
  const LengthRules rules{{{kProbeBytes, 0, 0, kFormat}, {kProbeBytes, 0, 0, kFormat}}};
  Executable exe;
  auto load = [&](const std::vector<char> &image, const HefraCudaKernelMeta &m) {
    return load_cuda_cubin(d, image.data(), image.size(), &m, 1, rules, exe);
  };
  const auto image = read_cubin(std::getenv("HEFRA_TEST_CUBIN"));
  auto wrong = meta;
  wrong.target_sm = sm - 1;
  CHECK(load(image, wrong).code == HEFRA_STATUS_UNSUPPORTED && !exe);
  wrong = meta;
  wrong.target_feature_flags = 1;
  CHECK(load(image, wrong).code == HEFRA_STATUS_UNSUPPORTED && !exe);
  if (const char *path = std::getenv("HEFRA_TEST_WRONG_SM_CUBIN"))
    CHECK(load(read_cubin(path), meta).code == HEFRA_STATUS_UNSUPPORTED && !exe);
  OK(load(image, meta));
  return exe;
}

void cuda_dispatch() {
  constexpr size_t capacity = 2;
  HalRuntime rt(capacity);
  Device d;
  OK(rt.cuda_device(0, 2, d));
  CHECK(d->is_cuda());
  auto exe = load_probe(d);
  // Canary words surround each binding; pass a scalar with nonzero upper bits.
  constexpr size_t pad = sizeof(uint64_t), bytes = kProbeBytes + 2 * pad;
  constexpr uint64_t pattern = UINT64_C(0x123456789abcdef0);
  Buffer input, output;
  OK(d->allocate(bytes, 64, HEFRA_BUFFER_USAGE_TRANSFER | HEFRA_BUFFER_USAGE_DISPATCH_RO, kFormat, input));
  OK(d->allocate(bytes, 64, HEFRA_BUFFER_USAGE_TRANSFER | HEFRA_BUFFER_USAGE_DISPATCH_RW, kFormat, output));
  void *host = nullptr;
  auto prep = recording(d);
  OK(prep->callback([&host](void *) {
    CUDA_OK(cuMemAllocHost(&host, bytes)); // HAL context current inside the callback
    return status();
  }));
  OK(prep->fill_buffer(input, 0, bytes, 0));
  OK(prep->fill_buffer(input, pad, kProbeBytes, pattern));
  OK(prep->fill_buffer(output, 0, bytes, UINT64_MAX));
  OK(prep->finalize());

  auto compute = recording(d);
  OK(compute->dispatch(exe, 0, {kProbeGroups, 1, 1}, {kProbeBlock, 1, 1}, 0,
                       {{input, pad, kProbeBytes}, {output, pad, kProbeBytes}}, {kSalt}));
  OK(compute->callback([output, &host](void *stream) {
    CHECK(stream && host);
    CUDA_OK(cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(output->device_ptr), bytes,
                              static_cast<CUstream>(stream)));
    return status();
  }));
  OK(compute->finalize());
  exe.reset();
  input.reset();
  output.reset(); // only recorded commands now own the buffers/module
  const auto filled = submit(d, 0, {}, prep);
  const auto result = submit(d, 1, filled, compute);
  OK(rt.await(result)); // no driver synchronize or default-stream readback
  const auto *words = static_cast<const uint64_t *>(host);
  CHECK(words[0] == UINT64_MAX && words[bytes / pad - 1] == UINT64_MAX);
  for (unsigned i = 0; i < kProbeGroups * kProbeBlock; ++i) CHECK(words[1 + i] == pattern + kSalt + i);
  OK(rt.await(submit(d, 0, {}, command(d, [host](void *) {
    CUDA_OK(cuMemFreeHost(host));
    return status();
  }))));
  OK(rt.drain());
  CHECK(d->live_allocs() == 0 && rt.pool_free() == capacity);
}

void cuda_group(EventPoolMode mode) {
  HalRuntime rt(mode == EventPoolMode::Global ? 2 : 1, mode);
  Device d;
  OK(rt.cuda_device(0, 2, d));
  std::vector<HefraFence> signals;
  bool issued = false, aborted = false;
  auto issue = [&](const auto &streams) {
    CHECK(streams.size() == 2 && !issued);
    issued = true;
    for (auto *s : streams) OK(s->enqueue([](void *p) { CHECK(p); return status(); }));
    return status();
  };
  auto abort_group = [&] { CHECK(!aborted); aborted = true; };
  std::vector<QueueTarget> targets{{d,0,{}}, {d,1,{}}};
  targets.push_back(targets[0]);
  const auto expected = mode == EventPoolMode::Global ? HEFRA_STATUS_OUT_OF_MEMORY : HEFRA_STATUS_INVALID_ARGUMENT;
  CHECK(rt.queue_execute_group(targets, issue, abort_group, signals).code == expected);
  CHECK(!issued && !aborted && signals.empty());
  targets.pop_back();
  if (mode == EventPoolMode::PerQueue) {
    Gate busy;
    // Rank 1's slot is occupied. A waiting group must not take rank 0's
    // slot (or submit lock) while it waits for rank 1 to become available.
    submit(d, 1, {}, command(d, pause_queue(busy)));
    busy.arrived.wait();
    std::promise<void> started;
    auto entering = started.get_future();
    auto group = std::async(std::launch::async, [&] {
      started.set_value();
      return rt.queue_execute_group(targets, issue, abort_group, signals);
    });
    entering.wait();
    OK(rt.await(submit(d, 0, {}, command(d, [](void *) { return status(); }))));
    busy.open();
    OK(group.get());
  } else {
    OK(rt.queue_execute_group(targets, issue, abort_group, signals));
  }
  CHECK(issued && !aborted && signals.size() == 2);
  targets[0].wait = signals[1]; targets[1].wait = signals[0];
  issued = false;
  auto old = signals;
  Gate partial_work;
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<int> held = owner;
  auto partial = [&, owner = std::move(owner)](const auto &streams) {
    CHECK(*owner == 1 && !issued && streams.size() == 2);
    issued = true;
    // Rank 0 has real work in flight when rank 1 fails before enqueue.
    OK(streams.front()->enqueue(pause_queue(partial_work)));
    return status(HEFRA_STATUS_DEVICE_ERROR, "injected partial group");
  };
  REJECT(rt.queue_execute_group(targets, std::move(partial), abort_group, signals));
  CHECK(issued && aborted && signals[0].points() == old[0].points() && signals[1].points() == old[1].points());
  partial_work.arrived.wait();
  CHECK(!held.expired()); // no signal, but the group must still own all rank captures
  partial_work.open();
  REJECT(rt.drain());
  CHECK(held.expired() && rt.pool_free() == 2);
}

void cuda_partial_enqueue() {
  HalRuntime rt(1);
  Device d;
  OK(rt.cuda_device(0, 1, d));
  Buffer buf;
  OK(d->allocate(64, 64, HEFRA_BUFFER_USAGE_TRANSFER, HEFRA_FORMAT_RAW_BYTES, buf));
  auto owner = std::make_shared<Buffer>(std::move(buf));
  struct Marker { std::weak_ptr<Buffer> owner; std::atomic<bool> done{false}; } marker{owner};
  auto partial = command(d, [owner = std::move(owner), &marker](void *raw) {
    auto stream = static_cast<CUstream>(raw);
    CHECK(stream);
    const auto &b = *owner;
    CUDA_OK(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(b->device_ptr), 0xa5, b->byte_length, stream));
    CUDA_OK(cuLaunchHostFunc(stream, [](void *p) {
      auto &m = *static_cast<Marker *>(p);
      CHECK(!m.owner.expired()); // capture must survive to stream completion even without a signal
      m.done = true;
    }, &marker));
    return status(HEFRA_STATUS_DEVICE_ERROR, "injected after CUDA enqueue");
  });
  HefraFence signal;
  const auto s = d->queue_execute(0, {}, partial, signal);
  CHECK(s.code == HEFRA_STATUS_DEVICE_ERROR && std::strcmp(s.message, "injected after CUDA enqueue") == 0);
  CHECK(signal.points().empty());
  CHECK(rt.drain().code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(marker.done && marker.owner.expired());
  CHECK(d->live_allocs() == 0 && rt.pool_free() == 1);
}
#endif

// Exercise the exact CUDA submission scheduler on CPU-only builders. The fake
// device can hold completion back independently of submission and record.
struct TestEvent final : detail::NativeEvent {
  std::atomic<bool> &complete;
  bool recorded = false;
  explicit TestEvent(std::atomic<bool> &done) : complete(done) {}
  HefraStatus query(bool &ready) override { CHECK(recorded); ready = complete; return {}; }
  HefraStatus synchronize() override { return {}; }
};
struct TestStream final : detail::NativeStream {
  bool fail_record = false;
  HefraStatus wait(detail::NativeEvent &e) override {
    CHECK(static_cast<TestEvent &>(e).recorded);
    return {};
  }
  HefraStatus enqueue(const QueueCallback &cb) override { return cb(this); }
  HefraStatus record(detail::NativeEvent &e) override {
    if (fail_record) return status(HEFRA_STATUS_DEVICE_ERROR, "injected group record failure");
    static_cast<TestEvent &>(e).recorded = true;
    return {};
  }
  HefraStatus synchronize() override { return {}; }
};
struct TestBackend final : detail::Backend {
  std::atomic<bool> complete{true};
  bool cuda() const noexcept override { return true; }
  HefraStatus stream(std::unique_ptr<detail::NativeStream> &out) override {
    out = std::make_unique<TestStream>();
    return {};
  }
  HefraStatus event(std::unique_ptr<detail::NativeEvent> &out) override {
    out = std::make_unique<TestEvent>(complete);
    return {};
  }
  HefraStatus allocate(uint64_t, uint32_t, void *&) override { return status(HEFRA_STATUS_UNSUPPORTED); }
  void free(void *) noexcept override {}
  HefraStatus copy(void *, void *, const void *, uint64_t) override { return status(HEFRA_STATUS_UNSUPPORTED); }
  HefraStatus fill(void *, void *, uint64_t, uint64_t) override { return status(HEFRA_STATUS_UNSUPPORTED); }
};

void parallel_submission() {
  HalRuntime rt(12);
  auto backend = std::make_shared<TestBackend>();
  Device a, b;
  OK(rt.add(backend, 3, a));
  OK(rt.add(backend, 3, b));
  auto noop = [](void *) { return status(); };
  auto init = submit(a, 0, {}, command(a, noop));
  OK(rt.drain());
  REJECT(rt.start_cuda_workers({a, a}, true));
  OK(rt.start_cuda_workers({a, b}, true));
  backend->complete = false;
  HefraFence unused;
  REJECT(a->queue_execute(2, {}, command(a, noop), unused));
  Gate producer, group;
  std::thread::id ta, tb, tc;
  const auto vm = std::this_thread::get_id();
  auto fa = submit(a, 0, init, command(a, [&](void *) {
    ta = std::this_thread::get_id();
    producer.pause();
    return status();
  }));
  producer.arrived.wait();
  CHECK(fa.points()[0].second == 2 && ta != vm);
  std::atomic<int> order{0};
  auto fb = submit(b, 0, fa, command(b, [&](void *) {
    CHECK(order++ == 0 && tb == std::this_thread::get_id());
    return status();
  }));
  fa = {}; // the waiting job must own a snapshot, not a borrowed VM register
  std::promise<void> independent, consumer;
  submit(b, 1, {}, command(b, [&](void *) {
    tb = std::this_thread::get_id();
    independent.set_value();
    return status();
  }));
  independent.get_future().wait(); // Q0 is stalled, but Q1 can still run
  CHECK(tb != ta && tb != vm && order == 0);
  std::vector<HefraFence> parts;
  OK(rt.queue_execute_group({{a, 2, {}}, {b, 2, fb}}, [&](const auto &) {
    tc = std::this_thread::get_id();
    CHECK(order++ == 1);
    group.pause();
    return status();
  }, [] { CHECK(false); }, parts));
  producer.open();
  group.arrived.wait();
  CHECK(tc != ta && tc != tb && tc != vm);
  // A second group has no explicit waits. It may not pass the first one.
  OK(rt.queue_execute_group({{b, 2, {}}, {a, 2, {}}}, [&](const auto &) {
    CHECK(tc == std::this_thread::get_id() && order++ == 2);
    return status();
  }, [] { CHECK(false); }, parts));
  HefraFence joined;
  OK(fence_join(parts[0], parts[1], joined));
  CHECK(joined.points().size() == 2 && joined.points()[0].second == 2 && joined.points()[1].second == 2);
  auto end = submit(a, 1, joined, command(a, [&](void *) {
    CHECK(ta == std::this_thread::get_id() && order++ == 3);
    consumer.set_value();
    return status();
  }));
  group.open();
  consumer.get_future().wait(); // all submitted, no GPU event has completed
  CHECK(rt.pool_free() == 4);
  backend->complete = true;
  OK(rt.await(end));
  OK(rt.drain());
  CHECK(rt.pool_free() == 12);
}

// Two disjoint peer copies issue to distinct destinations on the same Comm
// Worker. A single destination event must protect *both* endpoint consumers.
void worker_transfers() {
  HalRuntime rt(8);
  auto backend = std::make_shared<TestBackend>();
  backend->complete = false;
  std::vector<Device> devices(4);
  for (auto &d : devices) OK(rt.add(backend, 3, d));
  OK(rt.start_cuda_workers(devices, true));
  Gate first;
  std::thread::id worker;
  std::atomic<unsigned> submitted{0};
  std::promise<void> second, consumers[2];
  std::vector<HefraFence> a, b;
  auto owner = std::make_shared<int>(0);
  std::weak_ptr<int> held = owner;
  OK(rt.queue_execute_group({{devices[1], 2, {}}}, [&, pin = std::move(owner)](const auto &streams) {
    CHECK(streams.size() == 1 && pin);
    worker = std::this_thread::get_id();
    first.pause();
    return status();
  }, [] { CHECK(false); }, a, [&] { ++submitted; }));
  first.arrived.wait();
  CHECK(worker != std::this_thread::get_id() && a.size() == 1 && a[0].points().size() == 1);
  OK(rt.queue_execute_group({{devices[3], 2, {}}}, [&](const auto &streams) {
    CHECK(streams.size() == 1 && std::this_thread::get_id() == worker && submitted == 1);
    return status();
  }, [] { CHECK(false); }, b, [&] { ++submitted; second.set_value(); }));
  CHECK(b.size() == 1 && b[0].points()[0].first != a[0].points()[0].first && !submitted);
  for (unsigned i : {0, 1}) {
    submit(devices[i], 0, a[0], command(devices[i], [&, i](void *) {
      CHECK(submitted && !held.expired());
      consumers[i].set_value();
      return status();
    }));
  }
  first.open();
  second.get_future().wait();
  for (auto &c : consumers) c.get_future().wait();
  CHECK(submitted == 2 && !held.expired() && rt.pool_free() == 4);
  backend->complete = true;
  OK(rt.drain());
  CHECK(held.expired() && rt.pool_free() == 8);
}

void worker_fanout() {
  for (size_t n : {62, 63, 64}) { // 63/64/65 local submitters including communication
    HalRuntime rt(n + 1);
    std::vector<Device> devices(n);
    for (auto &d : devices) OK(rt.add(std::make_shared<TestBackend>(), 3, d));
    OK(rt.start_cuda_workers(devices, true));
    Gate source;
    auto point = submit(devices[0], 0, {}, command(devices[0], [&](void *) {
      source.pause();
      return status();
    }));
    source.arrived.wait();
    std::atomic<size_t> count{0};
    for (size_t i = 1; i < n; ++i) {
      auto &d = devices[i];
      submit(d, 0, point, command(d, [&](void *) { ++count; return status(); }));
      // Establish a blocked queue head on every device before publishing.
      OK(rt.await(submit(d, 1, {}, command(d, [](void *) { return status(); }))));
    }
    CHECK(count == 0);
    source.open();
    OK(rt.drain());
    CHECK(count == n - 1 && rt.pool_free() == n + 1);
  }
}

void worker_backpressure_and_close() {
  // A group needs every slot. Repeatedly alternate producer/collective with
  // no waits on the caller and discard all but the final joined points.
  HalRuntime rt(2);
  Device a, b;
  OK(rt.add(std::make_shared<TestBackend>(), 2, a));
  OK(rt.add(std::make_shared<TestBackend>(), 3, b));
  OK(rt.start_cuda_workers({a, b}, true));
  std::atomic<int> groups{0};
  auto noop = [](void *) { return status(); };
  HefraFence previous;
  for (int i = 0; i < 100; ++i) {
    auto x = submit(a, 0, previous, command(a, noop));
    auto y = submit(b, 0, previous, command(b, noop));
    std::vector<HefraFence> parts;
    OK(rt.queue_execute_group({{a, 1, x}, {b, 2, y}}, [&, i](const auto &) {
      CHECK(groups++ == i);
      return status();
    }, [] { CHECK(false); }, parts));
    OK(fence_join(parts[0], parts[1], previous));
  }
  // Finish the pool pressure phase first. Otherwise A could pin the last
  // group's second event and leave no slot for the admission probe below.
  OK(rt.drain());
  Gate busy;
  auto source = submit(a, 0, previous, command(a, [&](void *) { busy.pause(); return status(); }));
  busy.arrived.wait();
  std::atomic<bool> ran{false};
  auto last = submit(b, 0, source, command(b, [&](void *) { ran = true; return status(); }));
  auto closed = std::async(std::launch::async, [&] { return rt.close(); });
  // B's independent public lane can retire on the remaining event. Keep A
  // blocked until close actually stops admission, not just until async starts.
  HefraFence probe;
  for (;;) {
    auto st = b->queue_execute(1, {}, command(b, noop), probe);
    if (st.code) { CHECK(st.code == HEFRA_STATUS_DEVICE_ERROR); break; }
    OK(rt.await(probe));
  }
  CHECK(!ran && closed.wait_for(std::chrono::seconds(0)) != std::future_status::ready);
  busy.open();
  OK(closed.get());
  CHECK(ran && groups == 100 && rt.pool_free() == 2);
  OK(rt.await(last));
  OK(rt.close());
  REJECT(b->queue_execute(0, {}, command(b, noop), last));
}

void worker_record_failure(bool single_target) {
  HalRuntime rt(2);
  Device a, b;
  OK(rt.add(std::make_shared<TestBackend>(), 2, a));
  OK(rt.add(std::make_shared<TestBackend>(), 2, b));
  OK(rt.start_cuda_workers({a, b}, true));
  int submitted = 0, aborted = 0;
  std::vector<HefraFence> parts;
  std::vector<QueueTarget> targets{{b, 1, {}}};
  if (!single_target) targets.push_back({a, 1, {}});
  for (bool inject : {false, true}) {
    OK(rt.queue_execute_group(targets, [inject](const auto &streams) {
      static_cast<TestStream *>(streams.back())->fail_record = inject;
      return status();
    }, [&] { ++aborted; }, parts, [&] { ++submitted; }));
    if (!inject) OK(rt.drain());
  }
  CHECK(rt.drain().code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(submitted == 1 && aborted == 1 && rt.pool_free() == 2);
}

void worker_failure() {
  HalRuntime rt(2);
  Device a, b;
  OK(rt.add(std::make_shared<TestBackend>(), 2, a));
  OK(rt.add(std::make_shared<TestBackend>(), 2, b));
  OK(rt.start_cuda_workers({a, b}, true));
  std::atomic<int> aborted{0};
  Gate failure;
  std::vector<HefraFence> parts;
  auto capture = std::make_shared<int>(0);
  std::weak_ptr<int> held = capture;
  OK(rt.queue_execute_group({{a, 1, {}}, {b, 1, {}}}, [&](const auto &) {
    failure.pause();
    return status(HEFRA_STATUS_DEVICE_ERROR, "worker group failure");
  }, [&] { ++aborted; }, parts));
  failure.arrived.wait();
  auto last = submit(b, 0, parts[0], command(b, [capture = std::move(capture)](void *) {
    CHECK(false);
    return status();
  }));
  CHECK(!held.expired());
  failure.open();
  CHECK(rt.await(last).code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(rt.drain().code == HEFRA_STATUS_DEVICE_ERROR);
  CHECK(held.expired() && aborted == 1 && rt.pool_free() == 2);
}

void run(const char *name, void (*test)()) {
  // Bound deadlock regressions as failures, never use time to establish order.
  auto done = std::async(std::launch::async, test);
  if (done.wait_for(std::chrono::seconds(60)) != std::future_status::ready)
    fail(__LINE__, name, "timed out (possible scheduler deadlock)");
  done.get();
}
#ifdef HEFRA_ENABLE_PROFILER
// Drive the real Worker/Progress paths with the above deterministic mock
// backend, including the reversed order of the second group's destinations.
void trace_workers(const char *mode) {
  const bool error = !std::strcmp(mode, "failure"), overflow = !std::strcmp(mode, "overflow");
  profile::Capture capture(false, 1, 0, {0, 1});
  const auto *store = profile::current.store;
  CHECK(store);
  {
    profile::Import call("hal.dispatch_range", 1, 42);
    if (error) worker_failure();
    else parallel_submission();
  }
  CHECK(bool(store->dropped) == overflow);
  if (!overflow) {
    using profile::Kind;
    auto count = [&](Kind k) {
      return std::count_if(store->events.begin(), store->events.end(), [=](const auto &e) {
        if (!e.id || e.kind != k) return false;
        CHECK(e.job && e.call && e.end >= e.start);
        CHECK(store->events[e.job - 1].kind == Kind::Job);
        CHECK(store->events[e.call - 1].kind == Kind::Import);
        return true;
      });
    };
    CHECK(count(Kind::Cancel) == (error ? 1 : 0));
    CHECK(count(Kind::Take) == (error ? 1 : 6));
    CHECK(count(Kind::Issue) == (error ? 3 : 8));
    CHECK(count(Kind::Publish) == (error ? 0 : 9));
    CHECK(count(Kind::Complete) == count(Kind::Publish));
    CHECK(count(Kind::Retire) == (error ? 2 : 9));
  }
  capture.finish(error ? HEFRA_STATUS_DEVICE_ERROR : HEFRA_STATUS_OK);
  CHECK(!profile::current.store);
  profile::Capture skipped(false, 2, 0, {});
  CHECK(!profile::current.store); // one-shot selection remains process-wide
}

void trace_series() {
  CHECK(!unsetenv("HEFRA_TRACE_INVOKE"));
  HalRuntime rt(4);
  Device a, b;
  OK(rt.add(std::make_shared<TestBackend>(), 2, a));
  OK(rt.add(std::make_shared<TestBackend>(), 2, b));
  OK(rt.start_cuda_workers({a, b}, true));
  auto invoke = [&] {
    profile::Import call("hal.dispatch_range", 1, 42);
    auto noop = [](void *) { return status(); };
    auto x = submit(a, 0, {}, command(a, noop));
    auto y = submit(b, 0, {}, command(b, noop));
    std::vector<HefraFence> parts;
    OK(rt.queue_execute_group({{a, 1, x}, {b, 1, y}}, [](const auto &) { return status(); },
                              [] { CHECK(false); }, parts));
    OK(rt.drain());
  };
  for (unsigned i = 1; i <= 7; ++i) {
    CHECK(!unsetenv("HEFRA_TRACE_FILE"));
    {
      profile::Capture warmup(false, i, 0, {0, 1});
      CHECK(!profile::current.store);
      invoke();
    }
    auto path = "series-" + std::to_string(i) + ".pftrace";
    std::filesystem::remove(path);
    CHECK(!setenv("HEFRA_TRACE_FILE", path.c_str(), 1));
    profile::Capture capture(false, i, 0, {0, 1});
    const auto *store = profile::current.store;
    CHECK(store && store->invocation == i);
    if (i == 1) {
      CHECK(!setenv("HEFRA_TRACE_FILE", "series-overlap.pftrace", 1));
      std::async(std::launch::async, [] {
        profile::Capture overlap(false, 99, 0, {});
        CHECK(!profile::current.store);
      }).get();
    }
    invoke();
    // The VM, both submitters, Comm and Progress each need a fresh block,
    // even though none exhausted its lease in the preceding segment.
    CHECK(!store->dropped && store->next == 5 * profile::Store::block);
    CHECK(store->events.front().id == 1 && store->events.front().kind == profile::Kind::Import);
    unsigned completed = 0;
    for (const auto &e : store->events) if (e.id) {
      CHECK(e.call == 1 && &store->events.at(e.id - 1) == &e);
      if (e.kind == profile::Kind::Complete) ++completed;
    }
    CHECK(completed == 4);
    capture.finish(HEFRA_STATUS_OK);
    CHECK(!profile::current.store && std::filesystem::file_size(path) > 0);
  }
  CHECK(!setenv("HEFRA_TRACE_FILE", "series-1.pftrace", 1));
  profile::Capture duplicate(false, 8, 0, {});
  CHECK(!profile::current.store && std::filesystem::file_size("series-1.pftrace") > 0);
}
#endif
} // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv) {
#ifdef HEFRA_ENABLE_PROFILER
  if (argc == 3 && !std::strcmp(argv[1], "--trace")) {
    if (!std::strcmp(argv[2], "series")) trace_series();
    else trace_workers(argv[2]);
    return 0;
  }
#endif
  run("parallel_submission", parallel_submission);
  run("worker_fanout", worker_fanout);
  run("worker_backpressure_and_close", worker_backpressure_and_close);
  run("worker_transfers", worker_transfers);
  run("worker_record_failure", [] { worker_record_failure(false); });
  run("transfer_record_failure", [] { worker_record_failure(true); });
  run("worker_failure", worker_failure);
  run("one_event_chain", one_event_chain);
  run("per_queue_chain", [] { HalRuntime rt(1, EventPoolMode::PerQueue); per_queue_chain(rt, cpu(rt, 3)); });
  run("zero_capacity", zero_capacity);
  run("fifo_and_join", fifo_and_join);
  run("asynchronous_error", [] { asynchronous_error(EventPoolMode::Global); });
  run("per_queue_asynchronous_error", [] { asynchronous_error(EventPoolMode::PerQueue); });
  run("pinned_retirement", pinned_retirement);
  run("dispatch_results_and_lifetime", dispatch_results_and_lifetime);
  run("dispatch_validation", dispatch_validation);
  run("failure_in_workgroup", failure_in_workgroup);
  run("output_outlives_runtime", output_outlives_runtime);
  if (std::getenv("HEFRA_TEST_CUBIN")) {
#ifdef HEFRA_HAS_DRIVER_TEST
    run("cuda_dispatch", cuda_dispatch);
#else
    std::fprintf(stderr, "HEFRA_TEST_CUBIN requires HEFRA_ENABLE_CUDA=1 and HEFRA_TEST_CUDA_DRIVER=1\n");
    return 1;
#endif
  }
#ifdef HEFRA_HAS_DRIVER_TEST
  int devices = 0;
  const auto rc = cuInit(0);
  if (rc != CUDA_ERROR_NO_DEVICE) {
    CUDA_OK(rc);
    CUDA_OK(cuDeviceGetCount(&devices));
  }
  if (devices) {
    run("cuda_partial_enqueue", cuda_partial_enqueue);
    run("cuda_group", [] { cuda_group(EventPoolMode::Global); });
    run("cuda_per_queue_group", [] { cuda_group(EventPoolMode::PerQueue); });
    run("cuda_per_queue_chain", [] {
      HalRuntime rt(1, EventPoolMode::PerQueue);
      Device d;
      OK(rt.cuda_device(0, 3, d));
      per_queue_chain(rt, d);
    });
  }
#endif
  return 0;
}
#endif // offline probe vs. host test
#else // HEFRA_TEST_CHANNEL_MAIN: standalone P01 integration tests
#include "hefra_rt/channel.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace {
[[noreturn]] void fail(int line, const char *expr, const char *why = "") {
  std::fprintf(stderr, "%s:%d: %s %s\n", __FILE__, line, expr, why);
  std::abort();
}
#define CHECK(expr) do { if (!(expr)) fail(__LINE__, #expr); } while (false)
#define OK(expr) do { const auto s_ = (expr); if (s_.code != HEFRA_STATUS_OK) \
  fail(__LINE__, #expr, s_.message); } while (false)
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
#define CUDA_OK(expr) do { const auto e_ = (expr); if (e_ != cudaSuccess) \
  fail(__LINE__, #expr, cudaGetErrorString(e_)); } while (false)
#endif

using Basis = std::array<uint64_t, 2>;
template <class T> constexpr uint32_t format = sizeof(T) == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE
                                                              : HEFRA_FORMAT_CANONICAL_U64_LE;
template <class T> constexpr Basis basis() {
  // Distinct NTT primes, all 1 mod 131072. High limbs distinguish u64 from
  // truncation; the moduli differ enough to expose a swapped limb basis.
  return sizeof(T) == 4 ? Basis{1073479681, 4267442177}
                        : Basis{1152921504598720513ULL, 288230376147386369ULL};
}

void check_bytes(const HefraChannelBytes &m, const HefraChannelBytes &want) {
  CHECK(m.cpu_copy == want.cpu_copy);
  CHECK(m.local_d2d == want.local_d2d);
  CHECK(m.p2p == want.p2p);
  CHECK(m.d2h == want.d2h);
  CHECK(m.h2d == want.h2d);
}

void rejected(HefraChannel *h, const HefraCollective &call, HefraStatusCode code = HEFRA_STATUS_INVALID_ARGUMENT,
              const char *which = "expected collective rejection") {
  HefraChannelBytes m{1, 2, 3, 4, 5};
  const auto s = hefra_channel_collective(h, &call, &m);
  if (s.code != code) fail(__LINE__, which, s.message);
  check_bytes(m, {});
}

template <class T> void bad_descriptors() {
  HefraChannel *h = nullptr;
  OK(hefra_channel_create(HEFRA_CHANNEL_CPU_SIM, 2, nullptr, format<T>, &h));
  constexpr size_t payload = 4 * sizeof(T);
  std::array<T, 8> send{};
  std::array<T, 16> out0{}, out1{}; // also back the deliberately overlapping subviews below
  for (size_t i = 0; i < send.size(); ++i) send[i] = static_cast<T>(1 + i);
  const auto q = basis<T>();
  const HefraChannelRank ranks[] = {{send.data(), out0.data(), payload, 2 * payload, format<T>, format<T>, nullptr},
                                    {send.data() + 4, out1.data(), payload, 2 * payload, format<T>, format<T>, nullptr}};
  const HefraCollective valid{0, HEFRA_COLLECTIVE_ALL_GATHER, 0, 2, 2, 2, nullptr, ranks};
  // Mutate exactly one property; all calls must leave seq 0 available.
  auto malformed = [&](const char *which, auto change, HefraStatusCode code = HEFRA_STATUS_INVALID_ARGUMENT) {
    HefraChannelRank r[] = {ranks[0], ranks[1]};
    auto c = valid;
    c.ranks = r;
    change(c, r);
    rejected(h, c, code, which);
  };
#define bad(...) malformed(#__VA_ARGS__, __VA_ARGS__)
  bad([](auto &c, auto *) { c.seq_id = 1; });
  bad([](auto &c, auto *) { c.seq_id = UINT64_MAX; });
  bad([](auto &c, auto *) { c.rank_count = 1; });
  bad([](auto &c, auto *) { c.ranks = nullptr; });
  bad([](auto &c, auto *) { c.limbs = 0; });
  bad([](auto &c, auto *) { c.coeffs = 0; });
  bad([](auto &c, auto *) { c.coeffs = UINT64_MAX; });
  bad([](auto &c, auto *) { c.op = 0; }, HEFRA_STATUS_UNSUPPORTED);
  bad([](auto &c, auto *) { c.root = 1; });
  bad([](auto &c, auto *) { c.op = HEFRA_COLLECTIVE_BROADCAST; c.root = 2; });
  bad([&](auto &c, auto *) { c.moduli = q.data(); });
  bad([](auto &c, auto *) { c.op = HEFRA_COLLECTIVE_ALL_REDUCE_MOD; });
  // Use an odd low word >2 so narrowing before validation cannot pass unnoticed.
  for (uint64_t value : {UINT64_C(1), UINT64_C(4), (UINT64_C(1) << (sizeof(T) == 4 ? 32 : 60)) + 17}) {
    auto wrong = q;
    wrong.back() = value;
    bad([&](auto &c, auto *) { c.op = HEFRA_COLLECTIVE_ALL_REDUCE_MOD; c.moduli = wrong.data(); });
  }
  constexpr auto mismatch = sizeof(T) == 4 ? HEFRA_FORMAT_CANONICAL_U64_LE : HEFRA_FORMAT_CANONICAL_U32_LE;
  bad([](auto &, auto *r) { r[1].send_format = mismatch; });
  bad([](auto &, auto *r) { r[1].recv_format = mismatch; });
  bad([](auto &, auto *r) { --r[1].send_bytes; });
  bad([](auto &, auto *r) { --r[1].recv_bytes; });
  bad([](auto &, auto *r) { r[1].recv_bytes = UINT64_MAX; });
  bad([](auto &, auto *r) { r[1].send = nullptr; });
  bad([](auto &, auto *r) { r[1].recv = static_cast<char *>(r[1].recv) + 1; });
  bad([](auto &, auto *r) { r[1].ready_event = r; });
  bad([](auto &, auto *r) { r[1].send = r[1].recv; });
  // The very last gathered word overlaps a different rank's input or output.
  bad([&](auto &, auto *r) { r[1].send = out0.data() + 7; });
  bad([&](auto &, auto *r) { r[1].recv = out0.data() + 7; });
  bad([](auto &, auto *r) { r[1].recv = r; }); // would overwrite the descriptors
#undef bad
  CHECK(std::all_of(out0.begin(), out0.end(), [](T v) { return v == 0; }));
  CHECK(std::all_of(out1.begin(), out1.end(), [](T v) { return v == 0; }));
  OK(hefra_channel_collective(h, &valid, nullptr));
  CHECK(std::equal(send.begin(), send.end(), out0.begin()));
  CHECK(std::equal(send.begin(), send.end(), out1.begin()));
  rejected(h, valid); // replay
  OK(hefra_channel_destroy(&h));
  CHECK(!h);
}

// A rank owns host reference data and a canary-padded receive allocation. In
// CUDA runs the channel sees only interior *device* pointers; its ready event
// follows initialization on a separate, non-blocking producer stream.
template <class T> struct Buffers {
  Buffers() = default;
  Buffers(const Buffers &) = delete;
  Buffers &operator=(const Buffers &) = delete;
  static constexpr T canary = std::numeric_limits<T>::max();
  std::vector<T> input, result;
  T *send = nullptr, *recv = nullptr;
  int device = -1;
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  T *d_input = nullptr, *d_result = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t event = nullptr;
#endif
  void init(uint32_t rank, size_t coeffs, uint32_t ranks, int ordinal) {
    const auto q = basis<T>();
    const size_t words = q.size() * coeffs;
    device = ordinal;
    input.resize(words + 2, canary);
    result.resize(ranks * words + 2, canary);
    for (size_t i = 0; i < words; ++i) {
      const auto m = q[i / coeffs];
      const auto v = (1 + 97 * (i % coeffs) + 31 * rank) % m;
      // Both branches of modular add, including q-1 and exact cancellation.
      input[1 + i] = static_cast<T>(i % 4 == 0 ? m - 1 : i % 4 == 1 ? (rank & 1 ? m - 1 : 1) :
                                    i % 4 == 2 ? m - 1 - v : v);
    }
    send = input.data() + 1;
    recv = result.data() + 1;
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    if (device >= 0) {
      CUDA_OK(cudaSetDevice(device));
      CUDA_OK(cudaMalloc(&d_input, input.size() * sizeof(T)));
      CUDA_OK(cudaMalloc(&d_result, result.size() * sizeof(T)));
      CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      CUDA_OK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
      send = d_input + 1;
      recv = d_result + 1;
    }
#endif
  }
  void *prepare() {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    if (device >= 0) {
      CUDA_OK(cudaSetDevice(device));
      CUDA_OK(cudaMemcpyAsync(d_input, input.data(), input.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(d_result, 0xff, result.size() * sizeof(T), stream));
      CUDA_OK(cudaEventRecord(event, stream));
      return event;
    }
#endif
    std::fill(result.begin(), result.end(), canary);
    return nullptr;
  }
  void readback() {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    if (device >= 0) {
      CUDA_OK(cudaSetDevice(device));
      CUDA_OK(cudaMemcpy(result.data(), d_result, result.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
#endif
  }
  ~Buffers() {
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    if (device >= 0) {
      CUDA_OK(cudaSetDevice(device));
      CUDA_OK(cudaEventDestroy(event));
      CUDA_OK(cudaStreamDestroy(stream));
      CUDA_OK(cudaFree(d_result));
      CUDA_OK(cudaFree(d_input));
    }
#endif
  }
};

HefraChannelBytes traffic(uint32_t backend, uint32_t op, uint64_t n, uint64_t payload) {
  const uint64_t sources = op == HEFRA_COLLECTIVE_BROADCAST ? 1 : n;
  const uint64_t outputs = (op == HEFRA_COLLECTIVE_ALL_GATHER ? n * n : n) * payload;
  if (backend == HEFRA_CHANNEL_CPU_SIM) return {outputs, 0, 0, 0, 0};
  if (backend == HEFRA_CHANNEL_P2P) return {0, sources * payload, sources * (n - 1) * payload, 0, 0};
  return {0, 0, 0, sources * payload, outputs}; // each source downloaded once, including local rank
}

template <class T> void collectives(uint32_t backend, uint32_t n, const int32_t *ordinals) {
  // CUDA crosses the 256 KiB partial/staging boundary *within* each limb,
  // including a short tail. CPU uses 17 ranks so a raw sum overflows even u64.
  const size_t coeffs = ordinals ? 65537 : 97;
  const auto q = basis<T>();
  const size_t words = q.size() * coeffs, payload = words * sizeof(T);
  std::vector<Buffers<T>> data(n);
  std::vector<HefraChannelRank> ranks(n);
  for (uint32_t i = 0; i < n; ++i) data[i].init(i, coeffs, n, ordinals ? ordinals[i] : -1);
  HefraChannel *h = nullptr;
  OK(hefra_channel_create(backend, n, ordinals, format<T>, &h));
  uint64_t seq = 0;
  for (auto op : {HEFRA_COLLECTIVE_BROADCAST, HEFRA_COLLECTIVE_ALL_GATHER, HEFRA_COLLECTIVE_ALL_REDUCE_MOD}) {
    const uint32_t root = op == HEFRA_COLLECTIVE_BROADCAST ? n - 1 : 0;
    const size_t used = words * (op == HEFRA_COLLECTIVE_ALL_GATHER ? n : 1);
    for (uint32_t i = 0; i < n; ++i) {
      const bool sends = op != HEFRA_COLLECTIVE_BROADCAST || i == root;
      ranks[i] = {sends ? data[i].send : nullptr, data[i].recv, sends ? payload : 0, used * sizeof(T),
                  sends ? format<T> : uint32_t(HEFRA_FORMAT_RAW_BYTES), format<T>, data[i].prepare()};
    }
    HefraCollective c{seq++, op, root, n, static_cast<uint32_t>(q.size()), coeffs,
                      op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD ? q.data() : nullptr, ranks.data()};
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
    if (ordinals && op == HEFRA_COLLECTIVE_ALL_GATHER) {
      const auto saved = ranks.back();
      ranks.back().recv = data.back().result.data(); // pageable host pointer
      rejected(h, c);
      ranks.back() = saved;
      ranks.back().send_bytes += 1ULL << 30; // even a valid first byte cannot vouch for the declared subspan
      rejected(h, c);
      ranks.back() = saved;
      ranks.back().recv = data.back().d_result + data.back().result.size() - 1; // only one word left
      rejected(h, c);
      ranks.back() = saved;
      if (n > 1) {
        ranks.back().send = ranks.front().send; // valid allocation, wrong mapped ordinal
        rejected(h, c);
        ranks.back() = saved;
      }
    }
#endif
    std::vector<T> want(used);
    for (size_t i = 0; i < used; ++i) {
      if (op != HEFRA_COLLECTIVE_ALL_REDUCE_MOD) {
        want[i] = data[op == HEFRA_COLLECTIVE_BROADCAST ? root : i / words].input[1 + i % words];
      } else {
        uint64_t sum = 0;
        for (const auto &r : data) sum = (sum + r.input[1 + i]) % q[i / coeffs];
        want[i] = static_cast<T>(sum);
      }
    }
    HefraChannelBytes m{1, 2, 3, 4, 5};
    OK(hefra_channel_collective(h, &c, &m));
    check_bytes(m, traffic(backend, op, n, payload));
    rejected(h, c); // no skip or replay, on every backend

    for (auto &r : data) {
      r.readback();
      CHECK(r.result.front() == r.canary);
      CHECK(std::equal(want.begin(), want.end(), r.result.begin() + 1));
      CHECK(std::all_of(r.result.begin() + 1 + used, r.result.end(), [](T v) { return v == Buffers<T>::canary; }));
    }
  }
  OK(hefra_channel_destroy(&h));
  CHECK(!h);
  OK(hefra_channel_destroy(&h));
}

void creation_errors() {
  HefraChannel *h = nullptr;
  const int32_t ordinal = 0;
  auto bad = [&](uint32_t backend, uint32_t n, const int32_t *mapping, uint32_t fmt, HefraStatusCode code) {
    CHECK(hefra_channel_create(backend, n, mapping, fmt, &h).code == code);
    CHECK(!h);
  };
  bad(0, 1, nullptr, format<uint32_t>, HEFRA_STATUS_UNSUPPORTED);
  bad(HEFRA_CHANNEL_CPU_SIM, 0, nullptr, format<uint64_t>, HEFRA_STATUS_INVALID_ARGUMENT);
  bad(HEFRA_CHANNEL_CPU_SIM, 1, nullptr, HEFRA_FORMAT_RAW_BYTES, HEFRA_STATUS_INVALID_ARGUMENT);
  bad(HEFRA_CHANNEL_CPU_SIM, 1, &ordinal, format<uint32_t>, HEFRA_STATUS_INVALID_ARGUMENT);
  for (auto backend : {HEFRA_CHANNEL_HOST_STAGED, HEFRA_CHANNEL_P2P}) {
    bad(backend, 1, nullptr, format<uint32_t>, HEFRA_STATUS_INVALID_ARGUMENT);
#if !defined(HEFRA_ENABLE_CUDA) || !HEFRA_ENABLE_CUDA
    bad(backend, 1, &ordinal, format<uint32_t>, HEFRA_STATUS_UNSUPPORTED);
#endif
  }
}

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
void gpu_suite(uint32_t backend, const std::vector<int32_t> &map) {
  std::fprintf(stderr, "P01 %s ranks:", backend == HEFRA_CHANNEL_P2P ? "p2p" : "host_staged");
  for (auto d : map) std::fprintf(stderr, " %d", d);
  std::fprintf(stderr, "\n");
  collectives<uint32_t>(backend, static_cast<uint32_t>(map.size()), map.data());
  collectives<uint64_t>(backend, static_cast<uint32_t>(map.size()), map.data());
}

bool can_peer(int a, int b) {
  int yes = 0;
  CUDA_OK(cudaDeviceCanAccessPeer(&yes, a, b));
  return yes != 0;
}

void cuda_tests() {
  int devices = 0;
  const auto e = cudaGetDeviceCount(&devices);
  if (e == cudaErrorNoDevice || (e == cudaSuccess && !devices)) {
    std::fprintf(stderr, "P01 CUDA portion skipped: no visible device\n");
    return;
  }
  CUDA_OK(e); // driver/runtime failures are not absence of hardware
  std::vector<int32_t> map;
  for (int d = std::min(devices, 4) - 1; d >= 0; --d) map.push_back(d); // reverse logical rank order
  const int32_t outside = devices;
  HefraChannel *h = nullptr;
  CHECK(hefra_channel_create(HEFRA_CHANNEL_HOST_STAGED, 1, &outside, format<uint32_t>, &h).code ==
        HEFRA_STATUS_INVALID_ARGUMENT && !h);
  if (devices > 1) {
    const int32_t duplicate[] = {1, 1};
    CHECK(hefra_channel_create(HEFRA_CHANNEL_P2P, 2, duplicate, format<uint32_t>, &h).code ==
          HEFRA_STATUS_INVALID_ARGUMENT && !h);
  } else {
    std::fprintf(stderr, "P01 cross-rank CUDA requires >=2 visible devices; exercising both single-rank transports\n");
  }
  gpu_suite(HEFRA_CHANNEL_HOST_STAGED, map); // mandatory even on peer-capable machines
  bool mesh = true;
  for (int dst : map) for (int src : map) if (src != dst && !can_peer(dst, src)) mesh = false;
  if (mesh) {
    gpu_suite(HEFRA_CHANNEL_P2P, map);
    return;
  }
  // Missing a required directed link must reject this exact plan, NOT stage
  // it silently. Still run cross-rank peer tests if *any* pair supports them.
  CHECK(hefra_channel_create(HEFRA_CHANNEL_P2P, map.size(), map.data(), format<uint32_t>, &h).code ==
        HEFRA_STATUS_UNSUPPORTED && !h);
  for (int a = 1; a < devices; ++a) for (int b = 0; b < a; ++b) {
    if (can_peer(a, b) && can_peer(b, a)) {
      gpu_suite(HEFRA_CHANNEL_P2P, {a, b});
      return;
    }
  }
  std::fprintf(stderr, "P01 cross-rank peer unavailable: no bidirectional peer pair; rejection verified\n");
  gpu_suite(HEFRA_CHANNEL_P2P, {0});
}
#endif
} // namespace

int main() {
  creation_errors();
  bad_descriptors<uint32_t>();
  bad_descriptors<uint64_t>();
  collectives<uint32_t>(HEFRA_CHANNEL_CPU_SIM, 17, nullptr);
  collectives<uint64_t>(HEFRA_CHANNEL_CPU_SIM, 17, nullptr);
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  cuda_tests();
#endif
  return 0;
}
#endif // HEFRA_TEST_CHANNEL_MAIN
