// Integrated HFR0 loader. A candidate owns its entire runtime:
// neither VM globals nor queue errors can leak across fallback or sessions.
#include "hefra_rt/bundle.h"
#include "../profiler/trace.h"
#define HEFRA_RT_CHANNEL_IMPL
#include "hefra_rt/channel.h"
#include "staging.h"
#include "hefra_rt/rns_kernels.h"
#include "hefra_rt/vm.h"
#include "rns_profile.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <variant>
#include <vector>

#ifndef HEFRA_ENABLE_CUDA
#define HEFRA_ENABLE_CUDA 0
#endif
#ifdef __linux__
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if HEFRA_ENABLE_CUDA
#include <cuda.h>
#include "cuda_graph.h"
#endif

namespace {
using namespace hefra::rt;
void must(HefraStatus s) {
  if (s.code) throw s;
}
void require(bool ok, const char *why, HefraStatusCode code = HEFRA_STATUS_VERIFICATION_FAILED) {
  if (!ok) throw status(code, why);
}
template <class F> HefraStatus guard(F &&f) noexcept {
  try {
    f();
    return {};
  } catch (const HefraStatus &s) {
    return s;
  } catch (const std::bad_alloc &) {
    return status(HEFRA_STATUS_OUT_OF_MEMORY, "session allocation failed");
  } catch (...) {
    return status(HEFRA_STATUS_INTERNAL, "unexpected session exception");
  }
}
using Verified = std::unique_ptr<HefraVerifiedBundle, decltype(&hefra_bundle_destroy)>;
Verified verify(const uint8_t *bytes, size_t n, uint64_t features) {
  HefraVerifiedBundle *v;
  must(hefra_bundle_verify(bytes, n, features, &v));
  return {v, hefra_bundle_destroy};
}
HefraBundleSection section(const Verified &v, uint32_t id) {
  HefraBundleSection s{};
  if (id) must(hefra_bundle_find(v.get(), id, &s));
  return s;
}
HefraBundleMetadata metadata(const Verified &v, uint32_t id) {
  HefraBundleMetadata m;
  must(hefra_bundle_metadata(v.get(), id, &m));
  return m;
}
uint32_t word(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
int device_ordinal(const uint8_t uuid_bytes[16], uint32_t target_sm) {
#if HEFRA_ENABLE_CUDA
  int n = 0;
  require(cuInit(0) == CUDA_SUCCESS && cuDeviceGetCount(&n) == CUDA_SUCCESS, "CUDA probe failed",
          HEFRA_STATUS_DEVICE_ERROR);
  for (int i = 0; i < n; ++i) {
    CUdevice dev;
    CUuuid uuid;
    int major, minor;
    if (cuDeviceGet(&dev, i) != CUDA_SUCCESS || cuDeviceGetUuid_v2(&uuid, dev) != CUDA_SUCCESS ||
        std::memcmp(uuid.bytes, uuid_bytes, 16))
      continue;
    require(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) ==
                    CUDA_SUCCESS &&
                uint32_t(10 * major + minor) == target_sm,
            "CUDA SM mismatch", HEFRA_STATUS_UNSUPPORTED);
    return i;
  }
  throw status(HEFRA_STATUS_NOT_FOUND, "requested CUDA UUID is not visible");
#else
  (void)uuid_bytes;
  (void)target_sm;
  throw status(HEFRA_STATUS_UNSUPPORTED, "CUDA backend disabled");
#endif
}
struct ImageFile {
#ifdef __linux__
  int fd = -1;
  ~ImageFile() {
    if (fd >= 0) close(fd);
  }
  std::string materialize(HefraBundleSection image) {
    fd = memfd_create("hefra-elf", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    require(fd >= 0, "cannot create CPU ELF memfd", HEFRA_STATUS_DEVICE_ERROR);
    for (size_t at = 0; at < image.length;) {
      auto n = write(fd, image.data + at, std::min<size_t>(image.length - at, 1u << 20));
      if (n < 0 && errno == EINTR) continue;
      require(n > 0, "cannot materialize CPU ELF", HEFRA_STATUS_DEVICE_ERROR);
      at += size_t(n);
    }
    require(fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL) == 0,
            "cannot seal CPU ELF", HEFRA_STATUS_DEVICE_ERROR);
    // Keep fd open as long as the DSO is loaded: dlopen caches by name.
    return "/proc/self/fd/" + std::to_string(fd);
  }
#else
  std::string materialize(HefraBundleSection) {
    throw status(HEFRA_STATUS_UNSUPPORTED, "CPU ELF needs Linux memfd");
  }
#endif
};
// The sealed fd (and thus dlopen cache key) lives until AFTER dlclose. One
// handle per distinct host image in this candidate; no process registrations.
struct HostExecutable {
  ImageFile file;
#ifdef __linux__
  void *handle = nullptr;
  ~HostExecutable() { if (handle) dlclose(handle); }
#endif
  std::map<std::string_view, const HefraHostExport*> exports;
  void load(HefraBundleSection image, uint32_t abi) {
#ifdef __linux__
    auto path = file.materialize(image);
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    require(handle, "cannot load bundled host DSO");
    const bool buffers = abi != HEFRA_HOST_CALL_ABI_VERSION;
    constexpr const char *queries[] = {HEFRA_HOST_DSO_QUERY_SYMBOL, HEFRA_BUFFER_DSO_QUERY_SYMBOL,
                                       HEFRA_BUFFER_DSO_QUERY_SYMBOL_V3};
    void *query = nullptr;
    for (uint32_t i = 0; i < std::size(queries); ++i) {
      auto *candidate = dlsym(handle, queries[i]);
      Dl_info origin{};
      if (!candidate || !dladdr(candidate, &origin) || !origin.dli_fname || path != origin.dli_fname) continue;
      require(i + 1 == abi, "unexpected host query ABI in bundled host DSO");
      query = candidate;
    }
    require(query, "missing host query in bundled host DSO");
    const auto *t = reinterpret_cast<HefraHostQueryLibraryFn>(query)();
    require(t && t->abi_version == abi && t->struct_size == sizeof(*t) &&
                !t->reserved && t->exports && t->export_count && t->export_count <= 64,
            "invalid host export table");
    for (uint32_t i = 0; i < t->export_count; ++i) {
      const auto &e = t->exports[i];
      require(e.entry_name && e.fn && !e.reserved, "invalid host export");
      std::string_view name(e.entry_name, strnlen(e.entry_name, 256));
      require(!name.empty() && name.size() < 256 && name.front() != '.' &&
                  name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-") == name.npos &&
                  exports.emplace(name, &e).second, "invalid or duplicate host export name");
      const auto &s = e.signature;
      const bool valid_refs = buffers
          ? s.num_ref_args == 2 && !s.num_ref_rets && s.ref_arg_types &&
                (abi != HEFRA_BUFFER_CALL_ABI_VERSION_V3 || !s.ref_ret_types) &&
                s.ref_arg_types[0] == HEFRA_REF_LIST && s.ref_arg_types[1] == HEFRA_REF_LIST
          : s.num_ref_args == 1 && s.num_ref_rets == 1 && s.ref_arg_types && s.ref_ret_types &&
                *s.ref_arg_types == HEFRA_REF_HOST_VIEW && *s.ref_ret_types == HEFRA_REF_HOST_VIEW;
      require(!s.num_i64_args && !s.num_i64_rets && valid_refs &&
                  (e.dtype == HEFRA_DTYPE_U32 || e.dtype == HEFRA_DTYPE_U64), "wrong RNS host export signature");
    }
#else
    (void)image;
    (void)abi;
    throw status(HEFRA_STATUS_UNSUPPORTED, "host ELF needs Linux");
#endif
  }
};
struct State;
struct Rank;
struct Dispatch {
  Rank *rank;
  std::string name;
  uint32_t ordinal, queue, shared, constant_count;
  Dim3 grid, block;
  Executable exe;
  std::vector<HefraBindingSpan> spans;
  std::vector<LengthRule> site_rules; // HDS1 only; never shared by kernel ordinal
  bool init_only = false;
  bool has_static_constants = false;
  uint32_t record_bytes = 0;
  std::vector<uint64_t> static_constants;
  void check_phase() const;

  void record(CommandBuffer cb, const std::vector<uint64_t> &constants) const {
    require(constants.size() == constant_count, "dispatch site constant count mismatch");
    for (size_t j = 0; j < site_rules.size(); ++j) {
      const auto &r = site_rules[j];
      require(covers_binding_minimum(spans[j].length, r.base, r.multiplier,
                                     r.multiplier ? constants[r.index] : 0),
              "dispatch site binding below required byte length");
    }
    must(cb->dispatch(exe, ordinal, grid, block, shared, spans, constants));
  }
};
// The schedule and every subspan/module it references are immutable after
// linking. A graph submission pins this one owner to hardware completion,
// including when the scheduler must quarantine a partially enqueued stream.
struct LinkedSchedule {
  std::vector<Dispatch> descriptors;
  std::vector<uint32_t> schedule;
  size_t size() const { return schedule.empty() ? descriptors.size() : schedule.size(); }
  const Dispatch &at(size_t i) const { return descriptors[schedule.empty() ? i : schedule[i]]; }
};
#if HEFRA_ENABLE_CUDA
// Only the existing CUDA HAL requires the driver at link time. Graph symbols
// are optional, including on drivers predating the flags-based instantiate.
template<class Fn> Fn graph_symbol(const char *name) {
#ifdef __linux__
  return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, name));
#else
  return nullptr;
#endif
}
struct GraphDriver {
  using Stream = CUstream;
  using Graph = CUgraph;
  using Exec = CUgraphExec;
  using WithFlags = CUresult (CUDAAPI *)(CUgraphExec *, CUgraph, unsigned long long);
  using Legacy = CUresult (CUDAAPI *)(CUgraphExec *, CUgraph, CUgraphNode *, char *, size_t);
  decltype(&cuStreamBeginCapture) start = graph_symbol<decltype(start)>("cuStreamBeginCapture_v2");
  decltype(&cuStreamEndCapture) end = graph_symbol<decltype(end)>("cuStreamEndCapture");
  WithFlags flags = graph_symbol<WithFlags>("cuGraphInstantiateWithFlags");
  Legacy legacy = graph_symbol<Legacy>("cuGraphInstantiate_v2");
  decltype(&cuGraphGetNodes) nodes = graph_symbol<decltype(nodes)>("cuGraphGetNodes");
  decltype(&cuGraphLaunch) launch = graph_symbol<decltype(launch)>("cuGraphLaunch");
  decltype(&cuGraphExecDestroy) release = graph_symbol<decltype(release)>("cuGraphExecDestroy");
  decltype(&cuGraphDestroy) free_graph = graph_symbol<decltype(free_graph)>("cuGraphDestroy");

  bool available() const { return start && end && (flags || legacy) && nodes && launch && release && free_graph; }
  CUresult begin(Stream stream) const { return start(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL); }
  CUresult instantiate(Exec *out, Graph graph) const {
    return flags ? flags(out, graph, 0) : legacy(out, graph, nullptr, nullptr, 0);
  }
  // Never mask asynchronous device faults from earlier work on the stream.
  bool recoverable(int rc) const {
    return rc == CUDA_ERROR_NOT_SUPPORTED || rc == CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED ||
           rc == CUDA_ERROR_OUT_OF_MEMORY || rc == CUDA_ERROR_INVALID_VALUE;
  }
  void destroy(Graph graph) const noexcept {
    if (auto rc = free_graph(graph)) std::fprintf(stderr, "hefra CUDA: cuGraphDestroy failed (%d)\n", int(rc));
  }
  void destroy_exec(Exec exec) const noexcept {
    if (auto rc = release(exec)) std::fprintf(stderr, "hefra CUDA: cuGraphExecDestroy failed (%d)\n", int(rc));
  }
};
const GraphDriver &cuda_api() {
  static const GraphDriver api;
  return api;
}
struct GraphCache {
  using Key = std::tuple<uint32_t, uint32_t, uint32_t>; // first, count, queue; one rank only
  using Range = cuda_graph::Range<GraphDriver>;
  std::map<Key, Range> ranges;
  CUcontext context = nullptr; // borrowed from the Session device
  uint32_t chunk = 0;
  bool active = false;
#ifdef HEFRA_TEST_PHASE_TIMING
  uint64_t launches = 0;
#endif
  ~GraphCache() {
    // State closes/drains the HAL first. Dispose execs before the schedule,
    // its modules or the device's primary-context retain can be released.
    if (ranges.empty()) return;
    const bool pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
    ranges.clear();
    CUcontext popped{};
    if (!pushed || cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context)
      std::fprintf(stderr, "hefra CUDA: graph cleanup context error\n");
  }
};
#endif
struct Rank {
  // Only this rank's submitter writes these counters. Snapshot after drain;
  // count accepted driver copies, not FIFO jobs that may still be cancelled.
  struct Transfers { uint64_t h2d = 0, d2h = 0; };
  std::shared_ptr<Transfers> transfers = std::make_shared<Transfers>();
  State *session = nullptr;
  uint32_t ordinal = 0; // domain position, independent of CUDA device numbering
  Device device;
  std::string suffix;
  std::vector<Buffer> roots; // arena, workspace, physical parameter slots
  Buffer persistent; // deliberately unreachable through root() / VM transfer builtins
  bool reusable_slots = false;
  size_t slot_count() const { return roots.size() - 2; }
  std::vector<Dispatch> ops;
  CommandBuffer begin() {
    auto cb = std::make_shared<HefraCommandBuffer>(device);
    must(cb->begin());
    return cb;
  }
  HefraFence execute(uint32_t q, const HefraFence &wait, CommandBuffer cb) {
    must(cb->finalize());
    HefraFence next;
    must(device->queue_execute(q, wait, std::move(cb), next));
    return next;
  }
  void submit(CommandBuffer cb, uint32_t q = 0);
  Buffer root(uint64_t i) const {
    require(i < roots.size() && roots[i], "resource is not reserved");
    return roots[i];
  }
};
struct Group {
  State *session;
  HefraCollective call{};
  std::vector<Buffer> pins;
  std::vector<HefraChannelRank> ranks;
  std::vector<uint64_t> moduli;
};
struct LinkedTransfer {
  Buffer src, dst;
  channel::Transfer call{};
};
struct Domain {
  HefraChannel *channel = nullptr;
  uint64_t next_sequence = 0;
  HefraChannelBytes async_bytes{}; // written by the group submitter, sampled after drain
  HefraFence tail; // last full-domain P2P completion, even when the VM discards its signal
  std::vector<std::variant<Group, LinkedTransfer>> records; // shared HCG1 ordinals
  static void dispose(Domain *d) noexcept {
    hefra_channel_destroy(&d->channel);
    // Unconfirmed DMA on a synchronous channel: quarantine descriptors,
    // subspan/root references and the channel itself until process exit.
    if (!d->channel) delete d;
  }
};
struct BufferImport {
  State *session;
  uint32_t version;
  HefraHostFn fn = nullptr;
  void *user_data = nullptr;
};
struct BoundBufferCall {
  struct Ports {
    std::vector<HefraBufferPort> descriptors;
    std::vector<HefraBufferShard> shards; // [port][rank]
  } inputs, outputs;
  BufferImport *binding = nullptr;
  uint32_t degree, dtype, ranks;
  std::string params;
  std::vector<uint64_t> basis;
  std::vector<uint32_t> indices;
  std::vector<Buffer> pins;

  HefraStatus invoke() const {
    if (binding->version == HEFRA_BUFFER_CALL_ABI_VERSION) {
      const auto &p = inputs.descriptors.front();
      const HefraBufferCallContext layout{{}, p.ncomp, degree, p.basis_count, dtype, ranks,
                                          p.basis, p.moduli, nullptr};
      return invoke_buffer_fn(binding->fn, binding->user_data, layout, inputs.shards.data(), outputs.shards.data());
    }
    const HefraBufferCallContextV3 layout{{}, degree, dtype, ranks, uint32_t(inputs.descriptors.size()),
                                          uint32_t(outputs.descriptors.size()), uint32_t(params.size()),
                                          inputs.descriptors.data(), outputs.descriptors.data(), params.c_str(), nullptr};
    return invoke_buffer_fn(binding->fn, binding->user_data, layout, inputs.shards.data(), outputs.shards.data());
  }
};
struct State {
  HEFRA_TRACE(std::vector<int32_t> trace_ordinals;
              profile::Startup startup;)
  std::unique_ptr<HalRuntime> hal;
  std::map<std::string, BufferImport> buffer_imports;
  std::vector<BoundBufferCall> buffer_calls;
  size_t next_buffer_call = 0; // straight-line Stage 2 export, reset on admission
  std::vector<std::unique_ptr<ImageFile>> files;
  std::map<uint32_t, std::unique_ptr<HostExecutable>> host_executables;
  std::vector<HefraHostFn> host_functions; // stable slots pinned by the VM, filled before initialization
  HefraParamStore store;
  std::vector<HefraParamRequirement> params;
  std::vector<HefraBindingFormat> param_formats; // validated against the trusted mounts
  bool initializing = false;
  std::vector<Rank> ranks;
  std::shared_ptr<Domain> domain; // every in-flight HAL group also owns this domain
  std::unique_ptr<HefraVmModule, decltype(&hefra_vm_destroy)> vm{nullptr, hefra_vm_destroy};
  std::shared_ptr<const LinkedSchedule> sites;
#if HEFRA_ENABLE_CUDA
  GraphCache graphs;
#endif
  uint32_t queue_count = 1;
  std::array<HefraFence, HEFRA_SESSION_FENCE_SLOTS> fences{};
  HefraFence last; // implicit chain used by legacy builtins only
  HefraSessionInspection info{};
  HefraSessionStats &stats = info.stats;
  std::vector<OutputSpan> outputs;
  uint32_t output_dtype = 0;
  std::vector<std::shared_ptr<HefraVmRef>> delivered; // pin until the export returns in declaration order
  uint64_t download_ns = 0;
#ifdef HEFRA_TEST_PHASE_TIMING
  // VM-thread-only diagnostic state. Never poll workers or subtract API times
  // to infer completion of an asynchronous input transfer.
  uint32_t profile_uploads = 0;
  std::chrono::steady_clock::time_point inputs_ready;
#endif
  uint32_t copy_queue() const { return queue_count > 1 ? 1 : 0; }
  Rank &rank_at(uint64_t i) {
    require(i < ranks.size(), "rank ordinal out of range");
    return ranks[i];
  }
  const HefraFence &wait_at(uint64_t i) const {
    require(i < fences.size(), "wait fence out of range");
    return fences[i];
  }
  HefraFence *signal_at(uint64_t i) {
    require(i < fences.size(), "signal fence out of range");
    return i ? &fences[i] : nullptr;
  }
  void reset_fences() {
    fences.fill({});
    last = {};
    if (domain) domain->tail = {};
  }
  ~State() { if (hal) hal->close(); }
};
void Rank::submit(CommandBuffer cb, uint32_t q) {
  session->last = execute(q, session->last, std::move(cb));
}
void Dispatch::check_phase() const {
  require(!init_only || rank->session->initializing, "init_only site outside initializer");
}
void submit_dispatch(const Dispatch &op, const std::vector<uint64_t> &constants) {
  op.check_phase();
  auto cb = op.rank->begin();
  op.record(cb, constants);
  op.rank->submit(std::move(cb), op.queue);
  ++op.rank->session->stats.dispatch_submissions;
}
void dispatch(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    std::vector<uint64_t> constants;
    if (a->num_i64_args) constants.assign(a->i64_args, a->i64_args + a->num_i64_args);
    submit_dispatch(*static_cast<Dispatch *>(data), constants);
  });
}
// Check both indices before submitting anything. Publish only after producing a
// distinct result: slot zero discards it; an in-place wait/signal is safe.
struct FenceEdge {
  const HefraFence &wait;
  HefraFence *signal;
  explicit FenceEdge(State &s) : wait(s.last), signal(&s.last) {} // legacy chain
  FenceEdge(State &s, uint64_t w, uint64_t f) : wait(s.wait_at(w)), signal(s.signal_at(f)) {}
  void publish(HefraFence next) const {
    if (signal) *signal = std::move(next);
  }
};
void join_slots(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    const auto *i = a->i64_args;
    FenceEdge edge(s, i[1], i[0]);
    HefraFence merged;
    must(fence_join(edge.wait, s.wait_at(i[2]), merged));
    edge.publish(std::move(merged));
  });
}
void await_slot(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    must(s.hal->await(s.wait_at(a->i64_args[0])));
  });
}
template <bool async>
void dispatch_site(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    const auto *i = a->i64_args;
    require(uint64_t(i[0]) < s.sites->size(), "dispatch site out of range");
    const auto &op = s.sites->at(i[0]);
    HEFRA_TRACE(profile::Site site(i[0]);)
    const auto end = a->num_i64_args - (async ? 2 : 0);
    require(end == 1 || !op.has_static_constants, "cannot override static site constants");
    std::vector<uint64_t> dynamic(i + 1, i + end);
    const auto &constants = op.has_static_constants ? op.static_constants : dynamic;
    if constexpr (async) {
      FenceEdge edge(s, i[end], i[end + 1]);
      op.check_phase();
      auto cb = op.rank->begin();
      op.record(cb, constants);
      edge.publish(op.rank->execute(op.queue, edge.wait, std::move(cb)));
      ++s.stats.dispatch_submissions;
    } else {
      submit_dispatch(op, constants);
    }
  });
}
#if HEFRA_ENABLE_CUDA
// Use the original virtual CUDA launch, not a second CUBIN loader or a copy
// of the driver's parameter ABI. Only reachable for immutable HDS1 sites
// validated by CommandBuffer::dispatch at link AND submitted during warmup.
// Begin/end callbacks bracketing separate HAL commands would be unsafe: a
// failed command skips all later callbacks, including the matching end.
struct StaticLaunch : HefraExecutable {
  static HefraStatus enqueue(const Dispatch &op, void *stream) {
    Launch args{op.grid, op.block, op.shared, {}, {}, op.static_constants};
    args.pointers.reserve(op.spans.size());
    args.lengths.reserve(op.spans.size());
    for (const auto &b : op.spans) {
      // Use the exact subspan and offset validated by the command buffer.
      args.pointers.push_back(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(b.buffer->device_ptr) + b.offset));
      args.lengths.push_back(b.length);
    }
    // This inherited member pointer dispatches virtually on the original
    // HefraExecutable; no downcast to a concrete CUDA type is involved.
    constexpr auto submit = &StaticLaunch::launch;
    return ((*op.exe).*submit)(stream, op.ordinal, args);
  }
};
void submit_graph(State &s, const GraphCache::Key &key, GraphCache::Range &range, const int64_t *args) {
  auto [first, count, queue] = key;
  FenceEdge edge(s, args[2], args[3]);
  auto &rank = s.ranks.front();
  auto cb = rank.begin();
  // The rank submits directly (no workers), under the Session admission
  // lock. HAL waits and completion events stay OUTSIDE stream capture.
  must(cb->callback([sites = s.sites, first, count, chunk = s.graphs.chunk, &range](void *stream) {
    return range.run(static_cast<CUstream>(stream), count, chunk, [&](uint32_t offset, uint32_t n) {
      for (uint32_t i = 0; i < n; ++i)
        if (auto st = StaticLaunch::enqueue(sites->at(first + offset + i), stream); st.code) return st;
      return status();
    });
  }));
  edge.publish(rank.execute(queue, edge.wait, std::move(cb)));
  s.stats.dispatch_submissions += count;
#ifdef HEFRA_TEST_PHASE_TIMING
  s.graphs.launches += range.size();
#endif
}
#endif
template <bool async>
void dispatch_range(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    const uint64_t start = a->i64_args[0], count = a->i64_args[1];
    const auto limit = async ? DispatchTable::max_async_range : DispatchTable::max_sync_range;
    const auto &sites = *s.sites;
    require(start < sites.size() && count && count <= sites.size() - start &&
                (sites.schedule.empty() || count <= limit), "invalid dispatch site range");
#if HEFRA_ENABLE_CUDA
    bool capture = async && cuda_graph::eligible(s.info.rank_count, s.graphs.active,
                                                s.stats.invocations_completed, count);
    const auto queue = sites.at(start).queue;
    const GraphCache::Key key{start, count, queue};
    if (capture) {
      auto found = s.graphs.ranges.find(key);
      if (found != s.graphs.ranges.end()) {
        // Only a fully validated immutable interval can have a cache entry.
        // Replay must not walk the schedule or build per-site commands.
        if (!found->second.bypass()) return submit_graph(s, key, found->second, a->i64_args);
        capture = false;
      }
    }
#endif
    // The flat formats already bound the cost of recording any subrange.
    // With a dictionary, charge each referenced descriptor on every use.
    uint64_t bytes = 0;
    for (uint64_t i = start; i < start + count; ++i) {
      const auto &op = sites.at(i);
#if HEFRA_ENABLE_CUDA
      capture = capture && cuda_graph::static_site(op.init_only, op.constant_count, op.has_static_constants,
                                                   op.queue, queue);
#endif
      bytes += op.record_bytes;
      require(bytes <= DispatchTable::max_bytes, "expanded dispatch range too large");
      op.check_phase(); // reject the entire range before submitting its prefix
      require(!op.constant_count || op.has_static_constants, "dispatch_range site requires constants");
    }
    if constexpr (async) {
#if HEFRA_ENABLE_CUDA
      if (capture) {
        auto entry = s.graphs.ranges.try_emplace(key, cuda_api());
        return submit_graph(s, key, entry.first->second, a->i64_args);
      }
#endif
      FenceEdge edge(s, a->i64_args[2], a->i64_args[3]);
      const HefraFence wait = edge.wait;
      struct Batch { Rank *rank; uint32_t queue; CommandBuffer cb; uint64_t sites = 0; };
      std::vector<Batch> batches; // submit in first-use order, NOT key order
      std::map<std::pair<Rank *, uint32_t>, size_t> indices;
      for (uint64_t i = start; i < start + count; ++i) {
        const auto &op = sites.at(i);
        auto [it, fresh] = indices.try_emplace({op.rank, op.queue}, batches.size());
        if (fresh) batches.push_back({op.rank, op.queue, op.rank->begin()});
        auto &batch = batches[it->second];
        HEFRA_TRACE(profile::Site site(i);)
        op.record(batch.cb, op.static_constants);
        ++batch.sites;
      }
      HefraFence merged;
      for (auto &batch : batches) {
        auto part = batch.rank->execute(batch.queue, wait, std::move(batch.cb));
        s.stats.dispatch_submissions += batch.sites;
        must(fence_join(merged, part, merged));
      }
      edge.publish(std::move(merged));
    } else {
      for (uint64_t i = start; i < start + count; ++i) {
        const auto &op = sites.at(i);
        HEFRA_TRACE(profile::Site site(i);)
        submit_dispatch(op, op.static_constants);
        // Surface even a workgroup failure before admitting the next legacy site.
        must(s.hal->await(s.last));
      }
    }
  });
}
// Ranked variants take a leading ordinal. Legacy imports carry their Rank in
// the linker's user_data and use the session-wide implicit dependency chain.
template <bool ranked>
Rank &call_rank(void *data, const int64_t *&args) {
  if constexpr (ranked) return static_cast<State *>(data)->rank_at(*args++);
  else return *static_cast<Rank *>(data);
}
template <bool copying, bool ranked>
void buffer_op(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    const auto *i = a->i64_args;
    auto &rank = call_rank<ranked>(data, i);
    auto &s = *rank.session;
    constexpr unsigned nargs = copying ? 5 : 4;
    auto edge = ranked ? FenceEdge(s, i[nargs], i[nargs + 1]) : FenceEdge(s);
    auto cb = rank.begin();
    if constexpr (copying)
      must(cb->copy_buffer(rank.root(i[0]), i[1], rank.root(i[2]), i[3], i[4]));
    else
      must(cb->fill_buffer(rank.root(i[0]), i[1], i[2], i[3]));
    edge.publish(rank.execute(ranked && copying ? s.copy_queue() : 0, edge.wait, std::move(cb)));
  });
}
// Capture both owners until HAL confirms DMA completion. Host views may be
// pageable (driver staging); large parameter loads use the pinned ring.
HefraFence host_copy(Rank &s, Buffer b, uint64_t off, std::shared_ptr<void> host, size_t n, bool upload,
                     uint32_t q, const HefraFence &wait) {
  require(off <= b->byte_length && n <= b->byte_length - off, "host transfer outside buffer");
  auto &session = *s.session;
  HEFRA_TRACE(profile::describe(upload ? "Input" : "Output");)
  auto p = static_cast<uint8_t *>(b->device_ptr) + off;
  if (!s.device->is_cuda()) {
    must(session.hal->await(wait));
    if (!n) return {};
    HEFRA_TRACE(profile::Span copy(profile::Kind::Copy, "CPU copy", n, profile::host, profile::host);)
    if (upload)
      std::memcpy(p, host.get(), n);
    else
      std::memcpy(host.get(), p, n);
    return {};
  }
#if HEFRA_ENABLE_CUDA
  if (!n) return wait;
  auto cb = s.begin();
  must(cb->callback([host, b, p, n, upload, transfers = s.transfers](void *stream) {
    const auto dev = reinterpret_cast<CUdeviceptr>(p);
    auto st = static_cast<CUstream>(stream);
    HEFRA_TRACE(profile::Activity copy(profile::Kind::Copy, upload ? "H2D" : "D2H", n,
                                       profile::host, profile::host);)
    auto rc = upload ? cuMemcpyHtoDAsync(dev, host.get(), n, st) : cuMemcpyDtoHAsync(host.get(), dev, n, st);
    HEFRA_TRACE(if (rc != CUDA_SUCCESS) copy.failed();)
    if (rc != CUDA_SUCCESS) return status(HEFRA_STATUS_DEVICE_ERROR, "CUDA host transfer failed");
    (upload ? transfers->h2d : transfers->d2h) += n;
    return status();
  }));
  return s.execute(q, wait, std::move(cb));
#else
  throw status(HEFRA_STATUS_UNSUPPORTED, "CUDA backend disabled");
#endif
}
void read_i64(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<Rank *>(data);
    auto word = std::make_shared<int64_t>();
    auto &st = *s.session;
    st.last = host_copy(s, s.root(a->i64_args[0]), a->i64_args[1], word, sizeof(*word), false, 0, st.last);
    must(st.hal->await(st.last));
    a->i64_rets[0] = *word;
  });
}
using Clock = std::chrono::steady_clock;
void account_download(State &s, Clock::time_point start) {
  const auto end = Clock::now();
  s.download_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  // Reuse the inspection API's boundaries. The VM import includes the wait
  // for preceding work; that wait must stay in Execution, not Download.
  HEFRA_TRACE(if (auto *event = profile::record(profile::Kind::Download, "Download")) {
    event->start = profile::timestamp(start);
    event->end = profile::timestamp(end);
  })
}
// All result spans are already complete in their owners' arenas. Wait for
// computation (especially remote gathers) BEFORE starting transfer accounting.
void download_results(const HefraHostCallContext *ctx, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    require(!s.initializing && s.delivered.empty() && a->num_ref_rets == s.outputs.size(),
            "invalid ciphertext download phase or count");
    const auto slot = uint64_t(a->i64_args[0]);
    must(s.hal->await(slot ? s.wait_at(slot) : s.last));
    must(s.hal->drain());
    const auto start = Clock::now();
    for (size_t i = 0; i < s.outputs.size(); ++i) {
      const auto &span = s.outputs[i];
      auto &rank = s.rank_at(span.rank);
      int64_t words = span.byte_length / (s.output_dtype == HEFRA_DTYPE_U32 ? 4 : 8);
      HefraHostBufferView view{};
      auto *ref = ctx->alloc_host_view(ctx->runtime, s.output_dtype, 1, &words, &view);
      require(ref, "cannot allocate ciphertext result", HEFRA_STATUS_OUT_OF_MEMORY);
      a->ref_rets[i] = ref;
      hefra_vm_ref_retain(ref);
      s.delivered.emplace_back(ref, hefra_vm_ref_release);
      auto next = host_copy(rank, rank.root(0), span.offset, std::shared_ptr<void>(s.delivered.back(), view.data),
                            span.byte_length, false, s.copy_queue(), {});
      must(s.hal->await(next));
    }
    account_download(s, start);
  });
}
template <bool upload, bool ranked = false, bool rns = false>
void view_io(const HefraHostCallContext *ctx, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto *i = a->i64_args;
    auto &rank = call_rank<ranked>(data, i);
    auto &s = *rank.session;
    auto edge = ranked ? FenceEdge(s, i[2], upload ? i[3] : 0) : FenceEdge(s);
    auto root = rank.root(i[0]);
    HefraHostBufferView view{};
    auto *ref = a->ref_args[0];
    require(ctx->inspect_host_view(ref, &view), "invalid host view");
    if constexpr (rns)
      require(i[0] == 0 && view.rank == 3 && view.byte_length &&
              (view.dtype == HEFRA_DTYPE_U32 || view.dtype == HEFRA_DTYPE_U64), "invalid RNS upload");
    const uint64_t offset = i[1];
    require(offset <= root->byte_length && view.byte_length <= root->byte_length - offset,
            "host view exceeds resource");
    Clock::time_point start;
    if (!upload) {
      must(s.hal->await(edge.wait));
      start = Clock::now();
      const auto shape = view;
      ref = ctx->alloc_host_view(ctx->runtime, shape.dtype, shape.rank, shape.shape, &view);
      require(ref, "cannot allocate host result", HEFRA_STATUS_OUT_OF_MEMORY);
      a->ref_rets[0] = ref;
    }
    hefra_vm_ref_retain(ref);
    std::shared_ptr<HefraVmRef> lease(ref, hefra_vm_ref_release);
    auto next = host_copy(rank, root, offset, std::shared_ptr<void>(lease, view.data), view.byte_length,
                          upload, ranked ? s.copy_queue() : 0, edge.wait);
    if ((!ranked || !upload) && rank.device->is_cuda()) must(s.hal->await(next));
    if (!upload && !s.initializing) account_download(s, start);
    edge.publish(std::move(next));
#ifdef HEFRA_TEST_PHASE_TIMING
    if constexpr (upload && ranked) {
      if (s.profile_uploads && !--s.profile_uploads) {
        // All rank-local tails, including any not yet folded into slot 1.
        must(s.hal->drain());
        s.inputs_ready = Clock::now();
      }
    }
#endif
  });
}
// A synchronous copy of one whole ciphertext, without borrowing an export
// argument as a shape template. The VM independently checks the returned
// HOST_VIEW against the compiled HIM1 contract before invoking user code.
void rns_download(const HefraHostCallContext *ctx, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &rank = *static_cast<Rank *>(data);
    auto &s = *rank.session;
    const auto *i = a->i64_args;
    require((i[1] == 4 || i[1] == 8) && i[2] > 0 && i[3] > 0 && i[4] > 0,
            "invalid RNS host view shape");
    HefraHostBufferView v{};
    auto *ref = ctx->alloc_host_view(ctx->runtime, i[1] == 4 ? HEFRA_DTYPE_U32 : HEFRA_DTYPE_U64, 3, i+2, &v);
    require(ref, "cannot allocate RNS host view");
    a->ref_rets[0] = ref;
    hefra_vm_ref_retain(ref);
    std::shared_ptr<HefraVmRef> lease(ref, hefra_vm_ref_release);
    s.last = host_copy(rank, rank.root(0), i[0], std::shared_ptr<void>(lease, v.data), v.byte_length,
                       false, 0, s.last);
    must(s.hal->await(s.last));
  });
}
// Preserve the existing flat public ciphertext ABI without a redundant
// upload/download when the last definition was made on the host.
void rns_flatten(const HefraHostCallContext *ctx, const HefraHostCallArgs *a, void *, HefraStatus *out) {
  *out = guard([&] {
    HefraHostBufferView v{}, flat{};
    require(ctx->inspect_host_view(a->ref_args[0], &v) && v.rank == 3 && v.byte_length &&
            (v.dtype == HEFRA_DTYPE_U32 || v.dtype == HEFRA_DTYPE_U64), "invalid RNS host result");
    int64_t n = v.byte_length / (v.dtype == HEFRA_DTYPE_U32 ? 4 : 8);
    auto *ref = ctx->alloc_host_view(ctx->runtime, v.dtype, 1, &n, &flat);
    require(ref && flat.byte_length == v.byte_length, "cannot flatten RNS host result");
    a->ref_rets[0] = ref;
    std::memcpy(flat.data, v.data, v.byte_length);
  });
}
enum class ParamLoad { ImplicitSlot, Slot, Async, AsyncOn };
template <ParamLoad mode>
void load_param_slot(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    constexpr bool async = mode == ParamLoad::Async || mode == ParamLoad::AsyncOn;
    const auto *args = a->i64_args;
    auto &rank = call_rank<async>(data, args);
    auto &s = *rank.session;
    const uint64_t i = *args++;
    const uint64_t slot = mode == ParamLoad::ImplicitSlot ? i : uint64_t(*args++);
    uint32_t queue = 0;
    if constexpr (mode == ParamLoad::AsyncOn) {
      const uint64_t requested = *args++;
      require(requested < s.queue_count, "parameter load queue out of range");
      queue = static_cast<uint32_t>(requested);
    } else if constexpr (async) {
      queue = s.copy_queue();
    }
    auto edge = async ? FenceEdge(s, args[0], args[1]) : FenceEdge(s);
    require(i < s.params.size() && slot < rank.slot_count(), "parameter ordinal or slot out of range");
    const auto &param = s.params[i];
    HEFRA_TRACE(if (profile::current.store) {
      const auto &scope = param.descriptor.scope;
      const auto &direction = param.descriptor.evk_direction;
      profile::record(profile::Kind::Info, scope == "evk" ? "EVK" : scope == "pt" ? "Plaintext" :
                      scope == "coeff" ? "Coefficient" : "Raw", i, slot,
                      direction == "s2-to-s" ? 1 : direction == "s-to-inv_sigma_s" ? 2 : 0);
    })
    auto dst = rank.root(2 + slot);
    require(param.slot_bytes <= dst->byte_length, "parameter exceeds slot capacity");
    // ParamStore bounds every span by slot_bytes and checks the format. Type only the required
    // prefix: a reusable raw slot can be larger than a whole number of elements.
    if (rank.reusable_slots && dst->format != s.param_formats[i]) {
      Buffer typed;
      must(dst->subspan(0, param.slot_bytes, s.param_formats[i], typed));
      dst = std::move(typed);
    }
    HefraFence next;
    must(s.store.async_load_spans(rank.device, queue, param, edge.wait, dst, next, rank.ordinal));
    edge.publish(std::move(next));
    ++s.stats.parameter_loads;
  });
}

Dispatch make_dispatch(Rank &rank, const HefraSessionKernel &c, uint32_t ordinal, std::string name = {}) {
  return {&rank, std::move(name), ordinal, c.queue, c.shared_bytes, c.constant_count,
          {c.grid[0], c.grid[1], c.grid[2]}, {c.block[0], c.block[1], c.block[2]}, {}, {}, {}};
}
void prepare_dispatch(Rank &s, const HefraBundleMetadata &p, const HefraPlanDeployment &d) {
  require(d.exec_count == p.exec_meta_count && (!d.exec_count || d.executables),
          "missing or surplus executable sidecars");
  for (uint32_t e = 0; e < d.exec_count; ++e) {
    const auto &x = d.executables[e];
    require(x.exec_meta_id == p.exec_meta_ids[e] && x.kernels && x.kernel_count && x.kernel_count <= 4096,
            "wrong executable id/count/order");
    for (uint32_t k = 0; k < x.kernel_count; ++k) {
      const auto &c = x.kernels[k];
      require(c.constant_count <= 64 && c.queue < p.resources.queue_count && c.binding_count <= 4096 &&
                  (!c.binding_count || c.bindings),
              "invalid kernel dispatch sidecar");
      s.ops.push_back(make_dispatch(s, c, k, "hal.dispatch." + std::to_string(x.exec_meta_id) + "." +
                                            std::to_string(k) + s.suffix));
    }
  }
}
void count_sync_copies(State &s, const HefraChannelBytes &b) {
  s.info.collective_cpu_copy_bytes += b.cpu_copy;
  s.info.collective_local_d2d_bytes += b.local_d2d;
  s.info.collective_p2p_bytes += b.p2p;
  s.info.collective_d2h_bytes += b.d2h;
  s.info.collective_h2d_bytes += b.h2d;
  s.info.d2h_bytes += b.d2h;
  s.info.h2d_bytes += b.h2d;
}
void run_collective(Group &g, const FenceEdge *edge = nullptr) {
  auto &s = *g.session;
  auto &domain = *s.domain;
  auto call = g.call; // immutable snapshot; the same group can be enqueued again before completion
  call.seq_id = domain.next_sequence;
  HEFRA_TRACE(profile::describe(call.op == HEFRA_COLLECTIVE_BROADCAST ? "Broadcast" :
      call.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD ? "AllReduceMod" :
      call.op == channel::scatter_mod ? "ReduceScatterMod" :
      call.op == HEFRA_COLLECTIVE_ALL_GATHER ? "AllGather" : "GatherLimbs", call.seq_id);)
  HefraChannelBytes b{};
  HefraFence done;
  if (edge && s.info.transport == HEFRA_PLAN_P2P) {
    // Copies run on the destination stream and can read ANY rank's send.
    // Every destination must observe all producers and all previous readers,
    // not just its own FIFO, even when consecutive calls use unrelated slots.
    HefraFence wait;
    must(fence_join(edge->wait, domain.tail, wait));
    std::vector<QueueTarget> targets;
    targets.reserve(s.ranks.size());
    for (const auto &rank : s.ranks) targets.push_back({rank.device, s.queue_count, wait});
    std::vector<HefraFence> parts;
    must(channel::queue_p2p(*s.hal, {s.domain, domain.channel}, call, targets, parts, domain.async_bytes));
    for (const auto &part : parts) must(fence_join(done, part, done));
    domain.tail = done;
  } else {
    if (edge) must(s.hal->await(edge->wait)); // CPU simulation and pinned host staging are blocking
    must(hefra_channel_collective(domain.channel, &call, &b));
  }
  ++domain.next_sequence;
  count_sync_copies(s, b);
  if (edge) edge->publish(std::move(done));
}
void collective(const HefraHostCallContext *, const HefraHostCallArgs *, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &g = *static_cast<Group *>(data);
    must(g.session->hal->drain()); // legacy collective is a global barrier
    run_collective(g);
  });
}
void collective_async(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    const auto *i = a->i64_args;
    require(uint64_t(i[0]) < s.domain->records.size(), "collective group out of range");
    auto *group = std::get_if<Group>(&s.domain->records[i[0]]);
    require(group, "collective import requires a collective record");
    FenceEdge edge(s, i[1], i[2]);
    run_collective(*group, &edge);
  });
}
void transfer_async(const HefraHostCallContext *, const HefraHostCallArgs *a, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto &s = *static_cast<State *>(data);
    auto &domain = *s.domain;
    const auto *i = a->i64_args;
    require(uint64_t(i[0]) < domain.records.size(), "transfer index out of range");
    const auto *transfer = std::get_if<LinkedTransfer>(&domain.records[i[0]]);
    require(transfer, "transfer import requires a transfer record");
    FenceEdge edge(s, i[1], i[2]);
    const auto &call = transfer->call;
    HEFRA_TRACE(profile::record(profile::Kind::Info, "PointToPoint", i[0],
                                (uint64_t(call.src_rank) << 32) | call.dst_rank, call.bytes);)
    HefraFence done;
    if (s.info.transport == HEFRA_PLAN_P2P) {
      // Only the destination stream issues DMA. The compiler supplies both
      // endpoints' dependencies; neither domain.tail nor seq_id participates.
      QueueTarget target{s.ranks[call.dst_rank].device, s.queue_count, edge.wait};
      must(channel::queue_transfer(*s.hal, {s.domain, domain.channel}, call, target, done, domain.async_bytes));
    } else {
      must(s.hal->await(edge.wait));
      HefraChannelBytes b{};
      must(channel::run_transfer(*domain.channel, call, b));
      count_sync_copies(s, b);
    }
    edge.publish(std::move(done));
  });
}
void call_host(const HefraHostCallContext *ctx, const HefraHostCallArgs *args, void *slot, HefraStatus *out) {
  (*static_cast<HefraHostFn*>(slot))(ctx, args, nullptr, out);
}
// Only the trusted session adapter receives site/wait/signal integers. Author
// code cannot obtain an arbitrary arena subspan by manufacturing a VM List.
void call_buffers(const HefraHostCallContext *, const HefraHostCallArgs *args, void *data, HefraStatus *out) {
  *out = guard([&] {
    auto *binding = static_cast<BufferImport *>(data);
    auto &s = *binding->session;
    const auto *i = args->i64_args;
    require(!s.initializing && uint64_t(i[0]) == s.next_buffer_call && s.next_buffer_call < s.buffer_calls.size(),
            "invalid buffer call site, order or phase");
    const auto &call = s.buffer_calls[i[0]];
    require(call.binding == binding && binding->fn, "wrong import for buffer call site");
    const bool cuda = s.stats.device_kind == HEFRA_PLAN_CUDA;
    require(cuda ? (i[1] && i[2]) : (!i[1] && !i[2]), "invalid buffer call fence convention");
    auto edge = cuda ? FenceEdge(s, i[1], i[2]) : FenceEdge(s);
    must(s.hal->await(edge.wait));
#if HEFRA_ENABLE_CUDA
    CUcontext saved{};
    if (cuda) require(cuCtxGetCurrent(&saved) == CUDA_SUCCESS, "cannot save CUDA context", HEFRA_STATUS_DEVICE_ERROR);
#endif
    auto result = call.invoke();
#if HEFRA_ENABLE_CUDA
    if (cuda) require(cuCtxSetCurrent(saved) == CUDA_SUCCESS, "cannot restore CUDA context", HEFRA_STATUS_DEVICE_ERROR);
#endif
    must(result);
    ++s.next_buffer_call;
    edge.publish({}); // synchronous success: no outstanding access to any borrowed buffer
  });
}

void prepare_vm(State &s, const Verified &v, const HefraBundleMetadata &p, const HefraPlanDeployment &d,
                const HefraSessionOptions &o, bool scheduled, bool embedded_hcg) {
  std::vector<VmBuiltin> local;
  std::deque<std::string> names; // stable until vm_prepare copies the linked signatures
  for (auto &rank : s.ranks) {
    auto name = [&](const char *base) { return names.emplace_back(base + rank.suffix).c_str(); };
    local.push_back({name("hal.fill"), 4, 0, buffer_op<false, false>, &rank});
    local.push_back({name("hal.copy"), 5, 0, buffer_op<true, false>, &rank});
    local.push_back({name("hal.read_i64"), 2, 1, read_i64, &rank});
    local.push_back({name("param.load"), 1, 0, load_param_slot<ParamLoad::ImplicitSlot>, &rank});
    local.push_back({name("param.load_slot"), 2, 0, load_param_slot<ParamLoad::Slot>, &rank});
    local.push_back({name("hal.upload"), 2, 0, view_io<true>, &rank, 1, 0});
    local.push_back({name("hal.download_like"), 2, 0, view_io<false>, &rank, 1, 1});
    if (!scheduled) {
      prepare_dispatch(rank, p, d);
      for (auto &op : rank.ops) local.push_back({op.name.c_str(), op.constant_count, 0, dispatch, &op});
    }
  }
  std::vector<uint64_t> result_bytes;
  if (!s.outputs.empty()) {
    s.output_dtype = p.residue_format == HEFRA_FORMAT_CANONICAL_U32_LE ? HEFRA_DTYPE_U32 : HEFRA_DTYPE_U64;
    for (const auto &span : s.outputs) result_bytes.push_back(span.byte_length);
    s.delivered.reserve(s.outputs.size());
    local.push_back({"hal.download_results", 1, 0, download_results, &s, 0, uint32_t(result_bytes.size())});
    local.back().view_output_bytes = result_bytes.data();
    local.back().view_output_dtype = s.output_dtype;
  }
  const auto *hosts = host_imports(*v, s.stats.plan_id);
  const auto &buffers = buffer_call_sites(*v, s.stats.plan_id);
  if (hosts && buffers.empty() && s.ranks.size() == 1) {
    // HIM1 has one static view signature per import. Contract ordinals allow
    // two different levels/shapes in one Plan without weakening that check.
    for (unsigned i = 0; i < 64; ++i) {
      auto name = [&](const char *base) { return names.emplace_back(base + std::to_string(i)).c_str(); };
      auto *rank = &s.ranks.front();
      local.push_back({name("hal.rns_download."), 5, 0, rns_download, rank, 0, 1});
      local.push_back({name("hal.rns_upload."), 2, 0, view_io<true, false, true>, rank, 1, 0});
      local.push_back({name("hal.rns_flatten."), 0, 0, rns_flatten, rank, 1, 1});
    }
  }
  local.push_back({"hal.fence_join", 3, 0, join_slots, &s});
  local.push_back({"hal.fence_await", 1, 0, await_slot, &s});
  local.push_back({"param.load_slot_async", 5, 0, load_param_slot<ParamLoad::Async>, &s});
  local.push_back({"param.load_slot_async_on", 6, 0, load_param_slot<ParamLoad::AsyncOn>, &s});
  local.push_back({"hal.upload_rank", 5, 0, view_io<true, true>, &s, 1, 0});
  local.push_back({"hal.download_like_rank", 4, 0, view_io<false, true>, &s, 1, 1});
  local.push_back({"hal.copy_rank", 8, 0, buffer_op<true, true>, &s});
  local.push_back({"hal.fill_rank", 7, 0, buffer_op<false, true>, &s});
  if (scheduled) {
    local.push_back({"hal.dispatch", 1, 0, dispatch_site<false>, &s});
    local.push_back({"hal.dispatch_async", 3, 0, dispatch_site<true>, &s});
    local.push_back({"hal.dispatch_range", 2, 0, dispatch_range<false>, &s});
    local.push_back({"hal.dispatch_range_async", 4, 0, dispatch_range<true>, &s});
    for (uint32_t k = 1; k <= 4; ++k) {
      names.emplace_back("hal.dispatch_c" + std::to_string(k));
      local.push_back({names.back().c_str(), 1 + k, 0, dispatch_site<false>, &s});
      names.emplace_back("hal.dispatch_async_c" + std::to_string(k));
      local.push_back({names.back().c_str(), 3 + k, 0, dispatch_site<true>, &s});
    }
  }
  if (s.domain) {
    local.push_back({"hal.collective_async", 3, 0, collective_async, &s});
    if (embedded_hcg) {
      local.push_back({"hal.transfer_async", 3, 0, transfer_async, &s});
    } else {
      for (size_t i = 0; i < s.domain->records.size(); ++i) {
        names.emplace_back("hal.collective." + std::to_string(i));
        local.push_back({names.back().c_str(), 0, 0, collective, &std::get<Group>(s.domain->records[i])});
      }
    }
  }
  if (hosts) {
    const uint32_t dtype = p.residue_format == HEFRA_FORMAT_CANONICAL_U32_LE ? HEFRA_DTYPE_U32 : HEFRA_DTYPE_U64;
    require(o.bundle_sha256, "synchronous host plan requires a trusted bundle SHA-256");
    if (!buffers.empty()) {
      for (const auto &site : buffers)
        s.buffer_imports.try_emplace(std::string(site.symbol), BufferImport{&s, site.version});
      for (auto &[symbol, binding] : s.buffer_imports)
        local.push_back({symbol.c_str(), 3, 0, call_buffers, &binding, 0, 0, 0, true});
    } else {
      s.host_functions.resize(hosts->size());
      for (size_t i = 0; i < hosts->size(); ++i)
        local.push_back({names.emplace_back((*hosts)[i].symbol).c_str(), 0, 0, call_host, &s.host_functions[i],
                         1, 1, dtype});
    }
  }
  auto code = section(v, p.vm_code_id), imports = section(v, p.imports_id), ro = section(v, p.rodata_id);
  HefraVmModule *m;
  must(vm_prepare(code.data, code.length, imports.data, imports.length, ro.data, ro.length, o.allowlist,
                  o.allow_count, local.data(), local.size(), &m));
  s.vm.reset(m);
  require(s.outputs.empty() || vm_uses_builtin(*m, download_results), "plan lacks complete result download");
}
// Bind resources after UUID resolution and arena reservation. The compact
// layout is tied to the cyclic port planner, not to the arena's capacity.
void bind_buffer_calls(State &s, const Verified &v, const HefraPlanDomain &domain,
                       const std::vector<int32_t> &ordinals, HefraBindingFormat format) {
  const auto &sites = buffer_call_sites(*v, s.stats.plan_id);
  const bool cuda = !ordinals.empty();
  const uint32_t count = domain.rank_count;
  s.buffer_calls.resize(sites.size());
  for (size_t j = 0; j < sites.size(); ++j) {
    const auto &spec = sites[j];
    auto &call = s.buffer_calls[j];
    call.binding = &s.buffer_imports.at(std::string(spec.symbol));
    call.degree = spec.degree;
    call.dtype = format == HEFRA_FORMAT_CANONICAL_U32_LE ? HEFRA_DTYPE_U32 : HEFRA_DTYPE_U64;
    call.ranks = count;
    call.params = spec.params;
    const uint64_t row = uint64_t(spec.degree) * (call.dtype == HEFRA_DTYPE_U32 ? 4 : 8);
    // Own the metadata after bundle destruction. Reserve before taking any
    // pointers: at most 512 ports of 4096 limbs, visited exactly once.
    size_t total = 2 * spec.basis.size();
    for (auto *ports : {&spec.inputs, &spec.outputs})
      for (const auto &p : *ports) total += p.basis.size();
    call.basis.reserve(total);
    call.indices.reserve(total);
    auto bind = [&](BoundBufferCall::Ports &ports, const std::vector<uint64_t> &basis, uint32_t ncomp,
                    uint64_t scale, uint64_t offset, bool pad) {
      const uint32_t n = uint32_t(basis.size());
      const auto start = call.basis.size();
      call.basis.insert(call.basis.end(), basis.begin(), basis.end());
      const auto *ids = call.basis.data() + start;
      ports.descriptors.push_back({ncomp, n, scale, ids, ids});
      const auto padded = (n + count - 1) / count;
      for (uint32_t r = 0; r < count; ++r) {
        auto &rank = s.ranks[r];
        const size_t first = call.indices.size();
        for (auto pos = r; pos < n; pos += count) call.indices.push_back(pos);
        const auto limbs = uint32_t(call.indices.size() - first);
        auto &view = ports.shards.emplace_back();
        view.logical_rank = domain.logical_ranks ? domain.logical_ranks[r] : 0;
        view.device_kind = cuda ? HEFRA_BUFFER_CUDA : HEFRA_BUFFER_CPU;
        view.device_ordinal = cuda ? ordinals[r] : -1;
        view.context = rank.device->backend()->cuda_context();
        require(!cuda || view.context, "missing CUDA buffer context");
        view.is_writable = &ports == &call.outputs;
        if (!limbs) continue;
        view.limb_indices = call.indices.data() + first;
        view.limb_count = limbs;
        view.component_stride_bytes = row * (pad ? padded : limbs);
        view.limb_stride_bytes = row;
        view.span_bytes = (ncomp - 1) * view.component_stride_bytes + limbs * row;
        Buffer sub;
        must(rank.root(0)->subspan(offset, view.span_bytes, format, sub));
        view.buffer = sub.get();
        view.data = sub->device_ptr; // already offset, no address ever serialized
        call.pins.push_back(std::move(sub));
      }
    };
    if (spec.version == HEFRA_BUFFER_CALL_ABI_VERSION) {
      bind(call.inputs, spec.basis, spec.ncomp, 0, spec.src, spec.src_padded);
      bind(call.outputs, spec.basis, spec.ncomp, 0, spec.dst, spec.dst_padded);
    } else {
      for (const auto &p : spec.inputs) bind(call.inputs, p.basis, p.ncomp, p.scale_bits, p.offset, p.padded);
      for (const auto &p : spec.outputs) bind(call.outputs, p.basis, p.ncomp, p.scale_bits, p.offset, p.padded);
    }
  }
}
void load_host_code(State &s, const Verified &v, uint32_t residue_format) {
  // No host constructors or queries until the independent approvals, HIM1
  // linkage and all device/parameter bindings have succeeded. The VM is not
  // initialized (and thus cannot invoke a slot) until every DSO is linked.
  const auto *hosts = host_imports(*v, s.stats.plan_id);
  if (!hosts) return;
  const uint32_t dtype = residue_format == HEFRA_FORMAT_CANONICAL_U32_LE ? HEFRA_DTYPE_U32 : HEFRA_DTYPE_U64;
  const bool buffers = !s.buffer_imports.empty();
  for (auto &[name, binding] : s.buffer_imports) {
    const bool embedded = std::any_of(hosts->begin(), hosts->end(), [&](const auto &h) { return h.symbol == name; });
    auto result = lookup_buffer_fn(name.c_str(), dtype, binding.fn, binding.user_data, binding.version);
    if (embedded)
      require(result.code == HEFRA_STATUS_NOT_FOUND, "ambiguous registered and embedded buffer import");
    else
      must(result);
  }
  for (size_t i = 0; i < hosts->size(); ++i) {
    const auto &h = (*hosts)[i];
    auto *binding = buffers ? &s.buffer_imports.at(std::string(h.symbol)) : nullptr;
    auto &exe = s.host_executables[h.image_id];
    if (!exe) {
      exe = std::make_unique<HostExecutable>();
      exe->load(section(v, h.image_id), binding ? binding->version : HEFRA_HOST_CALL_ABI_VERSION);
    }
    auto it = exe->exports.find(h.entry);
    require(it != exe->exports.end(), "missing bundled host export entry");
    require(it->second->dtype == dtype, "host export residue dtype mismatch");
    if (binding)
      binding->fn = it->second->fn;
    else
      s.host_functions[i] = it->second->fn;
  }
}
#if HEFRA_ENABLE_CUDA
// Analyze only the export, not the initializer: resident plans also import
// param.load_slot_async_on, but never reload parameters during inference.
// A dynamic VM, another export, a host import, communication or an unknown
// operation must leave the original submission and validation path intact.
void prepare_graphs(State &s, const HefraSessionOptions &o) {
  if (!s.sites || s.stats.device_kind != HEFRA_PLAN_CUDA || s.info.rank_count != 1 ||
      !vm_uses_builtin(*s.vm, dispatch_range<true>)) return;
  // vm_visit_static_builtins skips user calls. Conservatively require a
  // builtin-only allowlist, including for preregistered host functions.
  for (uint32_t i = 0; i < o.allow_count; ++i)
    if (std::strncmp(o.allowlist[i], "hal.", 4) && std::strncmp(o.allowlist[i], "param.", 6)) return;
  try {
    bool resident = vm_visit_static_builtins(*s.vm, [&](HefraHostFn fn, void *, const uint64_t *args) {
      if (fn == dispatch_site<true> || fn == dispatch_site<false>) {
        if (args[0] >= s.sites->size()) return false;
        const auto &site = s.sites->at(args[0]);
        return !site.constant_count || site.has_static_constants;
      }
      if (fn == view_io<true> || fn == buffer_op<false, false>) return args[0] < 2;
      if (fn == view_io<true, true> || fn == buffer_op<false, true>) return args[1] < 2;
      if (fn == buffer_op<true, false>) return args[2] < 2;
      if (fn == buffer_op<true, true>) return args[3] < 2;
      return fn == dispatch_range<true> || fn == dispatch_range<false> || fn == join_slots ||
             fn == await_slot || fn == view_io<false> || fn == view_io<false, true> ||
             fn == download_results || fn == read_i64;
    });
    if (resident) {
      s.graphs.context = static_cast<CUcontext>(s.ranks.front().device->backend()->cuda_context());
      s.graphs.chunk = cuda_graph::chunk_size(std::getenv("HEFRA_CUDA_GRAPH_CHUNK"));
    }
  } catch (const std::bad_alloc &) {
    // This optional analysis must never cause a candidate to fail open.
  }
}
#endif
using staging::PinnedMounts;

// Advisory only: do not execute imports, reject a valid dynamic program, or
// charge a declared-but-unused import (including initializer-only uploads).
uint64_t inference_file_bytes(const State &s, const PinnedMounts &pinned) {
  try {
    staging::FileTraffic traffic(s.params, pinned, s.ranks.size());
    bool known = vm_visit_static_builtins(*s.vm, [&](HefraHostFn fn, void *data, const uint64_t *args) {
      if (fn == load_param_slot<ParamLoad::Async> || fn == load_param_slot<ParamLoad::AsyncOn>)
        return traffic.load(args[0], args[1]);
      if (fn == load_param_slot<ParamLoad::Slot> || fn == load_param_slot<ParamLoad::ImplicitSlot>)
        return traffic.load(static_cast<Rank *>(data)->ordinal, args[0]);
      return true;
    });
    return known ? traffic.bytes() : 0;
  } catch (const std::bad_alloc &) {
    return 0; // even the optional estimate must not displace the Plan
  }
}

HefraStagingOptions reserve_staging(State &s, const HefraPlanResources &r, const PinnedMounts &pinned,
                                     bool workers, const HefraStagingOptions *requested) {
  if (!r.staging_chunks || (!pinned.empty() && pinned.size() == s.params.size())) return {};
  const uint32_t ranks = s.info.rank_count;
  const auto &dev = s.ranks.front().device;
  const uint64_t plan_bytes = r.staging_chunk_bytes * r.staging_chunks;
  HefraStagingOptions selected{};
  if (requested && requested->chunks_per_rank) {
    require(dev->is_cuda(), "rank staging requires CUDA", HEFRA_STATUS_UNSUPPORTED);
    require(!requested->read_threads || workers, "parallel staging requires CUDA submission workers",
            HEFRA_STATUS_UNSUPPORTED);
    require(requested->read_threads <= uint64_t(requested->chunks_per_rank) * ranks,
            "more staging readers than chunks", HEFRA_STATUS_INVALID_ARGUMENT);
    must(s.store.reserve_rank_staging(*s.hal, dev, ranks, requested->chunks_per_rank, requested->chunk_bytes));
    selected = *requested;
  } else if (!requested && workers && !s.params.empty()) {
    auto reserve = [&](const HefraStagingOptions &x) {
      return s.store.reserve_rank_staging(*s.hal, dev, ranks, x.chunks_per_rank, x.chunk_bytes,
                                          r.staging_chunks, r.staging_chunk_bytes);
    };
    must(staging::try_parallel(inference_file_bytes(s, pinned), ranks, plan_bytes, reserve, selected));
  }
  if (selected.chunks_per_rank) {
    s.stats.staging_bytes = selected.chunk_bytes * selected.chunks_per_rank * ranks;
  } else {
    must(s.store.reserve_staging(*s.hal, dev, r.staging_chunks, r.staging_chunk_bytes));
    s.stats.staging_bytes = plan_bytes;
  }
  return selected;
}
void mount_pinned(State &s, const HefraParamDescriptor &trusted, const HefraPinnedMount &m) {
  require(m.byte_length == trusted.byte_length, "pinned source length differs from manifest");
#if HEFRA_ENABLE_CUDA
  // Probe in the selected primary context, not a deployment thread's
  // unrelated current context. Extent and immutability are caller contracts.
  auto &device = s.ranks.front().device;
  if (device->is_cuda()) {
    auto ctx = static_cast<CUcontext>(device->backend()->cuda_context());
    require(cuCtxPushCurrent(ctx) == CUDA_SUCCESS, "cannot enter CUDA context for pinned mount",
            HEFRA_STATUS_DEVICE_ERROR);
    unsigned flags = 0;
    auto result = cuMemHostGetFlags(&flags, const_cast<void *>(m.data));
    CUcontext popped{};
    require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == ctx, "cannot restore CUDA context",
            HEFRA_STATUS_DEVICE_ERROR);
    require(result == CUDA_SUCCESS && (flags & CU_MEMHOSTALLOC_PORTABLE),
            "expected portable CUDA pinned host memory", HEFRA_STATUS_INVALID_ARGUMENT);
  }
#endif
  m.retain(m.owner);
  auto st = s.store.mount_memory_entry(trusted, m.data, m.byte_length, true, m.release, m.owner);
  if (st.code) m.release(m.owner); // ParamStore adopts only on successful insertion
  must(st);
}
void mount_params(State &s, const Verified &v, const HefraBundleMetadata &p, const HefraPlanDeployment &d,
                  uint64_t features, const PinnedMounts &pinned) {
  if (p.param_index_id) must(decode_param_index(v.get(), p.param_index_id, s.params));
  require(d.mount_count == s.params.size(), "missing or surplus parameter mounts");
  if (s.params.empty()) {
    require(!d.manifest_bytes && !d.manifest_size && !d.manifest_id, "unexpected parameter manifest");
    return;
  }
  require(p.resources.staging_chunks && d.mounts, "unreserved staging or missing mounts");
  auto manifest = verify(d.manifest_bytes, d.manifest_size, features);
  std::vector<HefraParamRequirement> catalog;
  must(decode_param_index(manifest.get(), d.manifest_id, catalog));
  for (size_t i = 0; i < s.params.size(); ++i) {
    const auto &m = d.mounts[i];
    require(m.manifest_entry < catalog.size() && m.binding_format <= HEFRA_FORMAT_F32_LE,
            "bad trusted mount");
    // The trusted catalog has independent ordinals. Match this mount itself,
    // not just the set of descriptors already present in the store.
    const auto &trusted = catalog[m.manifest_entry].descriptor;
    require(trusted == s.params[i].descriptor, "parameter manifest disagrees with plan descriptor");
    auto pin = pinned.find(uint32_t(i));
    if (pin != pinned.end()) {
      require(!m.immutable_path, "conflicting file and pinned parameter mounts", HEFRA_STATUS_INVALID_ARGUMENT);
      mount_pinned(s, trusted, *pin->second);
    } else {
      must(s.store.mount_file(trusted, m.immutable_path));
    }
    auto format = HefraBindingFormat(m.binding_format);
    must(s.store.validate(s.params[i], format));
    s.param_formats.push_back(format);
  }
}
void add_bytes(uint64_t &total, uint64_t n) {
  require(n <= UINT64_MAX - total, "aggregate resource size overflow");
  total += n;
}
void reserve(Rank &s, const HefraPlanResources &r, uint64_t persistent_size, const std::vector<uint64_t> *slots) {
  auto &session = *s.session;
  s.reusable_slots = slots != nullptr;
  s.roots.resize(2 + (slots ? slots->size() : session.params.size()));
  auto cb = s.begin();
  auto allocate = [&](Buffer &dst, uint64_t bytes, HefraBindingFormat fmt, uint32_t extra_usage = 0) {
    if (!bytes) return;
    must(s.device->allocate(bytes, r.arena_alignment, HEFRA_BUFFER_USAGE_TRANSFER | HEFRA_BUFFER_USAGE_DISPATCH_RO |
                                HEFRA_BUFFER_USAGE_DISPATCH_RW | extra_usage, fmt, dst));
    if (s.device->is_cuda()) add_bytes(session.info.reserved_vram_bytes, bytes);
    must(cb->fill_buffer(dst, 0, bytes, 0));
  };
  auto usage = session.domain ? HEFRA_BUFFER_USAGE_COLLECTIVE : 0u;
  allocate(s.persistent, persistent_size, HEFRA_FORMAT_RAW_BYTES);
  allocate(s.roots[0], r.arena_bytes, HEFRA_FORMAT_RAW_BYTES, usage);
  add_bytes(session.stats.arena_bytes, r.arena_bytes);
  allocate(s.roots[1], r.workspace_bytes, HEFRA_FORMAT_RAW_BYTES, usage);
  add_bytes(session.stats.workspace_bytes, r.workspace_bytes);
  for (size_t i = 0; i < s.slot_count(); ++i) {
    auto bytes = slots ? (*slots)[i] : session.params[i].slot_bytes;
    allocate(s.roots[2 + i], bytes, slots ? HEFRA_FORMAT_RAW_BYTES : session.param_formats[i], usage);
    add_bytes(session.stats.slot_bytes, bytes);
  }
  s.submit(std::move(cb));
}
void bind_spans(Dispatch &op, const HefraSessionKernel &c, uint32_t residue, std::vector<LengthRule> &rules) {
  for (uint32_t j = 0; j < c.binding_count; ++j) {
    const auto &b = c.bindings[j];
    bool persistent = b.resource == HEFRA_RESOURCE_PERSISTENT;
    Buffer root;
    if (persistent) {
      require(op.exe && op.rank->persistent && b.length, "persistent binding requires HDS1 v2+ and reserved storage");
      const auto &access = op.exe->kernels[op.ordinal].access;
      require(j < access.size() && (access[j] == HEFRA_BINDING_RO || op.init_only),
              "persistent write requires an init_only site");
      root = op.rank->persistent;
    } else {
      root = op.rank->root(b.resource);
    }
    require(!b.reserved && b.format <= HEFRA_FORMAT_F32_LE &&
                (!(b.format == HEFRA_FORMAT_CANONICAL_U32_LE || b.format == HEFRA_FORMAT_CANONICAL_U64_LE) ||
                 b.format == residue) && (b.resource < 2 || persistent || op.rank->reusable_slots || b.format == uint32_t(root->format)),
            "invalid plan binding format");
    auto fmt = HefraBindingFormat(b.format);
    rules.push_back({b.min_bytes, b.bytes_per_constant, b.constant_index, fmt});
    Buffer sub;
    must(root->subspan(b.offset, b.length, fmt, sub));
    op.spans.push_back({sub, 0, b.length});
  }
}
std::string materialize(State &s, HefraBundleSection image) {
  s.files.push_back(std::make_unique<ImageFile>());
  return s.files.back()->materialize(image);
}
void load_schedule(State &s, const Verified &v, const HefraBundleMetadata &p, const DispatchTable &table) {
  std::vector<std::map<uint32_t, Executable>> images(s.ranks.size());
  for (uint32_t i = 0; i < p.exec_meta_count; ++i) {
    const auto id = p.exec_meta_ids[i];
    auto image = section(v, metadata(v, id).image_id);
    if (p.resources.device_kind == HEFRA_PLAN_CUDA) {
      const auto *meta = cuda_meta_table(*v, id);
      require(meta && image.kind == HEFRA_SECTION_CUDA_CUBIN, "scheduled CUDA image/metadata missing");
      for (size_t r = 0; r < s.ranks.size(); ++r)
        must(load_scheduled_cuda_cubin(s.ranks[r].device, image.data, image.length, meta->kernels.data(),
                                       uint32_t(meta->kernels.size()), images[r][id]));
    } else {
      auto path = materialize(s, image);
      for (size_t r = 0; r < s.ranks.size(); ++r)
        must(load_scheduled_cpu_dso(s.ranks[r].device, path.c_str(), table.cpu_target_hash, images[r][id]));
    }
  }
  auto sites = std::make_shared<LinkedSchedule>();
  sites->schedule = table.schedule;
  sites->descriptors.reserve(table.sites.size());
  for (const auto &site : table.sites) {
    auto &rank = s.rank_at(site.rank);
    auto op = make_dispatch(rank, site.launch, site.kernel_ordinal);
    op.init_only = site.init_only;
    op.has_static_constants = site.has_static_constants;
    op.static_constants = site.static_constants;
    op.record_bytes = site.record_bytes;
    op.exe = images[site.rank].at(site.exec_meta_id);
    require(op.ordinal < op.exe->kernels.size() && site.entry_name == op.exe->kernels[op.ordinal].name,
            "scheduled export ordinal/entry_name mismatch");
    // A precompiled CPU DSO's export table lives in the DSO itself. Confirm
    // the unary ABI and scratch budget assumed by the offline research linker.
    if (p.resources.device_kind == HEFRA_PLAN_CPU && (p.feature_bits & HEFRA_FEATURE_OPAQUE_CALL_RESEARCH) &&
        (metadata(v, site.exec_meta_id).feature_bits & HEFRA_FEATURE_OPAQUE_CALL_RESEARCH)) {
      const auto &k = op.exe->kernels[op.ordinal];
      require(k.access.size() == 2 && k.access[0] == HEFRA_BINDING_RO && k.access[1] == HEFRA_BINDING_RW &&
              k.format[0] == p.residue_format && k.format[1] == p.residue_format && k.in_place.empty() &&
              !k.constants && !k.cpu_local_scratch_bytes && site.launch.binding_count == 2 &&
              site.launch.bindings[0].length == site.launch.bindings[1].length,
              "external CPU export disagrees with unary ciphertext dispatch ABI");
    }
    bind_spans(op, site.launch, p.residue_format, op.site_rules);
    // Dry-run the actual constants if known. Only dynamic minima must be
    // deferred to invoke. No probe or borrowed bundle view survives open.
    if (op.has_static_constants) op.record(rank.begin(), op.static_constants);
    else op.record(rank.begin(), std::vector<uint64_t>(op.constant_count));
    sites->descriptors.push_back(std::move(op));
  }
  s.sites = std::move(sites);
}
void load_code(Rank &s, const Verified &v, const HefraBundleMetadata &p, const HefraPlanDeployment &d) {
  size_t pos = 0;
  for (uint32_t e = 0; e < d.exec_count; ++e) {
    const auto &x = d.executables[e];
    auto image = section(v, metadata(v, x.exec_meta_id).image_id);
    LengthRules rules(x.kernel_count);
    for (uint32_t k = 0; k < x.kernel_count; ++k)
      bind_spans(s.ops[pos + k], x.kernels[k], p.residue_format, rules[k]);
    Executable exe;
    if (s.device->is_cuda()) {
      require(!x.cpu_table && x.cuda_meta && image.kind == HEFRA_SECTION_CUDA_CUBIN,
              "missing CUDA image/sidecar");
      must(load_cuda_cubin(s.device, image.data, image.length, x.cuda_meta, x.kernel_count, rules, exe));
    } else if (!image.id) {
      require(x.cpu_table && !x.cuda_meta, "missing CPU static export table");
      must(load_cpu_table(s.device, x.cpu_table, d.cpu_target_hash, rules, exe));
    } else {
      require(!x.cpu_table && !x.cuda_meta && image.kind == HEFRA_SECTION_CPU_ELF,
              "CPU image/sidecar mismatch");
      auto path = materialize(*s.session, image);
      must(load_cpu_dso(s.device, path.c_str(), d.cpu_target_hash, rules, exe));
    }
    // Record but never submit a probe: check all static spans, geometry, arity,
    // aliasing and alignment now. Constant-dependent minima are rechecked on invoke.
    auto probe = s.begin();
    for (uint32_t k = 0; k < x.kernel_count; ++k) {
      auto expected = cpu_entry_name(*v, x.exec_meta_id, k);
      require(expected.empty() || expected == exe->kernels[k].name, "CPU export entry_name mismatch");
      auto &op = s.ops[pos++];
      op.exe = exe;
      must(probe->dispatch(exe, k, op.grid, op.block, op.shared, op.spans,
                           std::vector<uint64_t>(op.constant_count)));
    }
  }
}
// Link without running a collective. All sizes are derived from the operation,
// not trusted as independent pointer capacities. Each rank has disjoint roots.
void link_group(State &s, Group &g, const HefraSessionCollective &c, HefraBindingFormat fmt,
                uint64_t contributors = 0) {
  uint32_t n = uint32_t(s.ranks.size());
  // Only verified, embedded v2 records carry a contributor mask. Public
  // sidecars cannot opt into this session-private layout via the op number.
  const bool scatter = contributors != 0;
  const bool valid = scatter ? c.op == channel::scatter_mod && c.root && c.root < c.limbs &&
                                   c.limbs <= channel::max_scatter_basis && c.coeffs <= 65536
                             : c.root < n && (c.op == HEFRA_COLLECTIVE_BROADCAST ||
                                   c.op == HEFRA_COLLECTIVE_GATHER_LIMBS || (!c.root &&
                                   (c.op == HEFRA_COLLECTIVE_ALL_GATHER || c.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD)));
  require(c.operands && c.operand_count == n && valid, "invalid collective operation/domain/root");
  require(bool(c.moduli) == (scatter || c.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD), "invalid collective basis");
  size_t width = fmt == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  require(c.coeffs && c.limbs && c.coeffs <= size_t(PTRDIFF_MAX) / width / c.limbs,
          "invalid collective dimensions");
  size_t payload = c.coeffs * width * c.limbs, parts = c.op == HEFRA_COLLECTIVE_ALL_GATHER ? n : 1;
  require(payload <= size_t(PTRDIFF_MAX) / parts, "collective output size overflow");
  size_t output = payload * parts;
  g.session = &s;
  for (uint32_t i = 0; i < n; ++i) {
    const auto &o = c.operands[i];
    auto span = [&](uint32_t id, uint64_t off, size_t bytes) {
      Buffer root = s.ranks[i].root(id), sub;
      require(id < 2 || root->format == fmt || s.ranks[i].reusable_slots,
              "collective parameter slot has wrong format");
      must(root->subspan(off, bytes, fmt, sub));
      g.pins.push_back(sub);
      return sub;
    };
    const bool gather = c.op == HEFRA_COLLECTIVE_GATHER_LIMBS;
    size_t send_bytes = gather ? channel::gather_limb_rows(c.limbs, n, i) * c.coeffs * width
                               : c.op == HEFRA_COLLECTIVE_BROADCAST && c.root != i ? 0 : payload;
    size_t recv_bytes = gather && i != c.root ? 0 : output;
    if (scatter) {
      send_bytes = (contributors >> i) & 1 ? 2 * payload : 0;
      recv_bytes = 2 * channel::scatter_rows(c.root, c.limbs, n, i) * c.coeffs * width;
    }
    Buffer send, recv;
    if (recv_bytes) recv = span(o.recv_resource, o.recv_offset, recv_bytes);
    else require(!o.recv_resource && !o.recv_offset, "noncanonical unused gather receive");
    if (send_bytes) send = span(o.send_resource, o.send_offset, send_bytes);
    else if (gather) require(!o.send_resource && !o.send_offset, "noncanonical unused gather send");
    if (send && recv)
      require(send->root_alloc_id != recv->root_alloc_id || o.send_offset + send_bytes <= o.recv_offset ||
                  o.recv_offset + recv_bytes <= o.send_offset,
              "overlapping collective operands");
    g.ranks.push_back({send ? send->device_ptr : nullptr, recv ? recv->device_ptr : nullptr,
                       send_bytes, recv_bytes, fmt, fmt, nullptr});
  }
  if (c.moduli) {
    for (uint32_t l = 0; l < c.limbs; ++l) {
      auto q = c.moduli[l];
      require(fits_rns_profile(q, fmt), "invalid collective modulus");
      g.moduli.push_back(q);
    }
  }
  g.call = {0, c.op, c.root, n, c.limbs, c.coeffs, c.moduli ? g.moduli.data() : nullptr, g.ranks.data()};
}
void link_transfer(State &s, LinkedTransfer &t, const TransferRecord &r, HefraBindingFormat fmt) {
  // The verifier restricts both endpoints to distinct ranks' arenas/workspaces.
  // Keep the typed subspans in Domain, not in the borrowed bundle or VM frame.
  must(s.rank_at(r.src_rank).root(r.src_resource)->subspan(r.src_offset, r.byte_length, fmt, t.src));
  must(s.rank_at(r.dst_rank).root(r.dst_resource)->subspan(r.dst_offset, r.byte_length, fmt, t.dst));
  t.call = {r.src_rank, r.dst_rank, t.src->device_ptr, t.dst->device_ptr, r.byte_length};
}
// Adapt the verified embedded records to the SAME VM import, span, export-table
// and dry-run dispatch checks as legacy sidecars. These are borrowed only during
// candidate linking: Dispatch/HAL own everything needed after session_open.
uint64_t host_baseline() {
#if defined(__linux__) && defined(__x86_64__)
  return HEFRA_CPU_BASELINE_X86_64;
#elif defined(__linux__) && defined(__aarch64__)
  return HEFRA_CPU_BASELINE_AARCH64;
#else
  return 0; // no supported embedded CPU profile
#endif
}
void check_embedded_cpu(const HefraSessionOptions &o, const HefraPlanDeployment &d, uint64_t hash) {
  require(o.bundle_sha256, "embedded CPU code requires a trusted bundle SHA-256");
  require(!d.exec_count && !d.executables, "cannot override embedded CPU launch contracts");
  require(hash == host_baseline() && (!d.cpu_target_hash || d.cpu_target_hash == hash),
          "unsupported embedded CPU target", HEFRA_STATUS_UNSUPPORTED);
}
void link_cpu_launches(const Verified &v, const HefraBundleMetadata &p, const HefraSessionOptions &o,
                       const HefraDomainDeployment *mapping, HefraPlanDeployment &d,
                       std::vector<HefraSessionExecutable> &executables) {
  for (uint32_t i = 0; i < p.exec_meta_count; ++i) {
    HefraSessionExecutable x;
    uint64_t hash;
    auto st = hefra_bundle_cpu_launch(v.get(), p.exec_meta_ids[i], &x, &hash);
    if (st.code == HEFRA_STATUS_NOT_FOUND) continue; // legacy JSON, caller supplies schedule
    must(st);
    require(p.resources.device_kind == HEFRA_PLAN_CPU && !mapping, "HCL1 requires a single CPU device");
    check_embedded_cpu(o, d, hash);
    executables.push_back(x);
  }
  if (executables.empty()) return;
  require(executables.size() == p.exec_meta_count, "cannot mix embedded and external launch contracts");
  d.cpu_target_hash = host_baseline();
  d.exec_count = p.exec_meta_count;
  d.executables = executables.data();
}
std::unique_ptr<State> candidate(const Verified &v, uint32_t id, HefraPlanDeployment d,
                                 const HefraDomainDeployment *mapping, const HefraSessionOptions &o,
                                 const PinnedMounts &pinned, const HefraStagingOptions *staging,
                                 HefraStagingOptions &selected) {
  auto p = metadata(v, id);
  std::vector<HefraSessionExecutable> embedded;
  const auto *schedule = dispatch_table(*v, id);
  const auto *cg = collective_table(*v, id);
  if (cg) require(mapping && !mapping->collective_count && !mapping->collectives,
                  "embedded collective table requires rank mapping without collective overrides");
  if (schedule) {
    require(!mapping || schedule->version >= 3, "HDS1 v1/v2 require a single device");
    if (p.resources.device_kind == HEFRA_PLAN_CUDA) {
      require(o.bundle_sha256 && !d.exec_count && !d.executables, "CUDA schedule requires trusted digest and no overrides");
      if (!mapping)
        require(d.plan_id == id && std::any_of(std::begin(d.cuda_uuid), std::end(d.cuda_uuid), [](uint8_t b) { return b; }),
                "CUDA schedule requires a trusted nonzero UUID");
    } else {
      check_embedded_cpu(o, d, schedule->cpu_target_hash);
    }
  } else {
    for (uint32_t i = 0; i < p.exec_meta_count; ++i)
      require(!cuda_meta_table(*v, p.exec_meta_ids[i]), "embedded HCK1 requires an HDS1 schedule");
    link_cpu_launches(v, p, o, mapping, d, embedded);
  }
  const auto &r = p.resources;
  auto s = std::make_unique<State>();
  if (auto *outputs = output_spans(*v, id)) s->outputs = *outputs;
  s->queue_count = r.queue_count;
  s->stats.plan_id = id;
  s->stats.device_kind = r.device_kind;
  HefraPlanDomain topology{};
  must(hefra_bundle_plan_domain(v.get(), id, &topology));
  require(bool(mapping) == bool(topology.transport), "missing or surplus domain mapping");
  s->info.rank_count = topology.rank_count;
  s->info.transport = topology.transport;
  s->ranks.resize(topology.rank_count);
  if (mapping) {
    require(std::all_of(std::begin(d.cuda_uuid), std::end(d.cuda_uuid), [](uint8_t b) { return !b; }),
            "legacy CUDA mapping conflicts with explicit domain");
    require(!mapping->reserved && mapping->rank_count == topology.rank_count && mapping->ranks &&
                mapping->collective_count <= 4096 && (!mapping->collective_count || mapping->collectives),
            "invalid domain sidecar");
    s->domain = std::shared_ptr<Domain>(new Domain, Domain::dispose);
    s->domain->records.resize(cg ? cg->records.size() : mapping->collective_count);
  }
  for (uint32_t i = 0; i < topology.rank_count; ++i) {
    s->ranks[i].session = s.get();
    s->ranks[i].ordinal = i;
    if (!mapping) continue;
    const auto &rank = mapping->ranks[i];
    require(rank.logical_rank == topology.logical_ranks[i], "logical rank order mismatch");
    for (uint32_t j = 0; j < i; ++j)
      require(std::memcmp(rank.uuid, mapping->ranks[j].uuid, 16) != 0, "duplicate rank UUID");
    s->ranks[i].suffix = ".rank." + std::to_string(rank.logical_rank);
  }
  prepare_vm(*s, v, p, d, o, schedule != nullptr, cg != nullptr); // allowlist, link and verify; no callbacks or VM execution
  // Legacy sidecar-only plans need neither a group reservation nor an extra
  // HAL stream. Reject impossible async reservations before any device work.
  const bool full_group = topology.transport == HEFRA_PLAN_P2P && vm_uses_builtin(*s->vm, collective_async);
  const bool async_p2p = full_group || (topology.transport == HEFRA_PLAN_P2P && vm_uses_builtin(*s->vm, transfer_async));
  // Only full groups reserve all destination events atomically. A transfer
  // needs one, irrespective of how many other devices belong to the domain.
  if (full_group)
    require(r.event_capacity >= topology.rank_count, "event pool smaller than P2P group",
            HEFRA_STATUS_OUT_OF_MEMORY);
  s->hal = std::make_unique<HalRuntime>(r.event_capacity);
  std::vector<int32_t> ordinals;
  for (uint32_t i = 0; i < topology.rank_count; ++i) {
    auto &rank = s->ranks[i];
    if (r.device_kind == HEFRA_PLAN_CPU) {
      must(s->hal->cpu_device(r.queue_count, rank.device));
    } else {
      require(mapping || d.plan_id, "CUDA requires trusted UUID binding", HEFRA_STATUS_UNSUPPORTED);
      int ordinal = device_ordinal(mapping ? mapping->ranks[i].uuid : d.cuda_uuid, r.target_sm);
      ordinals.push_back(ordinal);
      // The trailing HAL queue is private. Bundle validation, explicit queue
      // selection and copy_queue() still see exactly the declared queue_count.
      must(s->hal->cuda_device(ordinal, r.queue_count + async_p2p, rank.device));
    }
  }
  if (mapping) {
    auto backend = ordinals.empty()                       ? HEFRA_CHANNEL_CPU_SIM
                   : topology.transport == HEFRA_PLAN_P2P ? HEFRA_CHANNEL_P2P
                                                          : HEFRA_CHANNEL_HOST_STAGED;
    // Only legacy collective sidecars retain the all-pairs contract. An
    // explicit domain without communication has no peer requirements.
    constexpr std::array<uint64_t, 64> none{};
    const auto *peers = cg ? cg->peer_sources.data() : mapping->collective_count ? nullptr : none.data();
    must(channel::create(backend, topology.rank_count, ordinals.empty() ? nullptr : ordinals.data(),
                         p.residue_format, peers, &s->domain->channel));
  }
  mount_params(*s, v, p, d, o.enabled_features, pinned);
  require(s->store.validation_bytes_read() == 0, "parameter validation accessed payload");
  const bool workers = ordinals.size() > 1 && (schedule || async_p2p);
  selected = reserve_staging(*s, r, pinned, workers, staging);
  for (auto &rank : s->ranks) {
    reserve(rank, r, persistent_bytes(*v, id), physical_slot_bytes(*v, id));
    if (!schedule) load_code(rank, v, p, d);
  }
  if (schedule) load_schedule(*s, v, p, *schedule);
  if (mapping) {
    const auto fmt = HefraBindingFormat(p.residue_format);
    for (size_t i = 0; i < s->domain->records.size(); ++i) {
      auto &record = s->domain->records[i];
      if (const auto *t = cg ? std::get_if<TransferRecord>(&cg->records[i]) : nullptr)
        link_transfer(*s, record.emplace<LinkedTransfer>(), *t, fmt);
      else if (const auto *sc = cg ? std::get_if<ScatterRecord>(&cg->records[i]) : nullptr)
        link_group(*s, std::get<Group>(record), sc->group, fmt, sc->contributors);
      else
        link_group(*s, std::get<Group>(record), cg ? cg->collective(i) : mapping->collectives[i], fmt);
    }
  }
  HEFRA_TRACE(s->trace_ordinals = ordinals;)
  bind_buffer_calls(*s, v, topology, ordinals, HefraBindingFormat(p.residue_format));
  must(s->hal->drain()); // no initializer side effects before every reservation/zero-fill succeeds
  load_host_code(*s, v, p.residue_format);
  HEFRA_TRACE(s->startup.initializer = profile::timestamp();)
  {
    struct InitializeScope {
      State &s;
      explicit InitializeScope(State &state) : s(state) { s.initializing = true; }
      ~InitializeScope() { s.initializing = false; }
    } phase(*s);
    must(vm_initialize(s->vm.get()));
  }
  must(s->hal->drain());
  HEFRA_TRACE(s->startup.initialized = profile::timestamp();)
  s->reset_fences();
#if HEFRA_ENABLE_CUDA
  prepare_graphs(*s, o);
#endif
  // Only the CUDA multi-rank inference path needs parallel submission. The
  // initializer, single-device plans and legacy synchronous HAL stay direct.
  if (workers) {
    std::vector<Device> devices;
    for (auto &rank : s->ranks) devices.push_back(rank.device);
    must(s->hal->start_cuda_workers(devices, async_p2p));
    // Required workers have priority over optional readers. Never retry the
    // initializer. On reader exhaustion keep the shared prefix of the slab;
    // staging_bytes still describes the full physical reservation.
    if (selected.read_threads) {
      auto result = s->store.start_readers(selected.read_threads);
      if (!staging && (result.code == HEFRA_STATUS_OUT_OF_MEMORY || result.code == HEFRA_STATUS_UNSUPPORTED))
        selected = {};
      else
        must(result);
    }
  }
  return s;
}
} // namespace

struct HefraSession {
  std::atomic<bool> closing{false};
  std::mutex gate;
  std::unique_ptr<State> state;
  HefraSessionInspection closed_info{};
  HefraStagingOptions staging{}; // immutable after candidate selection
  uint64_t closed_download_ns = 0;
};
extern "C" uint32_t hefra_runtime_abi_version() { return HEFRA_RUNTIME_ABI_VERSION; }
extern "C" HefraStatus hefra_session_open(const uint8_t *bytes, size_t n, const HefraSessionOptions *opts,
                                          HefraSession **out) {
  return hefra_session_open_with_pinned(bytes, n, opts, nullptr, 0, out);
}
extern "C" HefraStatus hefra_session_open_with_pinned(const uint8_t *bytes, size_t n, const HefraSessionOptions *opts,
                                                      const HefraPinnedMount *pinned, uint32_t pinned_count,
                                                      HefraSession **out) {
  return hefra_session_open_with_staging(bytes, n, opts, pinned, pinned_count, nullptr, out);
}
extern "C" HefraStatus hefra_session_open_with_staging(const uint8_t *bytes, size_t n, const HefraSessionOptions *opts,
                                                       const HefraPinnedMount *pinned, uint32_t pinned_count,
                                                       const HefraStagingOptions *staging, HefraSession **out) {
  HEFRA_TRACE(const auto open_start = profile::timestamp();)
  if (out) *out = nullptr;
  return guard([&] {
    require(out, "missing session output", HEFRA_STATUS_INVALID_ARGUMENT);
    HefraSessionOptions o{};
    if (opts) {
      require(opts->abi_version == HEFRA_RUNTIME_ABI_VERSION &&
                  (opts->struct_size == sizeof(o) ||
                   opts->struct_size == offsetof(HefraSessionOptions, domain_count)),
              "unsupported session options", HEFRA_STATUS_INVALID_ARGUMENT);
      std::memcpy(&o, opts, opts->struct_size);
    }
    require(!o.reserved && !o.reserved2 && (!o.domain_count || (o.domains && o.bundle_sha256)) &&
                (!o.deployment_count || (o.deployments && o.bundle_sha256)),
            "invalid session options or unbound sidecars", HEFRA_STATUS_INVALID_ARGUMENT);
    auto v = verify(bytes, n, o.enabled_features);
    if (o.bundle_sha256) {
      uint8_t digest[32];
      must(hefra_bundle_sha256(bytes, n, digest));
      require(!std::memcmp(o.bundle_sha256, digest, 32),
              "bundle does not match trusted deployment SHA-256");
    }
    HefraBundleSection index{};
    for (uint32_t i = 0; i < hefra_bundle_count(v.get()); ++i) {
      HefraBundleSection s;
      must(hefra_bundle_at(v.get(), i, &s));
      if (s.kind == HEFRA_SECTION_PLAN_INDEX) index = s;
    }
    require(index.id, "missing PLAN_INDEX");
    std::set<uint32_t> ids;
    for (size_t i = 0; i < index.length; i += 4) ids.insert(word(index.data + i));
    require(o.deployment_count <= ids.size(), "surplus deployments");
    std::map<uint32_t, const HefraPlanDeployment *> deployments;
    uint64_t total_mounts = 0;
    for (uint32_t i = 0; i < o.deployment_count; ++i) {
      auto &d = o.deployments[i];
      total_mounts += d.mount_count;
      require(ids.count(d.plan_id) && deployments.emplace(d.plan_id, &d).second,
              "unknown or duplicate plan deployment");
    }
    if (staging && (staging->chunk_bytes || staging->chunks_per_rank || staging->read_threads))
      require(staging->chunks_per_rank && staging->chunks_per_rank <= 65536 && staging->chunk_bytes &&
                  staging->chunk_bytes <= PTRDIFF_MAX / staging->chunks_per_rank && staging->read_threads <= 64,
              "invalid staging options", HEFRA_STATUS_INVALID_ARGUMENT);
    // Sparse sidecars allow mixing file and memory sources without changing
    // the stride of existing ABI v1 mount/deployment arrays.
    std::map<uint32_t, PinnedMounts> by_plan;
    require(pinned_count <= total_mounts && (!pinned_count || pinned),
            "missing or surplus pinned mount array", HEFRA_STATUS_INVALID_ARGUMENT);
    for (uint32_t i = 0; i < pinned_count; ++i) {
      const auto &m = pinned[i];
      auto it = deployments.find(m.plan_id);
      require(it != deployments.end() && it->second->mounts && m.mount_index < it->second->mount_count &&
                  m.data && m.byte_length && m.byte_length <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(m.data) &&
                  m.retain && m.release && by_plan[m.plan_id].emplace(m.mount_index, &m).second,
              "invalid or duplicate pinned mount", HEFRA_STATUS_INVALID_ARGUMENT);
    }
    require(o.domain_count <= ids.size(), "surplus domain deployments");
    std::map<uint32_t, const HefraDomainDeployment *> domains;
    for (uint32_t i = 0; i < o.domain_count; ++i) {
      const auto &d = o.domains[i];
      require(ids.count(d.plan_id) && domains.emplace(d.plan_id, &d).second,
              "unknown or duplicate domain deployment");
    }
    auto session = std::make_unique<HefraSession>();
    HefraStatus last = status(HEFRA_STATUS_NOT_FOUND, "forced plan not in PLAN_INDEX");
    uint32_t attempts = 0;
    for (size_t i = 0; i < index.length; i += 4) {
      auto id = word(index.data + i);
      if (o.force_plan_id && o.force_plan_id != id) continue;
      ++attempts;
      auto it = deployments.find(id);
      const HefraPlanDeployment none{};
      auto domain = domains.find(id);
      const PinnedMounts no_pins;
      auto pins = by_plan.find(id);
      last = guard([&] {
        session->state = candidate(v, id, it == deployments.end() ? none : *it->second,
                                   domain == domains.end() ? nullptr : domain->second, o,
                                   pins == by_plan.end() ? no_pins : pins->second, staging, session->staging);
      });
      if (!last.code) {
        session->state->stats.candidates_tried = attempts;
        HEFRA_TRACE(session->state->startup.begin = open_start;
                    session->state->startup.end = profile::timestamp();)
        *out = session.release();
        return;
      }
    }
    throw last;
  });
}
static HefraStatus invoke(HefraSession *s, uint32_t ordinal, const HefraHostCallArgs *a,
                          uint32_t uploads = 0, uint64_t *upload_ns = nullptr) {
  return guard([&] {
    require(s && a, "missing session/args", HEFRA_STATUS_INVALID_ARGUMENT);
    std::lock_guard<std::mutex> lock(s->gate);
    require(!s->closing && s->state && !s->state->stats.quarantined, "session closed or quarantined",
            HEFRA_STATUS_DEVICE_ERROR);
    auto &st = *s->state;
    HEFRA_TRACE(profile::Capture capture(st.stats.device_kind == HEFRA_PLAN_CUDA, st.stats.plan_id,
                                         st.info.reserved_vram_bytes, st.trace_ordinals);
                const auto download_before = st.download_ns;)
#if HEFRA_ENABLE_CUDA
    // Sample once per admission so tracing and interleaved A/B runs also
    // bypass already-cached execs. Keep host-only profiler site events too.
    st.graphs.active = st.graphs.context &&
        cuda_graph::enabled(std::getenv("HEFRA_CUDA_GRAPH"), std::getenv("HEFRA_TRACE_GPU")) &&
        cuda_api().available();
    HEFRA_TRACE(if (profile::current.store) st.graphs.active = false;)
#endif
#ifdef HEFRA_TEST_PHASE_TIMING
    st.profile_uploads = uploads;
#else
    (void)uploads;
    (void)upload_ns;
#endif
    auto start = std::chrono::steady_clock::now();
    std::array<int64_t, 64> ii{};
    std::array<HefraVmRef *, 64> rr{};
    auto vm_status = guard([&] {
      require(a->num_i64_rets <= ii.size() && a->num_ref_rets <= rr.size() &&
                  (!a->num_i64_rets || a->i64_rets) && (!a->num_ref_rets || a->ref_rets),
              "invalid invoke outputs", HEFRA_STATUS_INVALID_ARGUMENT);
      for (uint32_t i = 0; i < a->num_ref_rets; ++i)
        require(!a->ref_rets[i], "occupied output", HEFRA_STATUS_INVALID_ARGUMENT);
      auto args = *a;
      args.i64_rets = ii.data();
      args.ref_rets = rr.data();
      st.next_buffer_call = 0;
      must(hefra_vm_execute(st.vm.get(), ordinal, &args));
#ifdef HEFRA_TEST_PHASE_TIMING
      require(!st.profile_uploads, "incomplete benchmark upload prefix");
#endif
      require(st.next_buffer_call == st.buffer_calls.size(), "missing buffer call in Stage 2 export");
      if (!st.outputs.empty()) {
        require(st.delivered.size() == st.outputs.size() && a->num_ref_rets >= st.outputs.size(),
                "missing complete ciphertext results");
        for (size_t i = 0; i < st.outputs.size(); ++i)
          require(rr[i] == st.delivered[i].get(), "ciphertext results returned out of order");
      }
    });
    st.delivered.clear();
    auto hw_status =
        guard([&] { must(st.hal->drain()); }); // also waits on failure, under the same admission lock
    // Failed/cancelled HAL jobs may not have waited for their prefetched
    // chunks. Retire those readers before destroying the capture they use.
    if (vm_status.code || hw_status.code) st.store.stop_readers();
    st.reset_fences();
    const auto end = Clock::now();
    st.info.invocation_wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    HEFRA_TRACE(capture.finish(vm_status.code ? vm_status.code : hw_status.code, &st.startup,
                               profile::timestamp(start), profile::timestamp(end), st.download_ns - download_before);)
    if (vm_status.code || hw_status.code) {
      st.stats.quarantined = 1;
      for (auto *r : rr) hefra_vm_ref_release(r);
      throw vm_status.code ? vm_status : hw_status;
    }
    for (uint32_t i = 0; i < a->num_i64_rets; ++i) a->i64_rets[i] = ii[i];
    for (uint32_t i = 0; i < a->num_ref_rets; ++i) a->ref_rets[i] = rr[i];
#ifdef HEFRA_TEST_PHASE_TIMING
    if (upload_ns) *upload_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(st.inputs_ready - start).count();
#endif
    ++st.stats.invocations_completed;
  });
}
extern "C" HefraStatus hefra_session_invoke(HefraSession *s, uint32_t ordinal, const HefraHostCallArgs *a) {
  return invoke(s, ordinal, a);
}
#ifdef HEFRA_TEST_PHASE_TIMING
#if HEFRA_ENABLE_CUDA
// Distinguish successful real graph launches from a correct fallback in CTest.
extern "C" uint64_t hefra_test_cuda_graph_launches(HefraSession *s) {
  std::lock_guard<std::mutex> lock(s->gate);
  return s->state ? s->state->graphs.launches : 0;
}
#endif
// Private test entry, not part of the deployment ABI. The verifier proves a
// straight-line, upload-only prefix and uses a separate diagnostic Session.
extern "C" HefraStatus hefra_test_invoke_phased(HefraSession *s, uint32_t ordinal, const HefraHostCallArgs *a,
                                              uint32_t uploads, uint64_t *upload_ns) {
  if (!uploads || !upload_ns) return status(HEFRA_STATUS_INVALID_ARGUMENT, "invalid benchmark upload count or timer");
  return invoke(s, ordinal, a, uploads, upload_ns);
}
#endif
static HefraSessionInspection snapshot(State &st) {
  auto info = st.info;
  if (st.domain) {
    info.collective_local_d2d_bytes += st.domain->async_bytes.local_d2d;
    info.collective_p2p_bytes += st.domain->async_bytes.p2p;
  }
  for (auto &rank : st.ranks) {
    info.h2d_bytes += rank.transfers->h2d;
    info.d2h_bytes += rank.transfers->d2h;
    info.stats.live_allocations += rank.device->live_allocs();
    if (rank.device->is_cuda()) {
      if (rank.persistent) info.current_vram_bytes += rank.persistent->byte_length;
      for (auto &b : rank.roots)
        if (b) info.current_vram_bytes += b->byte_length;
    }
  }
  info.stats.free_events = st.hal->pool_free();
  info.stats.file_bytes_read = st.store.file_bytes_read();
  info.validation_bytes_read = st.store.validation_bytes_read();
  info.h2d_bytes += st.store.h2d_bytes_submitted();
  return info;
}
static HefraStatus inspect(HefraSession *s, HefraSessionInspection *out) {
  if (out) *out = {};
  return guard([&] {
    require(s && out, "missing inspect argument", HEFRA_STATUS_INVALID_ARGUMENT);
    std::lock_guard<std::mutex> lock(s->gate);
    *out = s->state ? snapshot(*s->state) : s->closed_info;
  });
}
extern "C" HefraStatus hefra_session_inspect_full(HefraSession *s, HefraSessionInspection *out) {
  return inspect(s, out);
}
extern "C" HefraStatus hefra_session_inspect(HefraSession *s, HefraSessionStats *out) {
  if (!out) return status(HEFRA_STATUS_INVALID_ARGUMENT, "missing inspect output");
  HefraSessionInspection info{};
  auto st = inspect(s, &info);
  *out = info.stats;
  return st;
}
extern "C" HefraStatus hefra_session_inspect_staging(HefraSession *s, HefraStagingOptions *out) {
  if (!s || !out) return status(HEFRA_STATUS_INVALID_ARGUMENT, "missing staging inspection argument");
  *out = s->staging;
  return status();
}
extern "C" HefraStatus hefra_session_inspect_timing(HefraSession *s, uint64_t *execution_ns, uint64_t *end_to_end_ns) {
  return guard([&] {
    require(s && execution_ns && end_to_end_ns && execution_ns != end_to_end_ns,
            "invalid timing arguments", HEFRA_STATUS_INVALID_ARGUMENT);
    std::lock_guard<std::mutex> lock(s->gate);
    const auto &info = s->state ? s->state->info : s->closed_info;
    *end_to_end_ns = info.invocation_wall_ns;
    *execution_ns = *end_to_end_ns - (s->state ? s->state->download_ns : s->closed_download_ns);
  });
}
extern "C" HefraStatus hefra_session_close(HefraSession *s) {
  return guard([&] {
    require(s, "null session", HEFRA_STATUS_INVALID_ARGUMENT);
    s->closing = true;
    std::lock_guard<std::mutex> lock(s->gate);
    if (s->state) {
      auto st = s->state->hal->close();
      // On a HAL error a quarantined group may still own the domain. Let
      // its final owner dispose of the channel, never free scratch or peer
      // links underneath an unconfirmed stream.
      if (!st.code && s->state->domain) {
        st = hefra_channel_destroy(&s->state->domain->channel);
        if (s->state->domain->channel) must(st); // keep all operands; close may retry
      }
      // Keep the device counters (not buffers) alive across disposal. Report
      // measured post-close liveness rather than assuming a drain freed roots.
      std::array<Device, 64> devices;
      for (size_t i = 0; i < s->state->ranks.size(); ++i) devices[i] = s->state->ranks[i].device;
      s->closed_info = snapshot(*s->state);
      s->closed_download_ns = s->state->download_ns;
      s->state.reset();
      auto &info = s->closed_info;
      info.stats.live_allocations = 0;
      for (auto &dev : devices)
        if (dev) info.stats.live_allocations += dev->live_allocs();
      if (!info.stats.live_allocations) info.current_vram_bytes = 0;
      must(st);
    }
  });
}
extern "C" void hefra_session_destroy(HefraSession *s) {
  if (s) {
    hefra_session_close(s);
    delete s;
  }
}
#if !HEFRA_ENABLE_CUDA
extern "C" int hefra_rns_cuda_create(const HefraRnsContext *, int, HefraCudaRnsContext **out) {
  if (out) *out = nullptr;
  return HEFRA_STATUS_UNSUPPORTED;
}
extern "C" int hefra_rns_cuda(HefraCudaRnsContext *, const HefraRnsCall *, void *) {
  return HEFRA_STATUS_UNSUPPORTED;
}
extern "C" int hefra_rns_cuda_metrics(const HefraCudaRnsContext *, HefraRnsMetrics *out) {
  if (out) *out = {};
  return HEFRA_STATUS_UNSUPPORTED;
}
extern "C" void hefra_rns_cuda_destroy(HefraCudaRnsContext *) {}
#endif
