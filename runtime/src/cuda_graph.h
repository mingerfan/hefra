// Private single-queue CUDA Graph policy and transaction. Keep the driver
// interface injectable so CPU-only tests can exercise partial captures.
#pragma once

#include "hefra_rt/hal.h"
#include <algorithm>
#include <charconv>
#include <cstring>

namespace hefra::rt::cuda_graph {
constexpr uint32_t default_chunk = 8192;

inline bool enabled(const char *mode, const char *trace_gpu) {
  if (!mode || (trace_gpu && !std::strcmp(trace_gpu, "1"))) return false;
  if (!std::strcmp(mode, "auto") || !std::strcmp(mode, "on") || !std::strcmp(mode, "1")) return true;
  if (std::strcmp(mode, "off") && std::strcmp(mode, "0"))
    std::fprintf(stderr, "hefra CUDA: invalid HEFRA_CUDA_GRAPH (expected auto/on/off); disabling graphs\n");
  return false;
}
inline uint32_t chunk_size(const char *value) {
  if (!value) return default_chunk;
  uint32_t size = 0;
  const char *end = value + std::strlen(value);
  auto parsed = std::from_chars(value, end, size);
  if (parsed.ec == std::errc{} && parsed.ptr == end && size) return size;
  std::fprintf(stderr, "hefra CUDA: invalid HEFRA_CUDA_GRAPH_CHUNK; using %u\n", default_chunk);
  return default_chunk;
}

// Never let an explicit opt-in override static admission or skip warmup.
inline bool eligible(uint32_t ranks, bool resident, uint64_t completed, uint64_t count) {
  return ranks == 1 && resident && completed && count >= 2;
}
// The Session checks extent, expanded byte budget, phase and constants of
// the entire HDS1 interval before creating a cache entry.
inline bool static_site(bool init_only, uint32_t arity, bool fixed, uint32_t queue, uint32_t first_queue) {
  return !init_only && (!arity || fixed) && queue == first_queue;
}

// A range belongs to one Session, context and queue. Capture *all* chunks
// before launching any: a recoverable failure can then run the original
// sequence once, even if the last instantiate failed. Never retry a launch.
template<class Driver> class Range {
  using Stream = typename Driver::Stream;
  using Graph = typename Driver::Graph;
  using Exec = typename Driver::Exec;
  const Driver &api;
  std::vector<Exec> execs;
  bool disabled = false;

  struct Capture {
    const Driver &api;
    Stream stream;
    Graph graph{};
    bool active = true;
    int finish() noexcept {
      active = false;
      return api.end(stream, &graph);
    }
    ~Capture() {
      if (active) finish(); // includes host exceptions and failed kernel enqueues
      if (graph) api.destroy(graph);
    }
  };
  static HefraStatus failure(const char *op, int code) {
    auto st = status(HEFRA_STATUS_DEVICE_ERROR);
    std::snprintf(st.message, sizeof(st.message), "%s failed during CUDA graph submission (%d)", op, code);
    return st;
  }
  template<class Emit>
  HefraStatus capture(Stream stream, uint32_t count, uint32_t chunk, Emit &emit) {
    // Commit only after all instantiations succeed. Any early return or
    // exception retires the prefix and even a partially returned handle.
    Range pending(api);
    pending.execs.resize(1 + (count - 1) / chunk);
    uint32_t first = 0;
    for (auto &exec : pending.execs) {
      const auto n = std::min(chunk, count - first);
      int rc = api.begin(stream);
      if (rc) return api.recoverable(rc) ? status() : failure("cuStreamBeginCapture", rc);
      Capture scope{api, stream};
      if (auto st = emit(first, n); st.code) return st;
      rc = scope.finish();
      if (rc) return failure("cuStreamEndCapture", rc);
      if (!scope.graph) return status(HEFRA_STATUS_DEVICE_ERROR, "CUDA capture returned no graph");
      size_t nodes = 0;
      rc = api.nodes(scope.graph, nullptr, &nodes);
      if (rc) return api.recoverable(rc) ? status() : failure("cuGraphGetNodes", rc);
      if (nodes != n) return status(HEFRA_STATUS_DEVICE_ERROR, "unexpected CUDA graph node count");
      rc = api.instantiate(&exec, scope.graph);
      if (rc) return api.recoverable(rc) ? status() : failure("cuGraphInstantiate", rc);
      if (!exec) return status(HEFRA_STATUS_DEVICE_ERROR, "CUDA instantiate returned no executable");
      first += n;
    }
    execs.swap(pending.execs);
    return {};
  }

public:
  explicit Range(const Driver &driver) : api(driver) {}
  Range(const Range &) = delete;
  Range &operator=(const Range &) = delete;
  ~Range() {
    for (auto exec : execs) if (exec) api.destroy_exec(exec);
  }
  bool bypass() const { return disabled; }
  size_t size() const { return execs.size(); }

  // Called inside ONE HAL enqueue, with the owning context current. `emit`
  // submits only validated kernels, no HAL events, waits or nested submissions.
  template<class Emit>
  HefraStatus run(Stream stream, uint32_t count, uint32_t chunk, Emit emit) {
    if (execs.empty()) {
      if (!disabled) {
        if (auto st = capture(stream, count, chunk, emit); st.code) return st;
        disabled = execs.empty(); // recoverable driver limitation, do not retry
      }
      if (disabled) return emit(0, count);
    }
    for (auto exec : execs)
      if (int rc = api.launch(exec, stream)) return failure("cuGraphLaunch", rc);
    return {};
  }
};
} // namespace hefra::rt::cuda_graph
