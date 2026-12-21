// No CUDA headers, device or driver needed. Exercise the production transaction
// with failures that are difficult to induce safely on a shared GPU.
#include "../src/cuda_graph.h"
#include <stdexcept>

namespace {
using namespace hefra::rt;
using namespace hefra::rt::cuda_graph;
void check(bool ok, const char *msg) {
  if (!ok) throw std::runtime_error(msg);
}
void policy() {
  for (auto mode : {"auto", "on", "1"}) {
    check(enabled(mode, nullptr) && enabled(mode, "0"), "opt-in disabled");
    check(!enabled(mode, "1"), "CUPTI lost attribution");
  }
  check(!enabled(nullptr, nullptr) && !enabled(nullptr, "0") && !enabled(nullptr, "1"),
        "unset mode must not opt into capture");
  for (auto mode : {"0", "off", "", "yes"}) check(!enabled(mode, "0"), "invalid opt-in");
  check(chunk_size(nullptr) == 8192 && chunk_size("1") == 1 && chunk_size("16384") == 16384, "chunk size");
  for (auto size : {"", "0", "-1", "8192x", "4294967296"})
    check(chunk_size(size) == default_chunk, "invalid chunk accepted");
  check(eligible(1, true, 1, 2) && !eligible(2, true, 1, 2) && !eligible(1, false, 1, 2) &&
        !eligible(1, true, 0, 2) && !eligible(1, true, 1, 1), "rank/residency/warmup/short range policy");
  check(static_site(false, 0, false, 1, 1) && static_site(false, 3, true, 0, 0) &&
        !static_site(true, 0, false, 1, 1) && !static_site(false, 1, false, 1, 1) &&
        !static_site(false, 1, true, 1, 0), "dynamic, init-only or mixed-queue site");
}

enum class Fault { None, Begin, Kernel, Throw, End, Nodes, Instantiate, Launch };
struct Driver {
  using Stream = int;
  using Graph = int;
  using Exec = int;
  Fault fault = Fault::None;
  mutable int starts = 0, ends = 0, graphs = 0, instances = 0, releases = 0, launches = 0;
  mutable bool active = false;
  uint32_t current = 0, plain = 0;
  std::vector<uint32_t> slices;
  mutable std::vector<uint32_t> executed;
  bool fail(Fault f) const { return fault == f && starts == 2; }
  bool recoverable(int rc) const { return rc == 1; }
  int begin(Stream s) const {
    check(s == 42 && !active, "nested capture or wrong stream");
    ++starts;
    if (fail(Fault::Begin)) return 1;
    active = true;
    return 0;
  }
  HefraStatus emit(uint32_t offset, uint32_t count) {
    if (!active) {
      check(!offset && !launches && releases == instances && ends == graphs, "partial or premature fallback");
      plain += count;
      return {};
    }
    check(offset == current, "gap or overlap between slices");
    current += count;
    slices.push_back(count);
    if (fail(Fault::Throw)) throw std::bad_alloc();
    if (fail(Fault::Kernel)) return status(HEFRA_STATUS_DEVICE_ERROR, "injected kernel error");
    return {};
  }
  int end(Stream, Graph *out) const {
    check(active, "unbalanced end");
    active = false;
    *out = ++ends; // even failed operations may have handed back a handle
    return fail(Fault::End) ? 2 : 0;
  }
  int nodes(Graph graph, void *, size_t *count) const {
    *count = slices.at(graph - 1) + fail(Fault::Nodes);
    return 0;
  }
  int instantiate(Exec *exec, Graph graph) const {
    *exec = graph;
    ++instances;
    return fail(Fault::Instantiate) ? 1 : 0;
  }
  void destroy(Graph) const { ++graphs; }
  void destroy_exec(Exec) const { ++releases; }
  int launch(Exec exec, Stream s) const {
    check(!active && s == 42 && ends == graphs, "launch inside capture");
    ++launches;
    if (fault == Fault::Launch && launches == 2) return 1;
    executed.push_back(slices.at(exec - 1));
    return 0;
  }
  void clean() const {
    check(!active && ends == graphs && instances == releases, "capture or graph handle leaked");
  }
};
void transaction(uint32_t count, Fault fault = Fault::None) {
  Driver d;
  d.fault = fault;
  {
    Range<Driver> range(d);
    auto run = [&] {
      return range.run(42, count, default_chunk, [&](uint32_t offset, uint32_t n) { return d.emit(offset, n); });
    };
    if (fault == Fault::Throw) {
      try { run(); check(false, "swallowed exception"); } catch (const std::bad_alloc &) {}
      check(!d.launches && !d.plain, "executed after throw");
    } else if (fault == Fault::Begin || fault == Fault::Instantiate) {
      check(!run().code && range.bypass() && d.plain == count && !d.launches, "unsafe capture fallback");
      check(!run().code && d.starts == 2 && d.plain == 2 * count, "retried failed capture");
    } else if (fault != Fault::None) {
      check(run().code == HEFRA_STATUS_DEVICE_ERROR && !d.plain, "driver error silently retried");
      check(d.launches == (fault == Fault::Launch ? 2 : 0), "unexpected partial graph submission");
    } else {
      const auto chunks = (count + 8191) / 8192;
      check(!run().code && d.current == count && range.size() == chunks, "wrong graph coverage");
      check(!run().code && d.starts == int(chunks) && d.launches == int(2 * chunks), "replay recaptured");
      for (uint32_t i = 0; i < chunks; ++i) {
        const auto n = std::min(8192u, count - i * 8192);
        check(d.executed.at(i) == n && d.executed.at(i + chunks) == n, "wrong chunk order or length");
      }
    }
  }
  d.clean();
}
} // namespace
int main() {
  try {
    policy();
    for (unsigned count : {1, 8191, 8192, 8193, 109425}) transaction(count);
    for (auto fault : {Fault::Begin, Fault::Kernel, Fault::Throw, Fault::End, Fault::Nodes,
                       Fault::Instantiate, Fault::Launch}) transaction(16385, fault);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
