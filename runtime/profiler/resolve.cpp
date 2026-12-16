#include "store.h"
#include "perfetto.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string_view>

namespace hefra::rt::profile {
namespace {
using std::to_string;
using Point = std::pair<uint32_t, uint64_t>;
struct Task {
  const Event *job = nullptr;
  std::vector<Point> deps;
  size_t take = 0, submit = 0, issue = 0;
};
void arg(Row &r, const char *key, uint64_t n) { r.args.emplace_back(key, to_string(n)); }
void text(Row &r, const char *key, const std::string &value) { r.args.emplace_back(key, value); }
std::string endpoint(uint64_t rank) { return rank == host ? "Host" : "R" + to_string(rank); }

// Resolve after drain. In particular, a dependency that blocks a FIFO head
// does not imply that the worker slept: it may have served another lane.
class Timeline {
  const Store &s;
  std::vector<Row> rows;
  std::vector<Counter> counters;
  std::map<uint32_t, const Event *> calls, info;
  std::map<uint32_t, Task> tasks;
  std::map<Point, size_t> published, completed;
  std::map<uint32_t, size_t> origins, wake, imports;
  std::map<uint64_t, size_t> apis;
  struct Input { uint64_t copy_end = 0, observed = 0; };
  std::map<uint32_t, Input> inputs;
  uint64_t flows = 0, unmatched = 0;

  void link(size_t from, size_t to) {
    if (!from || !to || rows[from].start_ns > rows[to].start_ns) return;
    rows[from].flow_out.push_back(++flows);
    rows[to].flow_in.push_back(flows);
  }
  std::string purpose(const Event &e) const {
    if (auto it = info.find(e.call); it != info.end()) return it->second->name;
    auto it = calls.find(e.call);
    if (it == calls.end()) return "Internal";
    const std::string_view name = it->second->name;
    if (name.find("dispatch") != name.npos) return "Dispatch";
    if (name.find("copy") != name.npos) return "Copy";
    if (name.find("fill") != name.npos) return "Fill";
    return std::string(name);
  }
  std::string lane(const Event &e) const {
    const auto it = tasks.find(e.job);
    if (it == tasks.end() || !it->second.job) return "VM";
    const auto &job = *it->second.job;
    if (std::string_view(job.name) == "Comm") return "Comm";
    return "R" + to_string(job.b);
  }
  void annotate(Row &r, const Event &e) const {
    if (e.call) arg(r, "call", e.call);
    if (e.job) arg(r, "job", e.job);
    text(r, "purpose", purpose(e));
    const auto it = info.find(e.call);
    if (it != info.end()) {
      const auto &detail = *it->second;
      const std::string_view p = detail.name;
      if (p == "EVK" || p == "Plaintext" || p == "Coefficient" || p == "Raw") {
        arg(r, "parameter", detail.a);
        arg(r, "slot", detail.b);
        if (p == "EVK") text(r, "evk", detail.c == 1 ? "Relin" : detail.c == 2 ? "Rotation" : "Other");
      } else if (p == "PointToPoint") {
        arg(r, "transfer_id", detail.a); // HCG ordinal, not the full-domain sequence
        if (e.kind == Kind::Import) {
          text(r, "src", endpoint(detail.b >> 32));
          text(r, "dst", endpoint(uint32_t(detail.b)));
          arg(r, "bytes", detail.c);
        }
      } else if (p != "Input" && p != "Output") arg(r, "sequence", detail.a);
    }
    const auto jt = tasks.find(e.job);
    const auto *job = jt == tasks.end() ? nullptr : jt->second.job;
    if (job && std::string_view(job->name) != "Comm") arg(r, "rank", job->b);
    if (e.kind == Kind::Scatter) {
      arg(r, "origin", e.id);
      text(r, "dst", endpoint(e.c));
      std::string sources;
      uint64_t bytes = 0;
      for (uint32_t src = 0; src < 64; ++src) if ((e.b >> src) & 1) {
        if (!sources.empty()) sources += ',';
        sources += endpoint(src);
        bytes += e.a;
      }
      if (!sources.empty()) text(r, "remote_sources", sources);
      arg(r, "remote_bytes", bytes); // requested peer operands, never a memcpy
      return;
    }
    if (e.kind == Kind::Launch && std::string_view(e.name) != "Group enqueue") {
      arg(r, "ordinal", e.a);
      if (e.b != UINT32_MAX) arg(r, "site", e.b);
    }
    if (e.kind == Kind::Fill || e.kind == Kind::Copy || e.kind == Kind::Launch) arg(r, "origin", e.id);
    if (e.kind == Kind::Fill) {
      if (job) {
        text(r, "src", endpoint(job->b)); text(r, "dst", endpoint(job->b));
      }
      return;
    }
    if (e.kind != Kind::Copy) return;
    uint64_t src = e.b, dst = e.c;
    const std::string_view route = e.name;
    if (job && src == host && dst == host) {
      if (route == "H2D" || route == "D2D") dst = job->b;
      if (route == "D2H" || route == "D2D") src = job->b;
    }
    text(r, "transport", e.name);
    text(r, "src", endpoint(src));
    text(r, "dst", endpoint(dst));
  }
  // A group FIFO is independent of the order (or subset) of its targets.
  static std::string fifo(const Event &job) {
    return std::string_view(job.name) == "Comm" ? "Comm" : "Q" + to_string(job.a);
  }
  void host_rows(const std::vector<const Event *> &events) {
    std::map<uint32_t, int64_t> inflight;
    std::vector<Counter> transfers;
    std::map<std::string, uint64_t> previous_take;
    for (auto ep : events) {
      const Event &e = *ep;
      const auto id = rows.size();
      const auto q = "Q" + to_string(e.a);
      const Point point{e.a, e.b};
      Row r{"", e.name, e.start, e.end};
      switch (e.kind) {
      case Kind::Import:
        r.track = "01 VM";
        imports[e.call] = id;
        // RNS callback writebacks also use host_copy, but are not inputs.
        if (purpose(e) == "Input" && std::string_view(e.name).find("hal.upload") == 0)
          inputs.emplace(e.call, Input{});
        arg(r, "fn", e.a); arg(r, "pc", e.b);
        break;
      case Kind::Download:
        r.track = "05 Phases";
        break;
      case Kind::HostWait:
        r.track = "02 Host waits";
        arg(r, "detail", e.a);
        wake[e.id] = id;
        break;
      case Kind::Read:
        r.track = "03 Parameter reads";
        arg(r, "bytes", e.a); arg(r, "offset", e.b);
        if (e.c) arg(r, "background", 1);
        break;
      case Kind::Take:
      case Kind::Cancel: {
        auto &task = tasks[e.job];
        if (!task.job) continue;
        auto &job = *task.job;
        const auto key = fifo(job);
        r.track = "21 Take " + key;
        arg(r, "queue", job.a);
        counters.push_back({"50 FIFO " + key, e.start, int64_t(e.a)});
        if (e.kind == Kind::Take && !s.dropped && task.issue) {
          const auto issue = rows[task.issue].start_ns;
          const auto head = std::max(issue, previous_take[key]);
          auto ready = head;
          for (auto p : task.deps) {
            auto found = published.find(p);
            if (found != published.end()) ready = std::max(ready, rows[found->second].start_ns);
          }
          arg(r, "fifo_ns", head - issue);
          arg(r, "wait_publish_ns", ready - head);
          arg(r, "ready_to_take_ns", e.start - std::min(e.start, ready));
          if (ready > head)
            rows.push_back({"22 Queue " + key, "WaitPublish", head, ready,
                            {{"job",to_string(e.job)}}});
        }
        if (e.kind == Kind::Take) task.take = rows.size();
        previous_take[key] = e.start;
        break;
      }
      case Kind::Submit: {
        auto &task = tasks[e.job];
        if (!task.job) continue;
        task.submit = id;
        const std::string_view mode = task.job->name;
        r.track = mode == "Comm" ? "11 Comm" : mode == "Direct" ? "10 Direct " + lane(e)
                                                                  : "10 Submit " + lane(e);
        r.name = purpose(e);
        arg(r, "width", task.job->c); text(r, "mode", task.job->name);
        break;
      }
      case Kind::CpuExecute:
        r.track = "12 CPU " + q; break;
      case Kind::Retire:
        r.track = "20 " + q + " tickets";
        arg(r, "queue", e.a); arg(r, "epoch", e.b); arg(r, "pins", e.c);
        break;
      case Kind::Issue:
      case Kind::Publish:
      case Kind::Complete:
        r.track = "20 " + q + " tickets";
        arg(r, "queue", e.a); arg(r, "epoch", e.b);
        if (e.kind == Kind::Issue) {
          auto &task = tasks[e.job];
          if (task.job && task.job->a == e.a) {
            task.issue = id;
            counters.push_back({"50 FIFO " + fifo(*task.job), e.start, int64_t(e.c)});
          }
        } else {
          if (e.kind == Kind::Publish) { published[point] = id; ++inflight[point.first]; }
          else {
            completed[point] = id;
            --inflight[point.first];
            if (auto it = inputs.find(e.call); it != inputs.end()) it->second.observed = e.start;
          }
          if (!s.dropped) counters.push_back({"51 Pending " + q, e.start, inflight[point.first]});
        }
        break;
      case Kind::PoolFree:
        counters.push_back({"52 Free events", e.start, int64_t(e.a)}); continue;
      case Kind::PoolWait:
        r.track = "23 Pool " + lane(e);
        arg(r, "requested", e.a); arg(r, "available", e.b);
        break;
      case Kind::StreamWait:
        r.track = "24 Stream waits " + lane(e);
        arg(r, "src_queue", e.a); arg(r, "src_epoch", e.b); arg(r, "dst_queue", e.c);
        break;
      case Kind::Fill:
      case Kind::Scatter:
      case Kind::Launch:
        r.track = "25 Launch " + lane(e);
        origins[e.id] = id;
        break;
      case Kind::Copy: {
        if (!e.a) continue;
        r.track = "40 Transfers " + lane(e);
        if (r.name == "CPU copy" && inputs.count(e.call)) inputs[e.call].copy_end = e.end;
        r.name += " / " + purpose(e);
        arg(r, "bytes", e.a);
        transfers.push_back({"53 Submitted bytes / " + r.name, e.end, int64_t(e.a)});
        origins[e.id] = id;
        break;
      }
      case Kind::Failure:
        r.track = "04 Failures"; break;
      default: continue;
      }
      annotate(r, e);
      rows.push_back(std::move(r));
      const auto &task = tasks[e.job];
      switch (e.kind) {
      case Kind::Issue: link(imports[e.call], id); break;
      case Kind::Publish: link(task.submit, id); break;
      case Kind::Complete: link(published[point], id); break;
      case Kind::Retire: link(completed[point], id); break;
      case Kind::Launch: case Kind::Scatter: case Kind::Copy: case Kind::Fill:
        link(e.job ? task.submit : imports[e.call], id);
        break;
      default: break;
      }
    }
    // Independent submitters can return in a different order than they entered.
    std::stable_sort(transfers.begin(), transfers.end(), [](const auto &a, const auto &b) {
      return a.time_ns < b.time_ns;
    });
    std::map<std::string, int64_t> copied;
    for (auto &c : transfers) {
      c.value = (copied[c.track] += c.value);
      counters.push_back(std::move(c));
    }
    // A dependency is a flow, NOT a blocking duration. StreamWaitEvent slices
    // measure host API time only. One group may publish many physical tickets.
    for (auto &[id, task] : tasks) {
      if (!task.job) continue;
      link(task.issue, task.take);
      link(task.take ? task.take : imports[task.job->call], task.submit);
      for (auto dep : task.deps) link(published[dep], task.take ? task.take : task.submit);
    }
    for (auto ep : events) {
      const auto &e = *ep;
      if (e.kind == Kind::AwaitPoint && wake.count(e.c)) {
        auto target = wake.at(e.c);
        const auto end = rows[target].end_ns;
        const Point point{e.a, e.b};
        rows.push_back({"06 Resume", "Await return", end, end,
                        {{"queue",to_string(e.a)}, {"epoch",to_string(e.b)}}});
        link(completed[point], rows.size() - 1);
      }
    }
  }
  void gpu_rows() {
    // CUPTI buffers need not arrive in time or correlation order. Keep API
    // CPU time separate from each physical GPU stream's execution interval.
    for (bool api : {true, false}) for (const auto &g : s.activities) {
      if ((g.kind == GpuKind::Api) != api || !g.start_ns || g.end_ns < g.start_ns) continue;
      const auto it = g.token <= s.events.size() ? origins.find(static_cast<uint32_t>(g.token)) : origins.end();
      if (it == origins.end()) {
        if (!api && g.start_ns >= s.start && g.start_ns <= s.end) ++unmatched;
        continue; // never attribute unrelated process-wide CUDA work to a job
      }
      const auto &event = s.events[g.token - 1];
      auto track = api ? "26 CUDA API " + lane(event)
                       : "30 GPU " + to_string(g.device) + " / S" + to_string(g.stream);
      Row r{track, g.name, g.start_ns, g.end_ns};
      annotate(r, event);
      text(r, "kind", api ? "api" : g.kind == GpuKind::Kernel ? "kernel" : "copy");
      arg(r, "correlation", g.correlation);
      if (!api) {
        arg(r, "context", g.context); arg(r, "device", g.device); arg(r, "stream", g.stream);
        if (g.kind == GpuKind::Copy) {
          if (auto it = inputs.find(event.call); it != inputs.end())
            it->second.copy_end = std::max(it->second.copy_end, g.end_ns);
          arg(r, "bytes", g.bytes);
          if (event.kind != Kind::Copy) text(r, "transport", g.name);
        }
      }
      rows.push_back(std::move(r));
      auto &api_row = apis[g.correlation];
      link(!api && api_row ? api_row : it->second, rows.size() - 1);
      if (api) api_row = rows.size() - 1;
    }
  }
  // Consecutive uploads (possibly joined across ranks) form one batch.
  // Resolve after drain: publication and the return of an async import are
  // NOT completion. A host-only Complete is an upper bound, never a GPU time.
  void input_phases(const std::vector<const Event *> &events) {
    arg(rows.front(), "input_calls", inputs.size());
    if (inputs.empty()) return;
    uint64_t begin = s.start, end = 0, count = 0;
    bool observed = false;
    auto flush = [&] {
      if (count)
        rows.push_back({"05 Phases", "Input upload", begin, end,
                        {{"source", observed ? "completion" : "copy"}, {"calls", to_string(count)}}});
      begin = end = count = 0;
      observed = false;
    };
    for (auto *e : events) {
      if (e->kind != Kind::Import) continue;
      auto it = inputs.find(e->call);
      if (it == inputs.end()) {
        if (std::string_view(e->name) != "hal.fence_join") flush();
        continue;
      }
      const auto &input = it->second;
      const auto tail = input.copy_end ? input.copy_end : input.observed;
      if (tail < e->start || tail > s.end) return; // no evidence for this batch
      if (!begin) begin = e->start;
      end = std::max(end, tail);
      observed |= !input.copy_end;
      ++count;
    }
    flush();
  }
public:
  explicit Timeline(const Store &store) : s(store) {}
  void write() {
    std::vector<const Event *> events;
    for (const auto &e : s.events) {
      if (!e.id) continue;
      events.push_back(&e);
      if (e.kind == Kind::Import) calls[e.id] = &e;
      if (e.kind == Kind::Info) info[e.call] = &e;
      if (e.kind == Kind::Job) tasks[e.job].job = &e;
      if (e.kind == Kind::Need) tasks[e.job].deps.emplace_back(e.a, e.b);
    }
    std::stable_sort(events.begin(), events.end(), [](auto a, auto b){return a->start < b->start;});
    rows.push_back({"00 Session", "Invoke", s.start, s.end});
    if (s.startup.end) {
      const auto &init = s.startup;
      rows.push_back({"05 Phases", "Session open", init.begin, init.end});
      rows.push_back({"05 Phases", "VM initialization", init.initializer, init.initialized});
      arg(rows.front(), "phase_version", 1);
      arg(rows.front(), "download_ns", s.download_ns);
    }
    host_rows(events);
    gpu_rows();
    if (s.startup.end) input_phases(events);
    Row &summary = rows.front();
    arg(summary, "invocation", s.invocation); arg(summary, "plan", s.plan);
    arg(summary, "status", s.status); arg(summary, "runtime_dropped", s.dropped);
    arg(summary, "gpu_dropped", s.gpu_dropped); arg(summary, "gpu_unattributed", unmatched);
    arg(summary, "reserved_bytes", s.reserved); arg(summary, "cupti", s.gpu);
    for (size_t i = 0; i < s.ordinals.size(); ++i)
      summary.args.emplace_back("rank_" + to_string(i) + "_ordinal", to_string(s.ordinals[i]));
    if (!s.gpu_error.empty()) text(summary, "gpu_error", s.gpu_error);
    std::string error;
    if (!write_perfetto(s.path, rows, counters, error)) throw std::runtime_error(error);
    std::fprintf(stderr, "hefra profile: %s (%zu events, %zu counters, %llu flows, "
                 "%llu dropped, %llu unassociated GPU activities)\n", s.path.c_str(), rows.size(),
                 counters.size(), (unsigned long long)flows,
                 (unsigned long long)(s.dropped.load() + s.gpu_dropped), (unsigned long long)unmatched);
  }
};
} // namespace
void resolve(const Store &s) { Timeline(s).write(); }
} // namespace hefra::rt::profile
