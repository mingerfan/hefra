#pragma once

// Internal only. Compile probes AND extra Job/Slot fields out of normal builds.
#ifndef HEFRA_ENABLE_PROFILER
#define HEFRA_TRACE(...)
#else
#define HEFRA_TRACE(...) __VA_ARGS__

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace hefra::rt::profile {

struct Store;
constexpr uint32_t host = UINT32_MAX;
struct Context {
  Store *store = nullptr;
  uint32_t call = 0, job = 0;
};
extern thread_local Context current;
inline thread_local uint32_t recording_site = UINT32_MAX;
struct Site {
  uint32_t previous = recording_site;
  explicit Site(uint32_t id) noexcept { recording_site = id; }
  ~Site() { recording_site = previous; }
};

// Only value IDs cross a thread boundary. Store is alive through the invocation
// drain, including lock-external release and the failure path.
struct Bind {
  Context saved = current;
  explicit Bind(Context ctx) noexcept { current = ctx; }
  ~Bind() { current = saved; }
};

enum class Kind : uint8_t {
  Import, Info, Job, Issue, Take, Need, Submit, CpuExecute, Publish, Complete, Retire,
  Cancel, Failure, StreamWait, HostWait, AwaitPoint, PoolWait, PoolFree,
  Launch, Scatter, Fill, Copy, Read, Download
};

using Clock = std::chrono::steady_clock;
inline uint64_t timestamp(Clock::time_point time = Clock::now()) noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}
// Session open precedes capture selection (and potentially many warmups).
// Retain only host timestamps, never pointers into a Store or a live CUPTI session.
struct Startup {
  uint64_t begin = 0, initializer = 0, initialized = 0, end = 0;
};
struct Event {
  uint64_t start, end, a, b, c;
  const char *name; // literals or the invoking module's immutable string table
  uint32_t id, call, job;
  Kind kind;
};
Event *record(Kind kind, const char *name, uint64_t a = 0, uint64_t b = 0,
              uint64_t c = 0) noexcept;
void describe(const char *purpose, uint64_t id = 0, uint64_t slot = 0) noexcept;
Context job(const char *mode, uint32_t queue, uint32_t rank, uint64_t width = 1) noexcept;

struct Span {
  Event *event;
  Span(Kind kind, const char *name, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) noexcept
      : event(record(kind, name, a, b, c)) {}
  ~Span();
  Span(const Span &) = delete;
};
struct Import : Span {
  Bind restore{current};
  Import(const char *name, uint32_t fn, uint32_t pc) noexcept;
};
// Scope only the actual call on the submitting thread, never the recording VM.
struct Activity : Span {
  bool pushed;
  Activity(Kind kind, const char *name, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) noexcept;
  ~Activity();
  void failed() noexcept { if (event) event->kind = Kind::Failure; }
};

class Capture {
  std::unique_ptr<Store> data_;
  Context saved_;
public:
  Capture(bool cuda, uint32_t plan, uint64_t reserved_bytes,
          const std::vector<int32_t> &ordinals) noexcept;
  void finish(uint32_t status, const Startup *startup = nullptr, uint64_t begin = 0,
              uint64_t end = 0, uint64_t download_ns = 0) noexcept;
  ~Capture();
};

} // namespace hefra::rt::profile
#endif
