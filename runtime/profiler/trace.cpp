#include "store.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace hefra::rt::profile {
namespace {
// The session gate is local, but CUPTI and capture selection are process-wide.
// Hold through detach and export, never wait on another invocation.
std::atomic_flag capturing = ATOMIC_FLAG_INIT;
uint64_t generation = 0, series_calls = 0;

uint32_t option(const char *name, uint32_t fallback, uint32_t maximum) {
  const char *text = std::getenv(name);
  if (!text) return fallback;
  char *end = nullptr;
  const auto n = std::strtoul(text, &end, 10);
  if (*end || !n || n > maximum) throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<uint32_t>(n);
}
} // namespace

thread_local Context current;

Event *record(Kind kind, const char *name, uint64_t a, uint64_t b, uint64_t c) noexcept {
  auto *s = current.store;
  if (!s) return nullptr;
  // Workers can outlive many stores, even at the same address. A lease is
  // valid only for its generation. No allocation, blocking or I/O here.
  thread_local uint64_t lease = 0;
  thread_local uint32_t cursor = 0, limit = 0;
  if (lease != s->generation || cursor == limit) {
    const auto base = s->next.fetch_add(Store::block, std::memory_order_relaxed);
    if (base >= s->events.size()) {
      s->dropped.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    lease = s->generation;
    cursor = static_cast<uint32_t>(base);
    limit = cursor + Store::block;
  }
  auto &e = s->events[cursor++];
  const auto t = timestamp();
  e = {t, t, a, b, c, name, cursor, current.call, current.job, kind};
  return &e;
}

void describe(const char *purpose, uint64_t id, uint64_t slot) noexcept {
  record(Kind::Info, purpose, id, slot);
}
Context job(const char *mode, uint32_t queue, uint32_t rank, uint64_t width) noexcept {
  auto *e = record(Kind::Job, mode, queue, rank, width);
  if (!e) return {};
  e->job = e->id;
  return {current.store, current.call, e->id};
}
Span::~Span() { if (event) event->end = timestamp(); }
Import::Import(const char *name, uint32_t fn, uint32_t pc) noexcept : Span(Kind::Import, name, fn, pc) {
  if (event) current.call = event->call = event->id;
}
Activity::Activity(Kind kind, const char *name, uint64_t a, uint64_t b, uint64_t c) noexcept
    : Span(kind, name, a, b, c), pushed(false) {
#ifdef HEFRA_ENABLE_CUPTI
  if (event && current.store->gpu) {
    pushed = gpu_push(event->id);
    if (!pushed) current.store->dropped.fetch_add(1, std::memory_order_relaxed);
  }
#endif
}
Activity::~Activity() {
#ifdef HEFRA_ENABLE_CUPTI
  if (pushed) gpu_pop();
#endif
}

Capture::Capture(bool cuda, uint32_t plan, uint64_t reserved_bytes,
                 const std::vector<int32_t> &ordinals) noexcept : saved_(current) {
  const char *path = std::getenv("HEFRA_TRACE_FILE");
  if (!path || !*path) return;
  const char *mode = std::getenv("HEFRA_TRACE_SERIES");
  const bool series = mode && !std::strcmp(mode, "1");
  bool claimed = false;
  try {
    uint64_t n = 0;
    if (!series) {
      static std::atomic<uint64_t> calls{0};
      static std::atomic<bool> selected{false};
      if (selected.load(std::memory_order_relaxed)) return;
      n = ++calls;
      if (n != option("HEFRA_TRACE_INVOKE", 1, UINT32_MAX) || selected.exchange(true)) return;
    }
    if (capturing.test_and_set(std::memory_order_acquire)) {
      std::fprintf(stderr, "hefra profile: capture not started: concurrent captures are unsupported\n");
      return;
    }
    claimed = true;
    auto s = std::make_unique<Store>();
    s->path = path;
    s->plan = plan;
    s->generation = ++generation;
    s->invocation = series ? ++series_calls : n;
    s->reserved = reserved_bytes;
    s->ordinals = ordinals;
    const auto cap = option("HEFRA_TRACE_EVENTS", 262144, 1u << 23);
    s->events.resize((cap + Store::block - 1) / Store::block * Store::block);
    if (series) {
      // Reserve a fresh path before starting CUPTI. The driver must leave it
      // in place until synchronous export finishes and the invoke returns.
      auto *file = std::fopen(s->path.c_str(), "wbx");
      if (!file || std::fclose(file)) {
        const int code = errno;
        throw std::system_error(code, std::generic_category(), "cannot create series trace " + s->path);
      }
    }
    const char *gpu = std::getenv("HEFRA_TRACE_GPU");
    if (gpu && !std::strcmp(gpu, "1")) {
      if (!cuda) s->gpu_error = "GPU trace requested for a CPU plan";
#ifdef HEFRA_ENABLE_CUPTI
      else s->gpu = gpu_start(s->gpu_error);
#else
      else s->gpu_error = "rebuild with HEFRA_ENABLE_CUPTI=ON for GPU activity";
#endif
      if (!s->gpu) std::fprintf(stderr, "hefra profile: host only: %s\n", s->gpu_error.c_str());
    }
    s->start = timestamp();
    data_ = std::move(s);
    current = {data_.get(), 0, 0};
  } catch (const std::exception &e) {
    if (claimed) capturing.clear(std::memory_order_release);
    std::fprintf(stderr, "hefra profile: capture not started: %s\n", e.what());
  }
}
void Capture::finish(uint32_t status, const Startup *startup, uint64_t begin, uint64_t end,
                     uint64_t download_ns) noexcept {
  if (!data_) return;
  current = saved_;
  auto s = std::move(data_);
  if (startup) {
    s->startup = *startup;
    s->start = begin;
    s->end = end;
    s->download_ns = download_ns;
  } else {
    s->end = timestamp();
  }
  s->status = status;
  try {
#ifdef HEFRA_ENABLE_CUPTI
    if (s->gpu && !gpu_stop(s->activities, s->gpu_dropped, s->gpu_error))
      std::fprintf(stderr, "hefra profile: GPU capture incomplete: %s\n", s->gpu_error.c_str());
#endif
    resolve(*s);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "hefra profile: export failed: %s\n", e.what());
  }
  capturing.clear(std::memory_order_release);
}
Capture::~Capture() { finish(UINT32_MAX); }

} // namespace hefra::rt::profile
