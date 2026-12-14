#include "cupti.h"

#include <cupti_activity.h>
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <unordered_map>
#include <utility>

namespace hefra::rt::profile {
namespace {

// Use the single-subscriber Activity API shared by CUDA 12 and 13. Keep the
// DSO loaded through process exit; do not link CUPTI into the runtime.
#define CUPTI_FUNCTIONS(X)                     \
  X(cuptiGetResultString)                      \
  X(cuptiGetCallbackName)                      \
  X(cuptiSubscribe)                            \
  X(cuptiActivityRegisterCallbacks)            \
  X(cuptiActivityRegisterTimestampCallback)    \
  X(cuptiActivitySetAttribute)                 \
  X(cuptiActivityEnable)                       \
  X(cuptiActivityPushExternalCorrelationId)    \
  X(cuptiActivityPopExternalCorrelationId)     \
  X(cuptiActivityFlushAll)                     \
  X(cuptiActivityGetNumDroppedRecords)         \
  X(cuptiActivityGetNextRecord)                \
  X(cuptiFinalize)

struct Api {
#define DECLARE(name) decltype(&::name) name = nullptr;
  CUPTI_FUNCTIONS(DECLARE)
#undef DECLARE
} api;

bool load(std::string &error) {
  static bool loaded = false;
  if (loaded) return true;
  const char *soname = CUDA_VERSION >= 13000 ? "libcupti.so.13" : "libcupti.so.12";
  void *lib = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
  if (!lib) lib = dlopen("libcupti.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    const char *reason = dlerror();
    error = std::string("could not load ") + soname + " or libcupti.so";
    if (reason) error += std::string(": ") + reason;
    return false;
  }
#define RESOLVE(name)                                                       \
  api.name = reinterpret_cast<decltype(api.name)>(dlsym(lib, #name));       \
  if (!api.name) {                                                          \
    error = "libcupti is missing " #name;                                   \
    dlclose(lib);                                                           \
    return false;                                                           \
  }
  CUPTI_FUNCTIONS(RESOLVE)
#undef RESOLVE
#undef CUPTI_FUNCTIONS
  loaded = true;
  return true;
}

bool check(CUptiResult result, const char *operation, std::string &error) {
  if (result == CUPTI_SUCCESS) return true;
  if (error.empty()) {
    const char *text = nullptr;
    api.cuptiGetResultString(result, &text);
    error = std::string(operation) + ": " + (text ? text : std::to_string(result));
  }
  return false;
}

constexpr auto external = CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0;
std::atomic<bool> active{false};
std::atomic<CUptiResult> correlation_error{CUPTI_SUCCESS};

// Bound raw trace memory. Reserve zeroed pages once; only the buffers actually
// used need physical backing. A completion publishes its byte count, not a
// per-record allocation or a lock on the submitting thread. Decode after drain.
constexpr size_t buffer_bytes = 1 << 20, buffer_count = 256;
// Only successful detach returns ownership. If it fails, callbacks may still
// run even at shutdown: keep the storage alive and never start another session.
uint8_t *pool = nullptr;
std::atomic<size_t> requested{0}, valid[buffer_count]{};

uint64_t CUPTIAPI timestamp() noexcept {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *limit) noexcept {
  const auto i = requested.fetch_add(1, std::memory_order_relaxed);
  *limit = 0;
  *size = i < buffer_count ? buffer_bytes : 0;
  *buffer = i < buffer_count ? pool + i * buffer_bytes : nullptr;
}

void CUPTIAPI complete(CUcontext, uint32_t, uint8_t *buffer, size_t, size_t bytes) noexcept {
  if (buffer && bytes) {
    const auto i = (buffer - pool) / buffer_bytes;
    valid[i].store(bytes, std::memory_order_release);
  }
}

const char *copy_name(uint8_t kind) {
  switch (kind) {
  case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "H2D";
  case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "D2H";
  case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "D2D";
  case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: return "H2H";
  case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: return "P2P";
  default: return "Memcpy";
  }
}

void decode(std::vector<GpuRecord> &out, uint64_t &dropped, std::string &error) {
  // Delivery order is not causal, even within one buffer. Collect all external
  // IDs first; the same token can have many API calls and GPU activities.
  std::unordered_map<uint32_t, uint64_t> tokens;
  std::vector<const CUpti_Activity *> activities;
  for (size_t i = 0; i < buffer_count; ++i) {
    const auto size = valid[i].load(std::memory_order_acquire);
    if (!size) continue;
    auto *buffer = pool + i * buffer_bytes;
    CUpti_Activity *record = nullptr;
    for (;;) {
      auto result = api.cuptiActivityGetNextRecord(buffer, size, &record);
      if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
      if (!check(result, "cuptiActivityGetNextRecord", error)) {
        ++dropped; // a forced flush can return an incomplete record
        break;
      }
      if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        const auto &r = *reinterpret_cast<const CUpti_ActivityExternalCorrelation *>(record);
        if (r.externalKind == external && r.correlationId) tokens[r.correlationId] = r.externalId;
      } else if (record->kind != CUPTI_ACTIVITY_KIND_RUNTIME) {
        activities.push_back(record);
      }
    }
  }
  out.reserve(activities.size());
  for (auto *record : activities) {
    GpuRecord event{};
    uint32_t runtime_id = 0;
    // These CUDA 12.x record prefixes through name/correlationId are unchanged
    // in CUDA 13.x. CUPTI itself advances by the loaded library's record size.
    switch (record->kind) {
    case CUPTI_ACTIVITY_KIND_DRIVER: {
      const auto &r = *reinterpret_cast<const CUpti_ActivityAPI *>(record);
      const char *name = nullptr;
      api.cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, r.cbid, &name);
      event = {GpuKind::Api, r.start, r.end, 0, 0, UINT32_MAX, UINT32_MAX, UINT32_MAX,
               r.correlationId, name ? name : "Driver API #" + std::to_string(r.cbid)};
      break;
    }
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
      const auto &r = *reinterpret_cast<const CUpti_ActivityKernel9 *>(record);
      event = {GpuKind::Kernel, r.start, r.end, 0, 0, r.deviceId, r.contextId, r.streamId,
               r.correlationId, r.name ? r.name : "Kernel"};
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
      const auto &r = *reinterpret_cast<const CUpti_ActivityMemcpy5 *>(record);
      event = {GpuKind::Copy, r.start, r.end, 0, r.bytes, r.deviceId, r.contextId, r.streamId,
               r.correlationId, copy_name(r.copyKind)};
      runtime_id = r.runtimeCorrelationId;
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY2: {
      const auto &r = *reinterpret_cast<const CUpti_ActivityMemcpyPtoP4 *>(record);
      event = {GpuKind::Copy, r.start, r.end, 0, r.bytes, r.deviceId, r.contextId, r.streamId,
               r.correlationId, "P2P " + std::to_string(r.srcDeviceId) + "->" + std::to_string(r.dstDeviceId)};
      break;
    }
    default: continue;
    }
    if (!event.start_ns || event.end_ns < event.start_ns) {
      ++dropped;
      continue;
    }
    auto it = tokens.find(event.correlation);
    if (it == tokens.end() && runtime_id) it = tokens.find(runtime_id);
    if (it != tokens.end()) event.token = it->second;
    // The invalid-ID sentinels changed between toolkit releases.
#ifdef CUPTI_INVALID_CONTEXT_ID
    if (event.context == CUPTI_INVALID_CONTEXT_ID) event.context = UINT32_MAX;
#endif
#ifdef CUPTI_INVALID_STREAM_ID
    if (event.stream == CUPTI_INVALID_STREAM_ID) event.stream = UINT32_MAX;
#endif
    out.push_back(std::move(event));
  }
}

// Claim the single subscriber slot before changing CUPTI state. No callback
// domains are enabled; correlations and timestamps come from the Activity API.
void CUPTIAPI subscriber(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *) noexcept {}

// Cover partial startup and exceptions as well as the normal post-drain stop.
struct Detach {
  bool armed = true, flush = false;
  CUptiResult finalize() noexcept {
    armed = false;
    if (flush) api.cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    const auto result = api.cuptiFinalize();
    if (result == CUPTI_SUCCESS) {
      std::free(pool);
      pool = nullptr;
    }
    return result;
  }
  void finish(std::string &error) {
    std::string failure;
    if (!check(finalize(), "cuptiFinalize", failure)) {
      if (!error.empty()) error += "; ";
      error += failure + " (further GPU captures disabled)";
    }
  }
  ~Detach() {
    if (armed && finalize() != CUPTI_SUCCESS)
      std::fprintf(stderr, "hefra profile: cuptiFinalize failed; further GPU captures disabled\n");
  }
};

} // namespace

bool gpu_start(std::string &error) {
  error.clear();
  if (pool) {
    error = "previous CUPTI capture has not detached; GPU capture disabled";
    return false;
  }
  if (!load(error)) return false;
  std::unique_ptr<uint8_t, decltype(&std::free)> storage(
      static_cast<uint8_t *>(std::calloc(buffer_count, buffer_bytes)), std::free);
  if (!storage) {
    error = "could not allocate CUPTI activity buffers";
    return false;
  }
  CUpti_SubscriberHandle handle{};
  if (!check(api.cuptiSubscribe(&handle, subscriber, nullptr), "cuptiSubscribe", error)) return false;
  Detach cleanup;
  pool = storage.release();
  requested.store(0, std::memory_order_relaxed);
  for (auto &bytes : valid) bytes.store(0, std::memory_order_relaxed);
  correlation_error.store(CUPTI_SUCCESS, std::memory_order_relaxed);
  uint8_t zeroed = 1;
  size_t size = sizeof(zeroed);
  // An optional optimization: CUPTI otherwise clears each buffer on request.
  api.cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_ZEROED_OUT_ACTIVITY_BUFFER, &size, &zeroed);
  if (!check(api.cuptiActivityRegisterCallbacks(request, complete), "cuptiActivityRegisterCallbacks", error)) {
    cleanup.finish(error);
    return false;
  }
  cleanup.flush = true;
  check(api.cuptiActivityRegisterTimestampCallback(timestamp), "cuptiActivityRegisterTimestampCallback", error);
  // Collect Runtime correlations for cudaMemcpyAsync etc., but only emit Driver
  // API intervals so nested calls aren't counted twice.
  for (auto kind : {CUPTI_ACTIVITY_KIND_DRIVER, CUPTI_ACTIVITY_KIND_RUNTIME,
                    CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                    CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMCPY2}) {
    if (!error.empty()) break;
    if (!check(api.cuptiActivityEnable(kind), "cuptiActivityEnable", error))
      error += " (kind " + std::to_string(kind) + ")";
  }
  if (!error.empty()) {
    cleanup.finish(error);
    return false;
  }
  cleanup.armed = false; // gpu_stop takes over after drain
  active.store(true, std::memory_order_release);
  return true;
}

bool gpu_push(uint64_t token) noexcept {
  if (!active.load(std::memory_order_acquire)) return false;
  auto result = api.cuptiActivityPushExternalCorrelationId(external, token);
  if (result != CUPTI_SUCCESS) correlation_error.store(result);
  return result == CUPTI_SUCCESS;
}

void gpu_pop() noexcept {
  if (!active.load(std::memory_order_acquire)) return;
  auto result = api.cuptiActivityPopExternalCorrelationId(external, nullptr);
  if (result != CUPTI_SUCCESS) correlation_error.store(result);
}

bool gpu_stop(std::vector<GpuRecord> &out, uint64_t &dropped, std::string &error) {
  error.clear();
  dropped = 0;
  out.clear();
  if (!active.exchange(false)) {
    error = "CUPTI capture is not active";
    return false;
  }
  Detach cleanup;
  check(api.cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "cuptiActivityFlushAll", error);
  size_t lost = 0;
  check(api.cuptiActivityGetNumDroppedRecords(nullptr, 0, &lost), "cuptiActivityGetNumDroppedRecords", error);
  dropped = lost;
  check(correlation_error.load(), "CUPTI external correlation", error);
  if (requested.load() > buffer_count && error.empty()) error = "CUPTI activity buffer limit reached";
  try {
    decode(out, dropped, error);
  } catch (const std::exception &e) {
    error = std::string("could not decode CUPTI activities: ") + e.what();
  }
  cleanup.finish(error);
  return error.empty();
}

} // namespace hefra::rt::profile
