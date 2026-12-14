#pragma once

#include "trace.h"
#include "cupti.h" // private adapter types only, no dependency on CUDA headers

#include <atomic>
#include <string>

namespace hefra::rt::profile {

struct Store {
  static constexpr uint32_t block = 256;
  uint32_t plan = 0, status = 0;
  uint64_t generation = 0, invocation = 0;
  uint64_t start = 0, end = 0, reserved = 0, gpu_dropped = 0;
  Startup startup;
  uint64_t download_ns = 0;
  bool gpu = false;
  std::string path, gpu_error;
  std::vector<int32_t> ordinals;
  std::vector<Event> events;
  std::vector<GpuRecord> activities;
  std::atomic<uint64_t> next{0};
  std::atomic<uint64_t> dropped{0};
};
void resolve(const Store &);

} // namespace hefra::rt::profile
