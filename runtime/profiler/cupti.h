#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hefra::rt::profile {

enum class GpuKind { Api, Kernel, Copy };
struct GpuRecord {
  GpuKind kind;
  uint64_t start_ns, end_ns, token, bytes;
  uint32_t device, context, stream, correlation;
  std::string name;
};

// Capture serializes start through stop process-wide. Pair each successful
// push with a pop on the submitting thread. Stop only after all submissions
// and device work drain; a failed detach permanently disables GPU tracing.
bool gpu_start(std::string &error);
bool gpu_push(uint64_t token) noexcept;
void gpu_pop() noexcept;
bool gpu_stop(std::vector<GpuRecord> &out, uint64_t &dropped, std::string &error);

} // namespace hefra::rt::profile
