#ifndef HEFRA_HARDWARE_HW_QUERY_H
#define HEFRA_HARDWARE_HW_QUERY_H

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llvm {
class StringRef;
}

namespace hefra::hw {

struct DeviceLimits {
  std::uint64_t memory_bytes;
  std::uint32_t compute_units;
  std::uint32_t queues;
  std::optional<std::uint32_t> shared_mem_per_block;
};

struct Device {
  std::string id;
  std::string backend;
  std::vector<std::string> exec_targets;
  std::uint32_t node_id;
  std::string profile;
  DeviceLimits limits;
};

struct LinkLegality {
  std::string src;
  std::string dst;
  std::string transport;
  bool peer_access;
  std::string profile_key;
};

// Compiler-side interface over a validated, immutable configuration snapshot.
// This is not a plugin ABI or a probe of the hardware on the current machine.
class HwQuery {
public:
  virtual ~HwQuery() = default;

  // Hard legality: exact target membership; no profile-derived capabilities.
  virtual bool supports_exec_target(llvm::StringRef dev,
                                    llvm::StringRef exec_target) const = 0;
  // Requires dev to be a known device.
  virtual DeviceLimits device_limits(llvm::StringRef dev) const = 0;
  // A missing directed link is nullopt, not an implicit staged route.
  virtual std::optional<LinkLegality> query_link(llvm::StringRef src_dev,
                                                 llvm::StringRef dst_dev) const = 0;
  virtual bool has_collective_domain(llvm::StringRef domain_id) const = 0;
  // Rank order as declared; empty for an unknown domain.
  virtual std::vector<std::string> domain_members(llvm::StringRef domain_id) const = 0;
  virtual const std::vector<Device>& devices() const = 0;

  // Soft costs in microseconds; uncalibrated operations return +infinity.
  virtual double estimate_move_us(llvm::StringRef src_dev, llvm::StringRef dst_dev,
                                  std::uint64_t bytes) const = 0;
  virtual double estimate_collective_us(llvm::StringRef domain_id,
                                        llvm::StringRef op, std::uint64_t bytes) const = 0;
  virtual double estimate_kernel_us(llvm::StringRef dev, llvm::StringRef op,
                                    std::uint32_t limbs, std::uint32_t logN) const = 0;
};

} // namespace hefra::hw

#endif // HEFRA_HARDWARE_HW_QUERY_H
