#ifndef HEFRA_HARDWARE_HW_QUERY_SNAPSHOT_H
#define HEFRA_HARDWARE_HW_QUERY_SNAPSHOT_H

#include "hefra/Hardware/HwQuery.h"
#include "llvm/ADT/StringRef.h"
#include <memory>

namespace hefra::hw {

// Decode the query-only projection produced by HwQuery.to_snapshot_json(). The
// result owns all data and may be shared by concurrent readers. Throws
// std::invalid_argument for malformed input; never opens a configuration file.
//
// v1 UTF-8 JSON: [1, devices, links, domains, linkCosts, collectiveCosts,
// kernelCosts]. All six tables are arrays of fixed-width rows:
//   [id, backend, execTargets, nodeId, profile, [bytes, units, queues, shared]]
//   [src, dst, transport, peerAccess, profileKey]
//   [id, orderedMembers, transport]
//   [profileKey, latencyBits, bandwidthBits]
//   [transport, op, latencyBits, bandwidthBits]
//   [profile, op, latencyBits, unitTimeBits]
// shared is null if absent. Numeric tokens are unsigned decimal integers;
// costs use IEEE binary64 bit patterns, avoiding locale or decimal rounding
// differences. Names and ordered lists retain their full UTF-8 contents.
class HwQuerySnapshot final : public HwQuery {
public:
  explicit HwQuerySnapshot(llvm::StringRef snapshot_json);
  ~HwQuerySnapshot() override;

  const std::vector<Device> &devices() const override;
  bool supports_exec_target(llvm::StringRef dev,
                            llvm::StringRef exec_target) const override;
  DeviceLimits device_limits(llvm::StringRef dev) const override;
  std::optional<LinkLegality>
  query_link(llvm::StringRef src_dev, llvm::StringRef dst_dev) const override;
  bool has_collective_domain(llvm::StringRef domain_id) const override;
  std::vector<std::string>
  domain_members(llvm::StringRef domain_id) const override;
  double estimate_move_us(llvm::StringRef src_dev, llvm::StringRef dst_dev,
                          std::uint64_t bytes) const override;
  double estimate_collective_us(llvm::StringRef domain_id, llvm::StringRef op,
                                std::uint64_t bytes) const override;
  double estimate_kernel_us(llvm::StringRef dev, llvm::StringRef op,
                            std::uint32_t limbs,
                            std::uint32_t logN) const override;

private:
  struct Impl;
  std::unique_ptr<const Impl> impl;
};

} // namespace hefra::hw
#endif
