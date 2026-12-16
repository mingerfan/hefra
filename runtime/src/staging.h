// Internal Session policy. The compiler's slots and the on-wire Plan ring are
// independent of this optional host-side optimization.
#ifndef HEFRA_RT_SRC_STAGING_H
#define HEFRA_RT_SRC_STAGING_H

#include "hefra_rt/param_store.h"
#include <map>

namespace hefra::rt::staging {
using PinnedMounts = std::map<uint32_t, const HefraPinnedMount *>;

// Requirements have already passed check_param_requirement. Charge transfers,
// not slots or source files. Cache the unranked sum so register reuse and
// repeated loads cannot multiply the cost of scanning a long span table.
class FileTraffic {
  const std::vector<HefraParamRequirement> &params_;
  const PinnedMounts &pinned_;
  size_t ranks_;
  std::vector<uint64_t> sizes_;
  uint64_t total_ = 0;

public:
  FileTraffic(const std::vector<HefraParamRequirement> &params, const PinnedMounts &pinned, size_t ranks)
      : params_(params), pinned_(pinned), ranks_(ranks), sizes_(params.size()) {}
  bool load(uint64_t rank, uint64_t mount) {
    if (rank >= ranks_ || mount >= params_.size()) return false;
    if (pinned_.count(uint32_t(mount))) return true;
    const auto &p = params_[mount];
    uint64_t n;
    if (p.rank_spans.empty()) {
      auto &size = sizes_[mount];
      if (!size) for (const auto &span : p.spans) size += span.byte_length;
      n = size; // disjoint destination intervals, bounded by slot_bytes
    } else {
      if (rank >= p.rank_spans.size() || p.rank_spans[rank].empty()) return false;
      const auto &last = p.rank_spans[rank].back(); // compact prefix on this rank
      n = last.dst_byte_offset + last.byte_length;
    }
    if (n > UINT64_MAX - total_) return false;
    total_ += n;
    return true;
  }
  uint64_t bytes() const { return total_; }
};

// Bounded, per-Session heuristic, not a property of the model or a wire ABI.
// Require enough work to turn the ring over at least four times on average.
// Only OOM may retry a smaller allocation; a genuine driver error is fatal.
// An empty result leaves the caller to reserve the original shared Plan ring.
template <class Reserve>
HefraStatus try_parallel(uint64_t file_bytes, uint32_t ranks, uint64_t plan_bytes,
                         Reserve reserve, HefraStagingOptions &selected) {
  constexpr uint64_t MiB = 1ull << 20;
  selected = {};
  if (ranks < 2 || file_bytes < 128 * MiB) return status();
  for (uint32_t depth : {32u, 4u}) {
    const HefraStagingOptions candidate{2 * MiB, depth, 4};
    const uint64_t capacity = candidate.chunk_bytes * depth * ranks;
    if (capacity > 512 * MiB || capacity < plan_bytes || file_bytes < 4 * capacity ||
        (depth == 32 && file_bytes < 2048 * MiB))
      continue;
    const auto result = reserve(candidate);
    if (result.code == HEFRA_STATUS_OUT_OF_MEMORY) continue;
    if (!result.code) selected = candidate;
    return result;
  }
  return status();
}
} // namespace hefra::rt::staging
#endif
