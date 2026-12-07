#ifndef HEFRA_RT_PARAM_STORE_H
#define HEFRA_RT_PARAM_STORE_H

#include "hefra_rt/hal.h"
#include <optional>

namespace hefra::rt {
struct HefraParamSpan {
  uint64_t src_byte_offset, dst_byte_offset, byte_length;
};

// Manifest of ONE immutable content object. Supplied by the trusted mount
// provider, independently of the requirements decoded from PARAM_INDEX. IDs
// are not filenames. ordered_prime_ids is the ordered basis at this level;
// digit_ids is also ordered, not a set. scale_bits is the bit pattern, never
// an approximate floating-point value (0 means absent). See bundle.h.
struct HefraParamDescriptor {
  std::string scope, content_id;
  uint64_t byte_length = 0;
  std::string context_id, keyset_id, encoder_convention, residue_format;
  std::optional<uint32_t> level;
  uint64_t scale_bits = 0;
  std::string slot_order, gadget, evk_direction;
  std::vector<uint32_t> ordered_prime_ids, digit_ids;
  // Raw content without a dtype is an untyped byte string. Optional dtype
  // (f64_le / f32_le) and shape specify compact row-major raw tensor data.
  std::string dtype;
  std::vector<uint64_t> shape;
};
struct HefraParamRequirement {
  HefraParamDescriptor descriptor;
  uint64_t slot_bytes = 0;
  std::vector<HefraParamSpan> spans;
};

// Also used by the wire codec. No payload is accessed by these checks.
HefraStatus check_param_requirement(const HefraParamRequirement &);

class HefraParamStore {
public:
  HefraParamStore();
  ~HefraParamStore();
  HefraParamStore(const HefraParamStore &) = delete;
  HefraParamStore &operator=(const HefraParamStore &) = delete;

  // Append-only catalog, scoped by (scope, content_id). Deployment resolves
  // trusted_path; the same read-only fd is held from mount through last DMA.
  // Publisher must never modify/truncate a mounted inode in place (publish
  // new versions by rename). No hashing, mmap faults or reads on mount.
  HefraStatus mount_file(const HefraParamDescriptor &, const char *trusted_path);
  // On success adopts exactly one owner lease. The caller guarantees the
  // range is readable and immutable (and CUDA page-locked if is_pinned)
  // through release_cb. On failure ownership is unchanged. release_cb must
  // be nonthrowing, nonblocking and must not call back into the store/HAL.
  HefraStatus mount_memory_entry(const HefraParamDescriptor &, const void *host_ptr, uint64_t bytes,
                                 bool is_pinned, void (*release_cb)(void *), void *owner);

  // Startup step 3: call for each selected binding, with that kernel's
  // actual binding_format. Re-checks size via the OPEN fd and all spans,
  // compares trusted descriptors field by field. Reads zero payload bytes.
  HefraStatus validate(const HefraParamRequirement &, HefraBindingFormat binding_format) const;
  uint64_t file_bytes_read() const noexcept; // pread bytes only; never counts stat calls
  uint64_t validation_bytes_read() const noexcept; // payload reads issued by mount/validate
  uint64_t h2d_bytes_submitted() const noexcept; // CUDA bytes, incremented at successful driver enqueue

  // Step 4: reserve once, before any loads, not a grow-on-demand pool. A CUDA
  // allocation_device reserves portable page-locked memory suitable for all
  // local devices. CPU-only sessions need no page locking. runtime owns the
  // target devices and must outlive calls on this store. In-flight records
  // retain the allocation independently; they never borrow the store.
  HefraStatus reserve_staging(HalRuntime &runtime, Device allocation_device, size_t chunks,
                              size_t chunk_bytes);

  // Copies to the compiler-provided typed transfer slot; never encodes or
  // allocates a device buffer. All spans are validated before the first read
  // or submission. On success signal covers every span. Submission can apply
  // backpressure waiting for an older staging chunk. On a transfer failure
  // drain/quarantine the session: earlier chunks may already be in flight.
  // Caller serializes destruction with member calls (not with DMA).
  HefraStatus async_load_spans(Device device, uint32_t copy_queue_idx, const HefraParamRequirement &,
                               const HefraFence &wait, Buffer dst_slot, HefraFence &signal);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace hefra::rt
#endif
