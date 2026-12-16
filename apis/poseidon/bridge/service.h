#pragma once
#include <hefra/ExtFunc.h>

#ifdef __cplusplus
extern "C" {
#endif

// Service API, not a Hefra ABI extension. One approved profile per engine.
// Provide both the exact package bytes and an independently approved raw
// 32-byte SHA-256 for rotations or fused relinearization (separate engines),
// or NULL, 0, NULL for pointwise operations.
// Q and P contain the physical primes. Inputs are copied during creation.
void *ext_poseidon_create(int device_ordinal, uint32_t degree,
                          const uint32_t *q, uint32_t q_count,
                          const uint32_t *p, uint32_t p_count,
                          const uint8_t *package, size_t package_size,
                          const uint8_t *approved_sha256, HefraStatus *status);
// Peak live device bytes requested through this engine's Poseidon/RMM resource.
// This is not total VRAM usage, reserved pool capacity or Hefra's arena size.
uint64_t ext_poseidon_peak_bytes(void *engine);

// Only at service shutdown after all users and the runtime are gone:
// hefra_register_buffer_fn_v3 does not provide unregistration.
void ext_poseidon_destroy(void *engine, HefraStatus *status);

void ext_poseidon_add_pair(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *);
void ext_poseidon_multiply_plain_pair(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *);
void ext_poseidon_rotate(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *);
void ext_poseidon_relin_x2(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *);
void ext_poseidon_hoisted_batch(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *);

#ifdef __cplusplus
}
#endif
