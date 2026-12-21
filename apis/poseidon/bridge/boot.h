#pragma once
#include <hefra/ExtFunc.h>
#include <poseidon/gpu/gpu_bootstrap_profile.h>

// Trusted, in-process research API, not a portable key package or a C ABI.
// Move an already uploaded manual profile (no KeyGenerator) into the engine.
// The caller must use the matching Poseidon ABI and keep the upstream memory
// resource alive until final shutdown. This does not register or authorize it.
extern "C" {
void *ext_poseidon_adopt_manual(const poseidon::PoseidonContext &context,
                                poseidon::gpu::GpuBootstrapProfile &&profile, HefraStatus *status);
void ext_poseidon_destroy_manual(void *engine, HefraStatus *status);
void ext_poseidon_manual_boot(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *);
}
