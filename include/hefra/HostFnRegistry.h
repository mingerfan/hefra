#pragma once

// Internal C API of the shared registry. Prefer the canonical callback ABI
// when installed together; the L0-only build needs just this minimal subset.
#if __has_include("hefra/ExtFunc.h")
#include "hefra/ExtFunc.h"
#else
#include <stdint.h>
struct HefraHostCallContext;
struct HefraHostCallArgs;
struct HefraStatus;
typedef uint32_t HefraRefTypeId;
typedef struct HefraHostFnSignature {
  uint32_t num_i64_args, num_ref_args;
  const HefraRefTypeId *ref_arg_types;
  uint32_t num_i64_rets, num_ref_rets;
  const HefraRefTypeId *ref_ret_types;
} HefraHostFnSignature;
typedef void (*HefraHostFn)(const struct HefraHostCallContext *,
                            const struct HefraHostCallArgs *, void *,
                            struct HefraStatus *);
#endif

#ifdef __cplusplus
extern "C" {
#define HEFRA_REG_NOEXCEPT noexcept
#else
#define HEFRA_REG_NOEXCEPT
#endif

#if defined(_WIN32)
#define HEFRA_REG_API __declspec(dllexport)
#else
#define HEFRA_REG_API __attribute__((visibility("default")))
#endif

// Copies name and signature. Native code and user_data must remain live.
// All functions return NULL on success, otherwise a static error message.
HEFRA_REG_API const char *hefra_register_host_fn(
    const char *name, HefraHostFn fn, const struct HefraHostFnSignature *signature,
    void *user_data) HEFRA_REG_NOEXCEPT;

HEFRA_REG_API const char *hefra_lookup_host_fn(
    const char *name, const struct HefraHostFnSignature *expected,
    HefraHostFn *fn, void **user_data) HEFRA_REG_NOEXCEPT;

#undef HEFRA_REG_API
#undef HEFRA_REG_NOEXCEPT
#ifdef __cplusplus
}
#endif
