#ifndef HEFRA_HARDWARE_HW_QUERY_CAPI_H
#define HEFRA_HARDWARE_HW_QUERY_CAPI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(HEFRA_HW_CAPI_EXPORTS)
#define HEFRA_HW_API __declspec(dllexport)
#elif defined(_WIN32)
#define HEFRA_HW_API __declspec(dllimport)
#else
#define HEFRA_HW_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

typedef struct HefraHwQuery HefraHwQuery;
typedef struct HefraHwString {
  const char *data;
  size_t size;
} HefraHwString;

/* Inputs are borrowed, length-delimited UTF-8; data must be non-null.
 * Except for the two release functions, return NULL on success, otherwise a
 * borrowed diagnostic valid until the next call on this thread. On failure an
 * out-parameter (if supplied) is zero/null. All queries are read-only. Do not
 * destroy a handle concurrently with its use. Both releases accept NULL. */
HEFRA_HW_API const char *
hefra_hw_query_create_from_json(HefraHwString snapshot_json,
                                HefraHwQuery **out);
HEFRA_HW_API void hefra_hw_query_destroy(HefraHwQuery *query);
HEFRA_HW_API void hefra_hw_query_free_string(char *json);

/* Structured results are owned, NUL-terminated UTF-8 JSON. Fields are named
 * as in the hw.py dataclasses; shared_mem_per_block is null when absent.
 * Free each successful result with hefra_hw_query_free_string. */
HEFRA_HW_API const char *hefra_hw_query_devices(const HefraHwQuery *,
                                                char **out);
HEFRA_HW_API const char *hefra_hw_query_device_limits(const HefraHwQuery *,
                                                      HefraHwString dev,
                                                      char **out);
HEFRA_HW_API const char *hefra_hw_query_query_link(const HefraHwQuery *,
                                                   HefraHwString src,
                                                   HefraHwString dst,
                                                   char **out);
HEFRA_HW_API const char *hefra_hw_query_domain_members(const HefraHwQuery *,
                                                       HefraHwString domain,
                                                       char **out);
HEFRA_HW_API const char *
hefra_hw_query_supports_exec_target(const HefraHwQuery *, HefraHwString dev,
                                    HefraHwString target, int *out);
HEFRA_HW_API const char *
hefra_hw_query_has_collective_domain(const HefraHwQuery *, HefraHwString domain,
                                     int *out);
HEFRA_HW_API const char *
hefra_hw_query_estimate_move_us(const HefraHwQuery *, HefraHwString src,
                                HefraHwString dst, uint64_t bytes, double *out);
HEFRA_HW_API const char *
hefra_hw_query_estimate_collective_us(const HefraHwQuery *,
                                      HefraHwString domain, HefraHwString op,
                                      uint64_t bytes, double *out);
HEFRA_HW_API const char *
hefra_hw_query_estimate_kernel_us(const HefraHwQuery *, HefraHwString dev,
                                  HefraHwString op, uint32_t limbs,
                                  uint32_t logN, double *out);

#ifdef __cplusplus
}
#endif
#undef HEFRA_HW_API
#endif
