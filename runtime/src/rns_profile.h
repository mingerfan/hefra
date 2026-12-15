#ifndef HEFRA_RT_RNS_PROFILE_H
#define HEFRA_RT_RNS_PROFILE_H
#include "hefra_rt/runtime.h"

namespace hefra::rt {
// Check the original u64 modulus, before any conversion to a residue word.
// Primality, uniqueness and degree constraints are context-specific.
constexpr bool fits_rns_profile(uint64_t q, uint32_t format) {
  return q > 2 && (q & 1) &&
         ((format == HEFRA_FORMAT_CANONICAL_U32_LE && q < (UINT64_C(1) << 32)) ||
          (format == HEFRA_FORMAT_CANONICAL_U64_LE && q < (UINT64_C(1) << 60)));
}
} // namespace hefra::rt
#endif
