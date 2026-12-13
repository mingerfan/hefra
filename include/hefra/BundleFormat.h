#ifndef HEFRA_BUNDLE_FORMAT_H
#define HEFRA_BUNDLE_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// On disk, the magic is the first four bytes, with no NUL terminator.
#define HEFRA_BUNDLE_MAGIC "HFR0"
#define HEFRA_BUNDLE_MAJOR_VERSION 1u
#define HEFRA_BUNDLE_MINOR_VERSION 0u

typedef enum HefraTocKind {
  HEFRA_TOC_PLAN_INDEX = 1,
  HEFRA_TOC_PLAN_META = 2,
  HEFRA_TOC_VM_CODE = 3,
  HEFRA_TOC_IMPORTS = 4,
  HEFRA_TOC_RODATA = 5,
  HEFRA_TOC_EXEC_META = 6,
  HEFRA_TOC_CPU_ELF = 7,
  HEFRA_TOC_CUDA_CUBIN = 8,
  HEFRA_TOC_PARAM_INDEX = 9,
  HEFRA_TOC_HOST_ELF = 10, // synchronous host exports, never a Dispatch executable
} HefraTocKind;

// Bits in canonical metadata's feature_bits, not the header/TOC flags.
#define HEFRA_FEATURE_ROUTE_B_DUAL_PRIME (UINT64_C(1) << 0)
#define HEFRA_FEATURE_RATIONAL_RESCALE (UINT64_C(1) << 1)
#define HEFRA_FEATURE_OPAQUE_CALL_RESEARCH (UINT64_C(1) << 2)

// All integer fields on disk are little-endian. Offsets are relative to byte 0.
typedef struct HefraBundleHeader {
  char magic[4];
  uint16_t major_version;
  uint16_t minor_version;
  uint64_t file_bytes;
  uint64_t toc_offset;
  uint32_t toc_count;
  uint32_t flags;
  uint8_t toc_sha256[32];
} HefraBundleHeader;

typedef struct HefraTocEntry {
  uint32_t kind; // HefraTocKind
  uint32_t id;
  uint64_t offset;
  uint64_t length;
  uint32_t alignment;
  uint32_t flags;
  uint8_t content_sha256[32];
} HefraTocEntry;

#ifdef __cplusplus
} // extern "C"
#define HEFRA_BUNDLE_ASSERT static_assert
#else
#define HEFRA_BUNDLE_ASSERT _Static_assert
#endif

#define HEFRA_BUNDLE_FIELD(type, field, offset) \
  HEFRA_BUNDLE_ASSERT(offsetof(type, field) == (offset), #type "." #field)

HEFRA_BUNDLE_ASSERT(sizeof(HefraBundleHeader) == 64, "bundle header size");
HEFRA_BUNDLE_FIELD(HefraBundleHeader, magic, 0);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, major_version, 4);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, minor_version, 6);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, file_bytes, 8);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, toc_offset, 16);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, toc_count, 24);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, flags, 28);
HEFRA_BUNDLE_FIELD(HefraBundleHeader, toc_sha256, 32);

HEFRA_BUNDLE_ASSERT(sizeof(HefraTocEntry) == 64, "TOC entry size");
HEFRA_BUNDLE_FIELD(HefraTocEntry, kind, 0);
HEFRA_BUNDLE_FIELD(HefraTocEntry, id, 4);
HEFRA_BUNDLE_FIELD(HefraTocEntry, offset, 8);
HEFRA_BUNDLE_FIELD(HefraTocEntry, length, 16);
HEFRA_BUNDLE_FIELD(HefraTocEntry, alignment, 24);
HEFRA_BUNDLE_FIELD(HefraTocEntry, flags, 28);
HEFRA_BUNDLE_FIELD(HefraTocEntry, content_sha256, 32);

#undef HEFRA_BUNDLE_FIELD
#undef HEFRA_BUNDLE_ASSERT

#endif // HEFRA_BUNDLE_FORMAT_H
