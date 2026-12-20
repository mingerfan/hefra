#pragma once

// Private, in-process ABI. Never serialize these structs (native padding and
// pointers). All v1 headers must have version 1 and *exactly* sizeof(T).
#include "mlir-c/IR.h"
#include <stdint.h>

#define HEFRA_COMPILER_ABI_VERSION 1u
#define HEFRA_COMPILER_MAX_BUFFERS (1u << 20)

typedef enum HefraCompilerStatus {
  HEFRA_COMPILER_OK = 0,
  HEFRA_COMPILER_UNSUPPORTED = 1,
  HEFRA_COMPILER_INVALID_ARGUMENT = 2,
  HEFRA_COMPILER_DIAGNOSTIC = 3,
  HEFRA_COMPILER_MEMORY_LIMIT = 4,
  HEFRA_COMPILER_INTERNAL_ERROR = 5
} HefraCompilerStatus;

typedef enum HefraCompilerCapability {
  HEFRA_COMPILER_CAP_STAGE1_ANALYZE = 1u << 0,
  HEFRA_COMPILER_CAP_STAGE1_PLAN = 1u << 1,
  HEFRA_COMPILER_CAP_STAGE1_GATE1B = 1u << 2,
  HEFRA_COMPILER_CAP_OFFLINE_ENCODE = 1u << 3,
  HEFRA_COMPILER_CAP_PHYSICAL_PLAN = 1u << 4,
  HEFRA_COMPILER_CAP_SUBPROGRAM = 1u << 5,
  HEFRA_COMPILER_CAP_MULTITHREAD = 1u << 6
} HefraCompilerCapability;

typedef enum HefraCompilerPhase {
  HEFRA_COMPILER_STAGE1_PLAN = 1,
  HEFRA_COMPILER_STAGE1_ANALYZE = 2,
  HEFRA_COMPILER_STAGE1_EXPAND = 3,
  HEFRA_COMPILER_STAGE1_DERIVE = 4,
  HEFRA_COMPILER_STAGE1_REPLAY = 5,
  HEFRA_COMPILER_OFFLINE_ENCODE = 6,
  HEFRA_COMPILER_SUBPROGRAM = 7,
  HEFRA_COMPILER_PHYSICAL_BEGIN = 8
} HefraCompilerPhase;

typedef enum HefraCompilerBufferKind {
  HEFRA_COMPILER_BYTES = 0,
  HEFRA_COMPILER_READ_FD = 1,
  HEFRA_COMPILER_WRITE_FD = 2
} HefraCompilerBufferKind;

// BYTES: immutable bytes (including output specifications), fd=-1, offset=0.
// FD: data=NULL, borrowed descriptor >=0; [offset,offset+size) fits int64.
// WRITE_FD is only for pre-authorized private offline outputs. Caller keeps
// ranges open and stable through return; callees never close borrowed fds.
typedef struct HefraCompilerBufferV1 {
  uint32_t abi_version, struct_size;
  uint32_t kind;
  int32_t fd;
  const void *data;
  uint64_t offset, size;
} HefraCompilerBufferV1;

typedef struct HefraCompilerLimitsV1 {
  uint32_t abi_version, struct_size;
  uint32_t jobs, io_depth;
  uint64_t memory_bytes;
} HefraCompilerLimitsV1;

// Borrowed for one synchronous call. No concurrent edits to module; it is
// read-only, non-null except for OFFLINE_ENCODE (where it must be null).
// Control and all memory spans are binary, length <= PTRDIFF_MAX, null only
// if empty. Phase-specific payload validation belongs to the selected track.
// The last output_count entries are offline outputs; all others are inputs.
typedef struct HefraCompilerRequestV1 {
  uint32_t abi_version, struct_size;
  uint32_t phase, flags; // flags must be zero in v1
  MlirModule module;
  MlirStringRef control;
  const HefraCompilerBufferV1 *buffers;
  uint32_t buffer_count, output_count;
  HefraCompilerLimitsV1 limits;
} HefraCompilerRequestV1;

// Initialize abi_version and struct_size before requesting a view. All spans
// are owned by the result and valid only until hefraCompilerReleaseV1.
// diagnostic is UTF-8; other spans are opaque bytes, empty if absent.
typedef struct HefraCompilerResultViewV1 {
  uint32_t abi_version, struct_size;
  uint32_t status;
  MlirStringRef diagnostic, report, module_bytecode, requests;
} HefraCompilerResultViewV1;

typedef struct HefraCompilerResultHandle HefraCompilerResultHandle;
typedef struct HefraPhysicalPlanHandle HefraPhysicalPlanHandle;
