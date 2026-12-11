"""Code slots: where Arthas may write code, the skeleton it starts from, and which list is in force.

hefra publishes its own slot list (``hefra.slots``, schema ``hefra-slots/1``) on
the P4 branch; when it is importable the server forwards it. Otherwise the
server falls back to ``SLOTS_V0`` below, written by hand from hefra f588497
(design doc section 6.3), which covers the four slots that hefra already had.

Templates are deliberately small, correct and boring: P3 tests the pipeline
(open -> write -> build -> verify -> compile -> measure), not kernel design.
"""
from __future__ import annotations

import json
import re

SCHEMA_V0 = "hefra-slots/0"
NAME = re.compile(r"[a-z][a-z0-9_]{0,40}")

SLOTS_V0 = (
    dict(id="mlir_pass.stage1_fhe", kind="mlir_pass", status="available", ir="fhe",
         writable=["arthas/<name>/*.cpp", "arthas/<name>/*.h", "arthas/<name>/hefra_ext.py"],
         hook="compile_stage1(extra_passes=...)", naming="arthas-<name>-*",
         gates=["source_hygiene", "nm_isolation", "pass_prefix", "gate_1a", "gate_1b"]),
    dict(id="cuda_kernel.device_only", kind="cuda_kernel", status="available",
         writable=["arthas/<name>/*.cu", "arthas/<name>/*.meta.json"], abi="cuda-sidecar/1",
         targets=["sm70", "sm80"], gates=["sidecar_schema", "cubin_audit"]),
    dict(id="external_kernel.custom_call", kind="external_kernel", status="research", requires=["allow_research"],
         limits=["cuda: one ciphertext in, same-type ciphertext out", "single queue", "no slab packing"],
         gates=["contract_sha256", "image_audit"]),
    dict(id="host_function", kind="host_function", status="available", naming="arthas_<name>_*"),
    dict(id="rns_override", kind="kernel_override", status="proposed"),
)

#: slot kind -> how ``build`` treats it
CUDA_KINDS = ("cuda_kernel", "external_kernel", "kernel_override")
CPP_KINDS = ("mlir_pass", "host_function")


def catalogue(revision: str | None = None) -> dict:
    """hefra's published list if this checkout has one, else the hand-written v0."""
    try:
        from hefra import slots as published
    except ImportError:
        published = None
    if published is not None:
        out = published.manifest(revision)
        try:
            missing = published.check_hooks()
        except Exception as exc:  # no native build: hooks cannot be imported here
            missing = [f"unchecked: {type(exc).__name__}: {exc}"]
        out["source"] = "hefra.slots"
        out["missing_hooks"] = missing
        return out
    return {"schema": SCHEMA_V0, "hefra_commit": revision, "source": "plan_server (hand-written v0)",
            "slots": [dict(s) for s in SLOTS_V0]}


def find(slot_id: str, revision: str | None = None) -> dict | None:
    return next((s for s in catalogue(revision)["slots"] if s["id"] == slot_id), None)


# --------------------------------------------------------------------------- templates

_DOUBLE_CU = """// Template for external_kernel.custom_call: the contract arthas.double@1 (y = 2x).
// Layout: [component][limb][coefficient], canonical u64 residues, limb r uses
// modulus arthas_primes[r] (the build writes arthas_primes.cuh for the workload's
// prime catalogue; call sites use prefix bases). Binding 0 RO, binding 1 RW.
#include <stdint.h>
#include "arthas_primes.cuh"

extern "C" __global__ void __launch_bounds__(256) {entry}(
    const uint64_t *in, uint64_t *out, uint64_t n, uint64_t rows) {{
  uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = 2 * rows * n;  // two ciphertext components
  if (i >= total) return;
  uint64_t q = arthas_primes[(i / n) % rows];
  uint64_t x = in[i];
  uint64_t y = x + x;             // x < q < 2^60: no overflow
  out[i] = y >= q ? y - q : y;
}}
"""

_POLY_ADD_CU = """// Template for kernel_override.rns: an ABI-identical replacement of
// hefra_poly_add_u64 (runtime/cuda/rns_dispatch_kernels.cu). Bindings:
// a (RO u64), b (RO u64), mods (RO raw: one 32-byte record per limb, q first),
// out (RW u64); one constant n (coefficients per limb). Grid (ceil(n/256), limbs).
// Inputs may be any u64 < 2^64 in the built-in; it reduces them first.
#include <stdint.h>

namespace {{
struct Mod {{ uint64_t q, neg_inv, r2, inv_n; }};
__device__ __forceinline__ uint64_t canonical(uint64_t x, uint64_t q) {{ return x >= q ? x % q : x; }}
}}  // namespace

extern "C" __global__ void __launch_bounds__(256) {entry}(
    const void *a, const void *b, const void *mods, void *out, uint64_t n) {{
  uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  uint64_t k = uint64_t(blockIdx.y) * n + j;
  uint64_t q = static_cast<const Mod *>(mods)[blockIdx.y].q;
  uint64_t x = canonical(static_cast<const uint64_t *>(a)[k], q);
  uint64_t y = canonical(static_cast<const uint64_t *>(b)[k], q);
  uint64_t s = x + y;
  static_cast<uint64_t *>(out)[k] = s >= q ? s - q : s;
}}
"""

_PASS_CPP = """// Template for mlir_pass.stage2_flow: a pass that leaves the program unchanged
// and marks the module, so a compile can prove the slot pass ran.
#include "hefra/Extension.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace {{
class MarkPass final : public mlir::PassWrapper<MarkPass, mlir::OperationPass<mlir::ModuleOp>> {{
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkPass)
  llvm::StringRef getArgument() const override {{ return "{pass_name}"; }}
  llvm::StringRef getDescription() const override {{ return "Arthas slot {name}: mark the module"; }}
  void runOnOperation() override {{
    getOperation()->setAttr("arthas.{name}", mlir::UnitAttr::get(&getContext()));
  }}
}};
}}  // namespace

HEFRA_REGISTER_PASSES(registry) {{ registry.add<MarkPass>(); }}
"""


def _sidecar(source: str, entry: str, **kernel) -> str:
    return json.dumps({"schema_version": 1, "source": source, "kernels": [dict(entry_name=entry, **kernel)]},
                      indent=2) + "\n"


def template(slot: dict, name: str) -> dict:
    """{relative path: text} for a new workspace, plus ``slot.json`` describing how it binds."""
    kind, hyphen = slot["kind"], name.replace("_", "-")
    if kind in ("cuda_kernel", "external_kernel"):
        entry = f"arthas_{name}_double"
        return {
            "kernel.cu": _DOUBLE_CU.format(entry=entry),
            "kernel.meta.json": _sidecar("kernel.cu", entry, binding_count=2, constant_count=2,
                                         binding_access=["RO", "RW"],
                                         binding_format=["canonical_u64_le", "canonical_u64_le"],
                                         binding_min_align=[8, 8], fixed_block_dim=[256, 1, 1],
                                         max_dynamic_shared_bytes=0, in_place_pairs=[]),
            "slot.json": json.dumps({
                "source": "kernel.cu", "entry": entry,
                "semantic_id": "arthas.double@1",
                "launch": {"block": 256, "constants": ["n", "rows"], "grid": "ceil(2*rows*n/256)"},
                "primes_header": "arthas_primes.cuh",
            }, indent=2) + "\n",
        }
    if kind == "kernel_override":
        entry = f"arthas_{name}_poly_add_u64"
        return {
            "kernel.cu": _POLY_ADD_CU.format(entry=entry),
            "kernel.meta.json": _sidecar("kernel.cu", entry, binding_count=4, constant_count=1,
                                         binding_access=["RO", "RO", "RO", "RW"],
                                         binding_format=["canonical_u64_le", "canonical_u64_le", "raw_bytes",
                                                         "canonical_u64_le"],
                                         binding_min_align=[8, 8, 8, 8], fixed_block_dim=[256, 1, 1],
                                         max_dynamic_shared_bytes=0, in_place_pairs=[[0, 3], [1, 3]]),
            "slot.json": json.dumps({"source": "kernel.cu", "entry": entry, "replaces": "hefra_poly_add_u64"},
                                    indent=2) + "\n",
        }
    if kind in CPP_KINDS:
        pass_name = f"arthas-{hyphen}-mark"
        files = {"Pass.cpp": _PASS_CPP.format(name=name, pass_name=pass_name),
                 "slot.json": json.dumps({"passes": [pass_name], "ir": slot.get("ir")}, indent=2) + "\n"}
        if kind == "host_function":
            files = {"slot.json": json.dumps({"host_functions": []}, indent=2) + "\n"}
        return files
    raise ValueError(f"no template for slot kind {kind!r}")
