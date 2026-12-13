"""Compile the frozen layouts without LLVM, CUDA or a runtime build."""

from pathlib import Path
import subprocess

import pytest


INCLUDE = Path(__file__).resolve().parents[1] / "include"

ABI_SOURCE = r'''
#include "hefra/DispatchABI.h"
#include "hefra/ExtFunc.h"
#include "hefra/BundleFormat.h"
#include <string.h>

#ifdef __cplusplus
#define ABI_ASSERT(expr) static_assert((expr), #expr)
#else
#define ABI_ASSERT(expr) _Static_assert((expr), #expr)
#endif

ABI_ASSERT(HEFRA_DISPATCH_ABI_VERSION == 1);
ABI_ASSERT(HEFRA_HOST_CALL_ABI_VERSION == 1 && HEFRA_BUFFER_CALL_ABI_VERSION == 2);
ABI_ASSERT(sizeof(HefraBufferCallContext) == 104 && offsetof(HefraBufferCallContext, base) == 0);
ABI_ASSERT(sizeof(*((HefraBufferCallContext*)0)->basis) == 8);
ABI_ASSERT(sizeof(HefraBufferShard) == 80 && offsetof(HefraBufferShard, limb_indices) == 48);
ABI_ASSERT(HEFRA_BINDING_RO == 0 && HEFRA_BINDING_RW == 1);
ABI_ASSERT(HEFRA_FORMAT_RAW_BYTES == 0 && HEFRA_FORMAT_CANONICAL_U32_LE == 1);
ABI_ASSERT(HEFRA_FORMAT_CANONICAL_U64_LE == 2 && HEFRA_FORMAT_I64_LE == 3);
ABI_ASSERT(HEFRA_FORMAT_F64_LE == 4 && HEFRA_FORMAT_F32_LE == 5);
ABI_ASSERT(sizeof(HefraCpuDispatchState) == 64 && offsetof(HefraCpuDispatchState, constants) == 56);
ABI_ASSERT(sizeof(HefraCpuWorkgroupState) == 40 && offsetof(HefraCpuWorkgroupState, local_scratch) == 24);
ABI_ASSERT(sizeof(HefraCpuKernelMeta) == 80 && offsetof(HefraCpuKernelMeta, binding_format) == 32);
ABI_ASSERT(sizeof(HefraCpuExportTable) == 32 && offsetof(HefraCpuExportTable, kernels) == 24);
ABI_ASSERT(sizeof(HefraCudaKernelMeta) == 88 && offsetof(HefraCudaKernelMeta, in_place_pairs) == 80);
ABI_ASSERT(offsetof(HefraCudaKernelMeta, target_sm) == 16);
ABI_ASSERT(offsetof(HefraCudaKernelMeta, fixed_block_dim) == 56);
ABI_ASSERT(sizeof(HefraStatus) == 260 && offsetof(HefraStatus, message) == 4);
ABI_ASSERT(sizeof(((HefraStatus*)0)->message) == 256);
ABI_ASSERT(sizeof(HefraHostBufferView) == 96 && offsetof(HefraHostBufferView, shape) == 32);
ABI_ASSERT(sizeof(HefraHostCallContext) == 56 && offsetof(HefraHostCallContext, alloc_host_view) == 48);
ABI_ASSERT(sizeof(HefraHostCallArgs) == 64 && offsetof(HefraHostCallArgs, ref_rets) == 48);
ABI_ASSERT(sizeof(HefraHostFnSignature) == 32 && offsetof(HefraHostFnSignature, ref_ret_types) == 24);
ABI_ASSERT(sizeof(HefraBundleHeader) == 64 && offsetof(HefraBundleHeader, toc_sha256) == 32);
ABI_ASSERT(sizeof(HefraTocEntry) == 64 && offsetof(HefraTocEntry, content_sha256) == 32);
ABI_ASSERT(HEFRA_BUNDLE_MAJOR_VERSION == 1 && HEFRA_BUNDLE_MINOR_VERSION == 0);
ABI_ASSERT(HEFRA_TOC_PLAN_INDEX == 1 && HEFRA_TOC_PLAN_META == 2 && HEFRA_TOC_VM_CODE == 3);
ABI_ASSERT(HEFRA_TOC_IMPORTS == 4 && HEFRA_TOC_RODATA == 5 && HEFRA_TOC_EXEC_META == 6);
ABI_ASSERT(HEFRA_TOC_CPU_ELF == 7 && HEFRA_TOC_CUDA_CUBIN == 8 && HEFRA_TOC_PARAM_INDEX == 9);
ABI_ASSERT(HEFRA_FEATURE_ROUTE_B_DUAL_PRIME == 1 && HEFRA_FEATURE_RATIONAL_RESCALE == 2);
ABI_ASSERT(HEFRA_FEATURE_OPAQUE_CALL_RESEARCH == 4);

int check_abi(void) {
  return strcmp(HEFRA_BUNDLE_MAGIC, "HFR0") ||
         strcmp(HEFRA_CPU_DSO_QUERY_SYMBOL, "hefra_cpu_executable_query_v1");
}
'''

CXX_SOURCE = r'''
#include "hefra/Hardware/HwQuery.h"

namespace {
const char* registration_error = nullptr;
bool use_bad_prefix = false;
int registrations = 0;

void host_fn(const HefraHostCallContext*, const HefraHostCallArgs*, void*, HefraStatus* status) {
  status->code = HEFRA_STATUS_OK;
}
} // namespace

// Stand-in for the process-wide registry, which is outside this slice.
extern "C" const char* hefra_register_host_fn(const char* name, HefraHostFn fn,
                                             const HefraHostFnSignature* signature,
                                             void*) noexcept {
  ++registrations;
  if (strcmp(name, "bench_test_foo") || fn != &host_fn ||
      signature->num_ref_args != 1 || signature->ref_arg_types[0] != HEFRA_REF_HOST_VIEW)
    return "bad registry arguments";
  return registration_error;
}

HEFRA_REGISTER_EXT_FUNCS(reg) {
  static const HefraRefTypeId inputs[] = {HEFRA_REF_HOST_VIEW};
  reg.add(use_bad_prefix ? "ext_wrong_foo" : "bench_test_foo", &host_fn,
          HefraHostFnSignature{0, 1, inputs, 0, 0, nullptr});
  // Ignoring add()'s return must not lose the first error or call the registry again.
  if (use_bad_prefix || registration_error)
    reg.add("bench_test_foo", &host_fn, HefraHostFnSignature{0, 1, inputs, 0, 0, nullptr});
}

extern "C" const char* register_test_ext_funcs() noexcept;

int main() {
  if (check_abi() || register_test_ext_funcs() || registrations != 1)
    return 1;
  use_bad_prefix = true;
  if (!register_test_ext_funcs() || registrations != 1)
    return 2;
  use_bad_prefix = false;
  registration_error = "name conflict";
  if (register_test_ext_funcs() != registration_error || registrations != 2)
    return 3;
  return 0;
}
'''


@pytest.mark.parametrize(
    ("compiler", "suffix", "flags", "main"),
    [
        ("gcc", ".c", ["-std=c11"], "int main(void) { return check_abi(); }\n"),
        ("g++", ".cpp", ["-std=c++17", "-fno-exceptions", "-fno-rtti",
                          "-DHEFRA_EXT_REGISTER_FUNCS_SYMBOL=register_test_ext_funcs",
                          '-DHEFRA_EXT_FUNC_PREFIX="bench_test_"'], CXX_SOURCE),
    ],
    ids=("c11", "cxx17"),
)
def test_abi_layout(tmp_path, compiler, suffix, flags, main):
    source = tmp_path / f"abi{suffix}"
    exe = tmp_path / "abi"
    source.write_text(ABI_SOURCE + main, encoding="utf-8")
    subprocess.run([compiler, *flags, "-Wall", "-Wextra", "-Werror", "-I", str(INCLUDE),
                    str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
