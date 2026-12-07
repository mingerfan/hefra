"""Stage 2 -> on-disk .hefra -> the C session ABI (no Python reference execution)."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from hefra.stage2.bundle_emit import (HalOp, HalProgram, Kind, Section, emit_native_runtime_bundle,
                                     encode_bundle, inspect_bundle, read_bundle)
from hefra.stage2.ir import CompileError, canonical_json
from hefra.stage2.pipeline import emit_bundle, run_bundle


RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("native-session")
    if "HEFRA_RUNTIME_LIB" in os.environ:
        lib = Path(os.environ["HEFRA_RUNTIME_LIB"]).resolve(strict=True)
    else:
        subprocess.run(["cmake", "-S", RUNTIME, "-B", tmp, "-DHEFRA_ENABLE_CUDA=OFF", "-DBUILD_TESTING=OFF"], check=True)
        subprocess.run(["cmake", "--build", tmp, "-j4"], check=True)
        lib = tmp / "libhefra_runtime.so"
    # Compile against the actual ABI declarations instead of duplicating a dozen
    # structs in ctypes. The client only supplies trusted deployment data; it
    # never serializes, patches, or interprets a bundle before session_open.
    exe = tmp / "client"
    subprocess.run(["c++", "-std=c++17", "-I", RUNTIME / "include", "-x", "c++", "-", "-x", "none",
                    lib, f"-Wl,-rpath,{lib.parent}", "-o", exe], input=CLIENT, text=True, check=True)
    return exe


def test_vm_only_needs_no_deployment(tmp_path, driver):
    hal = HalProgram((HalOp("arith.subi", ("x", "y"), ("out",), {}),), ("x", "y"), ("out",),
                     dict.fromkeys(("x", "y", "out"), "i64"))
    path = emit_bundle(tmp_path / "scalar.hefra", hal)
    sections = read_bundle(path)
    assert sections[Kind.IMPORTS].data == sections[Kind.RODATA].data == b""
    with pytest.raises(CompileError, match="hefra_session_invoke"):
        run_bundle(path)
    subprocess.run([driver, path, "scalar"], check=True)


def test_python_bundle_in_native_session(tmp_path, driver):
    view = "!hal.host_view"
    ops = (
        *(HalOp("arith.constant", (), (name,), {"value": value}) for name, value in (("zero", 0), ("slot", 2), ("n", 8))),
        HalOp("param.load", ("zero",), (), {}),
        HalOp("hal.read_i64", ("slot", "zero"), ("weight",), {}),
        HalOp("arith.addi", ("x", "weight"), ("sum",), {}),
        HalOp("ext_test_double", ("sum",), ("pattern",), {"host_import": True}),
        HalOp("hal.fill", ("zero", "zero", "n", "pattern"), (), {}),
        HalOp("hal.read_i64", ("zero", "zero"), ("filled",), {}),
        HalOp("hal.upload", ("zero", "n", "src"), (), {}),
        HalOp("hal.dispatch.6.0", ("filled",), (), {}),
        HalOp("hal.download_like", ("zero", "n", "src"), ("dst",), {}),
    )
    types = dict.fromkeys(("x", "zero", "slot", "n", "weight", "sum", "pattern", "filled"), "i64")
    hal = HalProgram(ops, ("x", "src"), ("filled", "dst"), types | {"src": view, "dst": view})
    payload = struct.pack("<qq", -99, 11)
    (tmp_path / "weight").write_bytes(payload)
    identity = dict(scope="raw", byte_length="16", content_id=sha256(payload).hexdigest())
    request = dict(identity, slot_bytes="8", spans=[dict(src_byte_offset="8", dst_byte_offset="0", byte_length="8")])
    path = emit_native_runtime_bundle(tmp_path / "main.hefra", hal, views=dict.fromkeys(("src", "dst"), ("i64", (2,))),
                                      param_entries=[request], arena_bytes=24, staging_chunk_bytes=8)
    report = inspect_bundle(path)
    assert report["plans"]["2"]["param_entries"] == [request]
    assert {s["kind"] for s in report["toc"]} == {"PLAN_INDEX", "PLAN_META", "VM_CODE", "IMPORTS", "RODATA",
                                                  "EXEC_META", "PARAM_INDEX"}
    # Publisher-approved digest and external catalog, independent of the file
    # subsequently presented to the session. Catalog describes the full source.
    (tmp_path / "digest").write_bytes(sha256(path.read_bytes()).digest())
    catalog = dict(identity, slot_bytes="16", spans=[dict(src_byte_offset="0", dst_byte_offset="0", byte_length="16")])
    manifest = canonical_json(dict(entries=[catalog], version=1, residue_format="canonical_u64_le", feature_bits="0"))
    (tmp_path / "catalog").write_bytes(encode_bundle([Section(Kind.PARAM_INDEX, 25, manifest)]))
    subprocess.run([driver, "main.hefra"], cwd=tmp_path, check=True)

    corrupt = bytearray(path.read_bytes())
    corrupt[64 + 4] ^= 1  # TOC record, leave digest unchanged
    (tmp_path / "toc.hefra").write_bytes(corrupt)
    sections = read_bundle(path)
    meta = sections[2]
    sections[2] = replace(meta, data=canonical_json(json.loads(meta.data) | {"feature_bits": str(1 << 61)}))
    (tmp_path / "feature.hefra").write_bytes(encode_bundle(sections.values()))  # both hashes valid
    with pytest.raises(CompileError, match="feature_bits"):
        inspect_bundle(tmp_path / "feature.hefra", allow_research=True)
    for file, status, message in (("toc.hefra", "5", "TOC hash"), ("feature.hefra", "6", "metadata feature")):
        subprocess.run([driver, file, status, message], cwd=tmp_path, check=True)


CLIENT = r'''
#include "hefra_rt/vm.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static std::vector<uint8_t> read_file(const char *name) {
  std::ifstream f(name, std::ios::binary);
  assert(f);
  return {std::istreambuf_iterator<char>(f), {}};
}
static void ok(HefraStatus s) {
  if (s.code) { std::fprintf(stderr, "%s\n", s.message); std::abort(); }
}
static void twice(const HefraHostCallContext *, const HefraHostCallArgs *a, void *, HefraStatus *out) {
  a->i64_rets[0] = 2 * a->i64_args[0];
  *out = {};
}
static int32_t add(const HefraCpuDispatchState *s, const HefraCpuWorkgroupState *) {
  int64_t word;
  std::memcpy(&word, s->binding_ptrs[0], 8);
  word += s->constants[0];
  std::memcpy(s->binding_ptrs[0], &word, 8);
  return 0;
}
int main(int argc, char **argv) {
  auto file = read_file(argv[1]);
  HefraSession *session = nullptr;
  if (argc == 3) {
    ok(hefra_session_open(file.data(), file.size(), nullptr, &session));
    int64_t xy[]{2, 19}, result = 0;
    HefraHostCallArgs args{xy, 2, nullptr, 0, &result, 1, nullptr, 0};
    ok(hefra_session_invoke(session, 0, &args));
    assert(result == -17);
    HefraSessionInspection info{};
    ok(hefra_session_inspect_full(session, &info));
    assert(info.stats.live_allocations == 0);
    ok(hefra_session_close(session));
    hefra_session_destroy(session);
    return 0;
  }
  HefraSessionOptions o{};
  o.abi_version = 1; o.struct_size = sizeof(o);
  if (argc == 4) {
    o.enabled_features = UINT64_MAX; // unknown features never become authorized
    auto s = hefra_session_open(file.data(), file.size(), &o, &session);
    assert(s.code == std::atoi(argv[2]) && std::strstr(s.message, argv[3]) && !session);
    return 0;
  }
  HefraHostFnSignature sig{1, 0, nullptr, 1, 0, nullptr};
  assert(!hefra_register_host_fn("ext_test_double", twice, &sig, nullptr));
  const char *allow[]{"param.load", "hal.read_i64", "ext_test_double", "hal.fill", "hal.upload",
                      "hal.dispatch.6.0", "hal.download_like"};
  uint8_t access = HEFRA_BINDING_RW, fmt = HEFRA_FORMAT_RAW_BYTES;
  uint32_t align = 8;
  HefraCpuKernelMeta k{"add", add, 1, 1, &access, &fmt, &align, {1,1,1}, 0, 0, 0, nullptr};
  HefraCpuExportTable table{1, sizeof(table), 123, 1, 0, &k};
  HefraSessionBinding binding{0, fmt, 8, 8, 8, 0, 0, 0};
  HefraSessionKernel launch{{1,1,1}, {1,1,1}, 0, 0, 1, 1, &binding};
  HefraSessionExecutable exe{6, 1, &launch, &table, nullptr};
  auto manifest = read_file("catalog"), digest = read_file("digest");
  assert(digest.size() == 32);
  HefraSessionMount mount{"weight", 0, HEFRA_FORMAT_RAW_BYTES};
  HefraPlanDeployment d{2, 1, &exe, 123, {}, manifest.data(), manifest.size(), 25, 1, &mount};
  o.bundle_sha256 = digest.data(); o.deployment_count = 1; o.deployments = &d;
  o.allow_count = std::size(allow); o.allowlist = allow;
  ok(hefra_session_open(file.data(), file.size(), &o, &session));
  HefraSessionInspection info{};
  ok(hefra_session_inspect_full(session, &info));
  assert(info.stats.plan_id == 2 && info.stats.candidates_tried == 1 && info.stats.arena_bytes == 24);
  assert(info.stats.slot_bytes == 8 && info.stats.staging_bytes == 8 && info.stats.live_allocations == 2);
  assert(info.validation_bytes_read == 0 && info.stats.file_bytes_read == 0);

  int64_t shape = 2, words[]{12, -9}, x = -3, filled = -1;
  HefraHostBufferView view{};
  auto *src = hefra_vm_alloc_host_view(HEFRA_DTYPE_I64, 1, &shape, &view);
  assert(src && view.byte_length == sizeof(words));
  std::memcpy(view.data, words, sizeof(words));
  HefraVmRef *dst = nullptr;
  HefraHostCallArgs args{&x, 1, &src, 1, &filled, 1, &dst, 1};
  ok(hefra_session_invoke(session, 0, &args));
  assert(filled == 16 && dst != src && hefra_vm_inspect_host_view(dst, &view));
  assert(view.byte_length == sizeof(words) && view.rank == 1 && view.shape[0] == 2 && view.dtype == HEFRA_DTYPE_I64);
  std::memcpy(words, view.data, sizeof(words));
  assert(words[0] == 28 && words[1] == -9);
  ok(hefra_session_inspect_full(session, &info));
  assert(info.stats.invocations_completed == 1 && info.stats.file_bytes_read == 8 && info.validation_bytes_read == 0);
  assert(info.stats.parameter_loads == 1 && info.stats.dispatch_submissions == 1 && info.stats.live_allocations == 2);
  hefra_vm_ref_release(src); hefra_vm_ref_release(dst);
  ok(hefra_session_close(session));
  // Closed sessions have no stats snapshot. HAL root buffers themselves are
  // tracked VM refs, so this also checks the two formerly live allocations.
  assert(hefra_vm_live_refs() == 0);
  hefra_session_destroy(session);
}
'''
