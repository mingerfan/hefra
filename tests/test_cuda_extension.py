"""M1-02: source, binary ABI and host dependency gates; opt-in real GPU session."""

import ctypes as ct
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys

import pytest

from hefra._build.check_extension import check_extension_sources
from hefra._build.dependencies import DependencyError, require_ready
from hefra._build.extensions import discover_extensions, load_extension
from hefra._native import ffi as rt
from hefra._native.cuda_image import audit_cuda_cubin, validate_cuda_sidecar

from _cuda_fixtures import cubin_fixture

ROOT = Path(__file__).resolve().parents[1]
EXT = "extensions/hefra_cuda_pointwise"
SOURCE = "PolyScaleAdd.cu"
ENTRY = "hefra_ext_poly_scale_add_u64"
META = ROOT / EXT / "PolyScaleAdd.meta.json"


@pytest.fixture(scope="module")
def wheel():
    spec = importlib.util.spec_from_file_location("build_wheel", ROOT / "scripts/build_wheel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discovery_and_source_hygiene():
    entry = load_extension(EXT)
    assert discover_extensions()[EXT] == entry
    assert entry["cuda_kernels"] == (SOURCE,)
    assert entry["has_cuda_kernels"] and not entry["has_native"]
    assert not entry["has_passes"] and not entry["registration_kinds"]
    assert not check_extension_sources(entry)
    doc = validate_cuda_sidecar(META, SOURCE)
    assert doc["kernels"] == [dict(entry_name=ENTRY, binding_count=3, constant_count=3,
                                  binding_access=["RO", "RO", "RW"], binding_format=["canonical_u64_le"] * 3,
                                  binding_min_align=[8] * 3, fixed_block_dim=[256, 1, 1],
                                  max_dynamic_shared_bytes=0, in_place_pairs=[])]


def test_sidecar_required_and_confined(tmp_path):
    root = tmp_path / "ext"
    root.mkdir()
    (root / SOURCE).write_text("// device only")
    entry = dict(id="fixture", root_dir=root, sources=(), cuda_kernels=(SOURCE,))
    path = root / META.name
    assert check_extension_sources(entry)
    path.symlink_to(META)
    assert any("outside" in msg for msg in check_extension_sources(entry))
    path.unlink()
    path.write_text(META.read_text().replace(SOURCE, "Other.cu"))
    assert any("source mismatch" in msg for msg in check_extension_sources(entry))
    path.write_bytes(META.read_bytes())
    assert not check_extension_sources(entry)  # no implicit HEFRA_REGISTER_PASSES for .cu
    (root / SOURCE).write_text('#include "../other/kernels.cuh"')
    assert check_extension_sources(entry)


@pytest.mark.parametrize("field,value", [
    ("binding_access", ["RO", "RO", "WO"]), ("binding_format", ["float64"] * 3),
    ("binding_format", ["canonical_u64_le"]), ("binding_min_align", [8, 7, 8]),
    ("constant_count", True), ("fixed_block_dim", [256, 0, 1]), ("fixed_block_dim", [1024, 2, 1]),
    ("max_dynamic_shared_bytes", -1), ("in_place_pairs", [[2, 0]]), ("in_place_pairs", [[0, 3]]),
    ("in_place_pairs", [[1, 2], [1, 2]]), ("entry_name", ""), ("extra", 0), ("binding_count", None),
])
def test_sidecar_kernel_schema(tmp_path, field, value):
    doc = json.loads(META.read_bytes())
    if value is None:
        del doc["kernels"][0][field]
    else:
        doc["kernels"][0][field] = value
    path = tmp_path / META.name
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        validate_cuda_sidecar(path)


def test_sidecar_document_schema(tmp_path):
    doc = json.loads(META.read_bytes())
    path = tmp_path / META.name
    for change in ({"schema_version": True}, {"source": "../" + SOURCE}, {"kernels": []},
                   {"kernels": doc["kernels"] * 2}, {"surplus": True}):
        path.write_text(json.dumps(doc | change))
        with pytest.raises(ValueError):
            validate_cuda_sidecar(path)
    path.write_text(META.read_text().replace('"schema_version": 1', '"schema_version": 2, "schema_version": 1'))
    with pytest.raises(ValueError, match="duplicate"):
        validate_cuda_sidecar(path)


def _image(*, abi=7, sm=80, machine=190, slots=6, size=8, offset=0, ordinal=0, symbol=ENTRY,
           symbol_type=0x12, defined_section=4, area=True, bank_bytes=48):
    """Structural ELF fixture, not executable SASS. Exercise the real section/link layouts."""
    eh = struct.Struct("<16sHHIQQQIHHHHHH")
    sh = struct.Struct("<IIQQQQIIQQ")
    image = bytearray(eh.size + 56)  # one empty program header
    headers = [bytes(sh.size)]
    labels = [".shstrtab", ".strtab", ".symtab", ".text." + ENTRY, ".nv.info." + ENTRY]
    strings = ("\0" + "\0".join(labels) + "\0").encode()
    symbols = bytes(24) + struct.pack("<IBBHQQ", 1, symbol_type, 0x10, defined_section, 0, 16)
    # Reverse ordinal order as nvcc does. Only slot 0 is mutated in negative fixtures.
    info = struct.pack("<BBHIHH", 4, 0x0a, 8, 0, 0, bank_bytes)
    if area:
        info += struct.pack("<BBH", 3, 0x19, 48)
    for i in reversed(range(slots)):
        info += struct.pack("<BBHIHHI", 4, 0x17, 12, 0, i or ordinal, i * 8 or offset, (8 if i else size) << 18)
    for label, (kind, flags, link, idx, entsize, data) in zip(labels, [
        (3, 0, 0, 0, 0, strings), (3, 0, 0, 0, 0, b"\0" + symbol.encode() + b"\0"),
        (2, 0, 2, 1, 24, symbols), (1, 6, 3, 0, 0, bytes(16)), (0x70000000, 0x40, 3, 4, 0, info),
    ], strict=True):
        headers.append(sh.pack(strings.index(label.encode()), kind, flags, 0, len(image), len(data), link, idx, 1, entsize))
        image.extend(data)
    ident = b"\x7fELF\x02\x01\x01" + (b"\x33\x07" if abi == 7 else b"\x41\x08")
    flags = (sm | 0x500 | 70 << 16) if abi == 7 else (0x06000004 | sm << 8)
    eh.pack_into(image, 0, ident, 2, machine, 1, 0, eh.size, len(image), flags,
                 eh.size, 56, 1, sh.size, len(headers), 1)
    return bytes(image) + b"".join(headers)


@pytest.mark.parametrize("abi", [7, 8])
def test_cubin_exact_sm_and_packed_slots(tmp_path, abi):
    path = tmp_path / (SOURCE + ".cubin")
    path.write_bytes(_image(abi=abi))
    assert not audit_cuda_cubin(path, "80", META)
    assert audit_cuda_cubin(path, 70, META)  # virtual SM is not the real SM
    assert audit_cuda_cubin(path, "80a", META)
    assert audit_cuda_cubin(path, 80)  # no silent partial audit without a sidecar
    shutil.copyfile(META, tmp_path / META.name)
    assert not audit_cuda_cubin(path, 80)


@pytest.mark.parametrize("abi", [7, 8])
@pytest.mark.parametrize("sm", [70, 80])
def test_multi_entry_cubin_contract(tmp_path, abi, sm):
    """Keep the shared Stage 2 fixture covered by the shipping-path auditor."""
    doc = json.loads(META.read_bytes())
    doc["kernels"].append(dict(doc["kernels"][0], entry_name="second", binding_count=1, constant_count=1,
                               binding_access=["RW"], binding_format=["canonical_u32_le"], binding_min_align=[4]))
    path, sidecar = tmp_path / (SOURCE + ".cubin"), tmp_path / META.name
    path.write_bytes(cubin_fixture(sm, abi, [(k["entry_name"], k["binding_count"] + k["constant_count"])
                                            for k in doc["kernels"]]))
    sidecar.write_text(json.dumps(doc))
    assert not audit_cuda_cubin(path, sm, sidecar)
    assert audit_cuda_cubin(path, 70 if sm == 80 else 80, sidecar)

    # Check every declared entry, not only the first kernel in the image.
    second = doc["kernels"][1]
    second["entry_name"] = "missing"
    sidecar.write_text(json.dumps(doc))
    assert any("missing" in error for error in audit_cuda_cubin(path, sm, sidecar))
    second.update(entry_name="second", constant_count=2)
    sidecar.write_text(json.dumps(doc))
    assert any("parameter" in error for error in audit_cuda_cubin(path, sm, sidecar))


def test_cubin_rejects_ptx_instead_of_aot_image(tmp_path):
    path = tmp_path / (SOURCE + ".cubin")
    path.write_bytes(b".version 7.0\n.target sm_80\n" + b" " * 128)
    assert audit_cuda_cubin(path, 80, META)


@pytest.mark.parametrize("changes", [dict(size=4), dict(offset=4), dict(slots=5), dict(ordinal=1),
                                     dict(area=False), dict(bank_bytes=40), dict(symbol="absent"),
                                     dict(symbol_type=2), dict(defined_section=0), dict(machine=62)])
def test_reject_cubin(tmp_path, changes):
    path = tmp_path / (SOURCE + ".cubin")
    path.write_bytes(_image(**changes))
    assert audit_cuda_cubin(path, 80, META)


@pytest.mark.parametrize("offset,patch", [(4, b"\x01"), (5, b"\x02"), (8, b"\x09"),
                                         (40, b"\xff" * 8), (56, b"\0\0"), (62, b"\xff\xff")])
def test_reject_invalid_elf(tmp_path, offset, patch):
    path = tmp_path / "image.cubin"
    data = bytearray(_image())
    data[offset:offset + len(patch)] = patch
    for blob in (data, data[:32], data[:-9]):
        path.write_bytes(blob)
        assert audit_cuda_cubin(path, 80, META)


def test_wheel_device_payloads(tmp_path, wheel):
    meta = dict(package="ext", name="hefra_cuda_pointwise", cuda_kernels={SOURCE: "0" * 64})
    manifest = {"extensions": {EXT: meta}}
    root = tmp_path / "hefra/ext/hefra_cuda_pointwise/_kernels/sm_80"
    root.mkdir(parents=True)
    cubin = root / (SOURCE + ".cubin")
    cubin.write_bytes(_image())
    assert wheel._audit_cuda_payloads(tmp_path, manifest, "80")  # orphan cubin
    shutil.copyfile(META, root / META.name)
    assert not wheel._audit_cuda_payloads(tmp_path, manifest, "80")
    assert wheel._audit_cuda_payloads(tmp_path, manifest, None)  # CPU: even valid payloads fail
    assert wheel._audit_cuda_payloads(tmp_path, manifest, "70")
    (root / META.name).write_text(META.read_text().replace(SOURCE, "other/" + SOURCE))
    assert wheel._audit_cuda_payloads(tmp_path, manifest, "80")  # source path, not just basename
    shutil.copyfile(META, root / META.name)
    cubin.write_bytes(_image(size=4))
    assert wheel._audit_cuda_payloads(tmp_path, manifest, "80")


@pytest.mark.parametrize("soname", ["libcuda.so.1", "libcudart.so.12", "libnvrtc.so.11.2",
                                    "libnccl.so.2", "libcublas.so.12", "libcublasLt.so.12"])
def test_host_elf_needed_even_without_so_suffix(tmp_path, wheel, monkeypatch, soname):
    # Mock readelf's dynamic table (unit test doesn't require a CUDA linker or native compiler).
    binary = tmp_path / "host-tool"
    binary.write_bytes(b"\x7fELF")
    monkeypatch.setattr(wheel.shutil, "which", lambda _: "readelf")

    def readelf(cmd, **kwargs):
        assert cmd == ["readelf", "-d", str(binary)] and kwargs["env"]["LC_ALL"] == "C"
        return subprocess.CompletedProcess(cmd, 0, f" (NEEDED) Shared library: [{soname}]", "")

    monkeypatch.setattr(wheel.subprocess, "run", readelf)
    errors, warnings = wheel._audit_linux_elf_binaries(tmp_path, check_manylinux_deps=False)
    assert any(soname in message and binary.name in message for message in errors)
    assert not warnings


@pytest.mark.skipif(not shutil.which("cmake") or not shutil.which("ninja"), reason="requires CMake and Ninja")
def test_profile_gate_and_incremental_build_audit(tmp_path):
    """Exercise the generated CMake rule with a fixture compiler; no LLVM/CUDA build."""
    from hefra._build import generate

    project, build = tmp_path / "project", tmp_path / "build"
    shutil.copytree(ROOT / EXT, project / EXT)
    # Only the checkout's audit scripts are used by this minimal consumer.
    for name in ("scripts", "python-core"):
        (project / name).symlink_to(ROOT / name, target_is_directory=True)
    selected = {EXT: load_extension(EXT, project)}
    gen = project / "generated"
    generate.generate_extensions(gen, selected)
    (gen / "bundle_manifest.json").write_text(generate.render_bundle_manifest({"dialects": {}, "passes": {}}, selected))
    (project / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.25)
project(extension_fixture NONE)
set(HEFRA_COMPONENT_OUTPUT_DIR "${PROJECT_SOURCE_DIR}/generated")
include("${HEFRA_COMPONENT_OUTPUT_DIR}/extensions.cmake")
add_custom_target(HefraPythonModules ALL)
if(hefra_extension_device_targets)
  add_dependencies(HefraPythonModules ${hefra_extension_device_targets})
endif()
''')
    compiler = tmp_path / "fixture-nvcc"
    compiler.write_text(f"#!{sys.executable}\n" + '''from pathlib import Path
import sys
args = sys.argv[1:]
assert all(f in args for f in ("--cubin", "-O3", "-arch=sm_80", "-MD"))
arg = lambda key: args[args.index(key)+1]
Path(arg("-o")).write_bytes(Path("image.fixture").read_bytes())
Path(arg("-MF")).write_text(arg("-MT") + ":\\n")
Path("invoked").touch()
''')
    compiler.chmod(0o755)
    (project / "image.fixture").write_bytes(_image())
    env = dict(os.environ, HEFRA_CUDA_ARCH="80")
    for profile in ("default", "aot-cuda"):
        subprocess.run(["cmake", "-G", "Ninja", "-S", project, "-B", build, f"-DHEFRA_PROFILE={profile}",
                        f"-DPython3_EXECUTABLE={sys.executable}", f"-DHEFRA_NVCC={compiler}"], env=env, check=True)
        subprocess.run(["cmake", "--build", build], env=env, check=True)
        dest = tmp_path / profile
        subprocess.run(["cmake", "--install", build, "--component", "HefraPythonModules", "--prefix", dest], check=True)
        assert (project / "invoked").exists() == (profile == "aot-cuda")
        cubins = list(dest.rglob("*.cubin"))
        if profile == "default":
            assert not cubins and not list(dest.rglob("*.meta.json"))
        else:
            installed, = cubins
            assert not audit_cuda_cubin(installed, 80)
    # A subsequent compile producing the wrong ABI must fail before publication.
    (project / "image.fixture").write_bytes(_image(size=4))
    (project / EXT / SOURCE).touch()
    failed = subprocess.run(["cmake", "--build", build], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert failed.returncode and "8-byte CUDA parameter slots" in failed.stdout, failed.stdout
    staged, = (build / "mlir-python").rglob("*.cubin")
    assert not audit_cuda_cubin(staged, 80)


@pytest.fixture(scope="module")
def aot_build():
    if os.environ.get("HEFRA_TEST_CUDA_EXT") != "1":
        pytest.skip("set HEFRA_TEST_CUDA_EXT=1 for the real offline build and CUDA session")
    if not shutil.which("nvcc"):
        pytest.skip("offline aot-cuda test needs nvcc")
    arch = os.environ.get("HEFRA_CUDA_ARCH")
    if not arch:
        if not shutil.which("nvidia-smi"):
            pytest.skip("no nvidia-smi: set HEFRA_CUDA_ARCH for an offline build without a GPU")
        probe = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                               capture_output=True, text=True)
        if probe.returncode or not probe.stdout.strip():
            pytest.skip("no GPU detected: set HEFRA_CUDA_ARCH for an offline build")
        arch = probe.stdout.splitlines()[0].strip().replace(".", "")
    # A fresh process is independent of any default-profile MLIR already loaded by pytest.
    try:
        require_ready(ROOT, "aot-cuda")
    except DependencyError:
        # Never initialize LLVM from this test. Skip on toolchain-only laptops;
        # on a real GPU host a missing profile is a setup failure, not a pass.
        _cuda_uuid(int(arch.removesuffix("a")))
        raise
    env = dict(os.environ, HEFRA_PROFILE="aot-cuda", HEFRA_CUDA_ARCH=arch)
    cmd = [sys.executable, "-c",
           f"from hefra._build.build import build_native; print(build_native(extensions={EXT!r}))"]
    build = Path(subprocess.check_output(cmd, cwd=ROOT, env=env, text=True).strip())
    return arch, build / "mlir-python/hefra"


def test_aot_build_and_host_deps(aot_build, wheel):
    sm, package = aot_build
    directory = package / f"ext/hefra_cuda_pointwise/_kernels/sm_{sm}"
    assert (directory / META.name).read_bytes() == META.read_bytes()
    assert not audit_cuda_cubin(directory / (SOURCE + ".cubin"), sm)
    for name in ("libHefraPythonCAPI.so", "libhefra_runtime.so"):
        assert (package / "_mlir/_mlir_libs" / name).is_file()
    assert not wheel._audit_host_tree(package)


# The Python package intentionally embeds a CPU-only runtime. Bind the same C
# ABI on the *standalone* CUDA runtime handle, never import MLIR for execution.
U8, U32, U64 = ct.c_uint8, ct.c_uint32, ct.c_uint64
P = ct.POINTER
Dims = U32 * 3
Pair = ct.c_uint16 * 2


class HefraCudaKernelMeta(ct.Structure):
    _fields_ = [("version", U32), ("size", U32), ("entry", ct.c_char_p), ("sm", U32), ("features", U32),
                ("bindings", U32), ("constants", U32), ("access", P(U8)), ("formats", P(U8)), ("align", P(U32)),
                ("block", Dims), ("shared", U32), ("npairs", U32), ("pairs", P(Pair))]


class SessionBinding(ct.Structure):
    _fields_ = [("resource", U32), ("format", U32), ("offset", U64), ("length", U64),
                ("min_bytes", U64), ("bytes_per_constant", U64), ("constant_index", U32), ("reserved", U32)]


class SessionKernel(ct.Structure):
    _fields_ = [("grid", Dims), ("block", Dims), ("shared", U32), ("queue", U32),
                ("constant_count", U32), ("binding_count", U32), ("bindings", P(SessionBinding))]


class HefraSessionExecutable(ct.Structure):
    _fields_ = [("meta_id", U32), ("count", U32), ("kernels", P(SessionKernel)),
                ("cpu_table", ct.c_void_p), ("cuda_meta", P(HefraCudaKernelMeta))]


class PlanDeployment(ct.Structure):
    _fields_ = [("plan", U32), ("count", U32), ("execs", P(HefraSessionExecutable)), ("cpu_hash", U64),
                ("uuid", U8 * 16), ("manifest", rt._Bytes), ("manifest_size", ct.c_size_t),
                ("manifest_id", U32), ("mount_count", U32), ("mounts", ct.c_void_p)]


def _cuda_uuid(sm):
    try:
        driver = ct.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"no CUDA driver: {exc}")
    count = ct.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or not count.value:
        pytest.skip("no visible CUDA device")
    for i in range(count.value):  # CUDA ordinal order, including CUDA_VISIBLE_DEVICES remapping
        dev, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        assert driver.cuDeviceGet(ct.byref(dev), i) == 0
        assert driver.cuDeviceGetAttribute(ct.byref(major), 75, dev) == 0
        assert driver.cuDeviceGetAttribute(ct.byref(minor), 76, dev) == 0
        if major.value * 10 + minor.value == sm:
            uuid = (U8 * 16)()
            assert driver.cuDeviceGetUuid_v2(uuid, dev) == 0
            return uuid
    pytest.skip(f"no visible sm_{sm} device for execution")


def _session_library(path):
    lib = ct.CDLL(str(path))
    # Explicit prototypes, particularly the 260-byte struct return from session calls.
    for symbol, result, args in (
        ("hefra_bundle_serialize", rt._Status, [P(rt._Section), U32, P(rt._Bytes), P(ct.c_size_t)]),
        ("hefra_bundle_free", None, [ct.c_void_p]),
        ("hefra_session_open", rt._Status, [rt._Bytes, ct.c_size_t, P(rt._Options), P(rt._Handle)]),
        ("hefra_session_invoke", rt._Status, [rt._Handle, U32, P(rt._Args)]),
        ("hefra_session_close", rt._Status, [rt._Handle]),
        ("hefra_session_inspect", rt._Status, [rt._Handle, P(rt.HefraSessionStats)]),
        ("hefra_session_destroy", None, [rt._Handle]),
        ("hefra_vm_alloc_host_view", rt._Handle, [U32, U32, P(rt._I64), P(rt._View)]),
        ("hefra_vm_ref_release", None, [rt._Handle]),
        ("hefra_vm_inspect_host_view", ct.c_int32, [rt._Handle, P(rt._View)]),
    ):
        fn = getattr(lib, symbol)
        fn.restype, fn.argtypes = result, args
    return lib


def _session_bundle(lib, cubin, sm, n, scale, q):
    """Tiny legacy export (a,b) -> download_like(dispatch(upload(a),upload(b)))."""
    allow = ("hal.upload", "hal.dispatch.6.0", "hal.download_like")
    imports = bytearray(b"HIM1\x03")
    view = struct.pack("<BBq", 2, 1, n)  # u64 vector
    for name, (ints, inputs, outputs) in zip(allow, [(2, 1, 0), (3, 0, 0), (2, 1, 1)], strict=True):
        refs = inputs + outputs
        imports.extend(bytes([len(name)]) + name.encode() + bytes([ints, inputs, 0, outputs]) + bytes([8] * refs) + view * refs)
    values = (0, n * 8, n * 16, n, scale, q)  # resource 0, byte offsets, constants
    body = b"".join(struct.pack("<BBq", 1, i, value) for i, value in enumerate(values))
    body += bytes([15, 0, 0, 0, 0,     # upload(0, 0; a)
                   15, 0, 0, 1, 1,     # upload(0, n*8; b)
                   15, 1, 3, 4, 5,     # dispatch(n, scale, q)
                   15, 2, 0, 2, 0, 2,  # download_like(0, n*16; a) -> r2
                   16, 2])             # return r2
    code = b"HVM1" + bytes([1, 255, 0, 0, 1, len(values), 3, 0, 2, 0, 1, 8, 8, 8, 8, 8, 8])
    code += struct.pack("<I", len(body)) + body
    common = dict(version=1, feature_bits="0", residue_format="canonical_u64_le")
    plan = dict(common, numerical_status="Unknown", exec_meta_ids=[6], vm_code_id=3, imports_id=4,
                resources=dict(arena_alignment=256, arena_bytes=str(3*n*8), workspace_bytes="0", device_kind="cuda",
                               queue_count=1, event_capacity=16, staging_chunks=0, staging_chunk_bytes="0", target_sm=sm))

    def wire(doc):
        return json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()

    sections = [(1, struct.pack("<I", 2)), (2, wire(plan)), (3, code), (4, bytes(imports)),
                (6, wire(dict(common, image_id=8))), (8, cubin)]
    records = (rt._Section * len(sections))(*(rt._Section(k, k, 64, rt._byte_ptr(blob), len(blob)) for k, blob in sections))
    data, size = rt._Bytes(), ct.c_size_t()
    rt._check(lib.hefra_bundle_serialize(records, len(records), ct.byref(data), ct.byref(size)), "serialize")
    try:
        return ct.string_at(data, size.value), allow
    finally:
        lib.hefra_bundle_free(data)


def test_gpu_session_bit_exact(aot_build, tmp_path):
    arch, package = aot_build
    sm = int(arch.removesuffix("a"))
    uuid = _cuda_uuid(sm)
    runtime = os.environ.get("HEFRA_RUNTIME_LIB")
    if not runtime:
        # Toolchain and hardware present: don't silently skip acceptance just
        # because no external library path was supplied. No LLVM build needed.
        build = tmp_path / "rt"
        subprocess.run(["cmake", "-S", ROOT / "runtime", "-B", build, "-G", "Ninja", "-DBUILD_TESTING=OFF",
                        "-DHEFRA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={sm}-real"], check=True)
        subprocess.run(["cmake", "--build", build, "--parallel", os.environ.get("HEFRA_JOBS", "4")], check=True)
        runtime = build / "libhefra_runtime.so"
    try:
        lib = _session_library(runtime)
    except OSError as exc:
        if "libcudart.so" in str(exc) or "libcuda.so" in str(exc):
            pytest.skip(f"standalone runtime cannot load CUDA: {exc}")
        raise  # explicit bad path or an incompatible Hefra runtime should fail
    directory = package / f"ext/hefra_cuda_pointwise/_kernels/sm_{arch}"
    cubin = directory / (SOURCE + ".cubin")
    assert not audit_cuda_cubin(cubin, arch)
    k, = validate_cuda_sidecar(directory / META.name, SOURCE)["kernels"]
    n, q = 4096, (1 << 60) - 93
    scale = q - 13  # deliberately overflows a 64-bit product for most lanes
    b, c = k["binding_count"], k["constant_count"]
    formats = (U8 * b)(*({"canonical_u64_le": 2}[f] for f in k["binding_format"]))
    block = Dims(*k["fixed_block_dim"])
    pairs = k["in_place_pairs"]
    native = HefraCudaKernelMeta(1, ct.sizeof(HefraCudaKernelMeta), k["entry_name"].encode(), sm, int(arch.endswith("a")),
                                 b, c, (U8*b)(*({"RO": 0, "RW": 1}[a] for a in k["binding_access"])), formats,
                                 (U32*b)(*k["binding_min_align"]), block, k["max_dynamic_shared_bytes"],
                                 len(pairs), (Pair * len(pairs))(*(Pair(*p) for p in pairs)) if pairs else None)
    bindings = (SessionBinding * b)(*(SessionBinding(0, formats[i], i*n*8, n*8, 0, 8, 0, 0) for i in range(b)))
    kernel = SessionKernel(Dims((n + block[0] - 1) // block[0], 1, 1), block, 0, 0, c, b, bindings)
    executable = HefraSessionExecutable(6, 1, ct.pointer(kernel), None, ct.pointer(native))
    deploy = PlanDeployment(2, 1, ct.pointer(executable), 0, uuid)
    bundle, allow = _session_bundle(lib, cubin.read_bytes(), sm, n, scale, q)
    options = rt._options(sha256(bundle).digest(), allow)
    options.deployment_count = 1
    options.deployments = ct.cast(ct.pointer(deploy), ct.c_void_p)
    rng = random.Random(0xA800)
    vectors = [[0, 1, q-1] + [rng.randrange(q) for _ in range(n-3)] for _ in range(2)]
    with rt._session(lib, bundle, options) as session:
        inputs, result = (rt._Handle * 2)(), (rt._Handle * 1)()
        try:
            for i, values in enumerate(vectors):
                view = rt._View()
                inputs[i] = lib.hefra_vm_alloc_host_view(2, 1, ct.byref(rt._I64(n)), ct.byref(view))
                assert inputs[i] and view.byte_length == n * 8 and view.is_writable
                ct.memmove(view.data, (U64*n)(*values), n * 8)
            args = rt._Args(ref_args=inputs, num_ref_args=2, ref_rets=result, num_ref_rets=1)
            rt._check(lib.hefra_session_invoke(session, 0, ct.byref(args)), "invoke")
            actual = rt._read_result(lib, result[0], 2, "Q", n)
            assert actual == [(a * scale + b) % q for a, b in zip(*vectors, strict=True)]
        finally:
            for ref in (*result, *inputs):
                if ref:
                    lib.hefra_vm_ref_release(ref)
        stats = rt.HefraSessionStats()
        rt._check(lib.hefra_session_close(session), "close")
        rt._check(lib.hefra_session_inspect(session, ct.byref(stats)), "inspect")
        assert stats.dispatch_submissions == stats.invocations_completed == 1
        assert stats.live_allocations == 0
