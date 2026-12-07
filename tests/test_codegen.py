"""Offline Dispatch ABI tests. A CUDA compiler is optional; no GPU is required."""

from hashlib import sha256
import json
import shutil
from struct import Struct, pack, pack_into
import subprocess

import pytest

from hefra.codegen import PointwiseKernel
from hefra.codegen.cuda_codegen import compile_cuda, generate_cuda_source, validate_extern_kernel


U32, U64 = "canonical_u32_le", "canonical_u64_le"
N = 16


def fused(fmt):
    # CUDA dispatch contract fixture only; no second compiler IR.
    return PointwiseKernel('entry', 'ntt', ('p2', 'p0', 'p1'), fmt, 4,
                           (('poly_sub', (2, 3), 4), ('poly_madd', (0, 1, 4), 5)),
                           (5,), N, 2 * 3 * N, (2, 2, 2), (4, 2, 2), ((0, 4),))


@pytest.mark.parametrize("fmt", [U32, U64])
def test_cuda_source(fmt):
    kernel = fused(fmt)
    source = generate_cuda_source(kernel)
    pointers = [f"uint8_t* binding_{i}" for i in range(5)]
    scalars = [f"uint64_t const_{i}" for i in range(3)]
    assert f'extern "C" __global__ void entry({", ".join(pointers + scalars)})' in source
    assert "__restrict__" not in source
    type_name = "uint32_t" if fmt == U32 else "uint64_t"
    assert f"((const {type_name}*)binding_0)[i]" in source
    if fmt == U64:
        assert "__umul64hi(a, b)" in source and "if (carry || r >= m) r -= m;" in source
    else:
        assert "(uint64_t)a * b % m" in source and "__umul64hi" not in source


def cubin_fixture(sm, elf_abi):
    """Minimal structural CUDA ELF fixture, not runnable SASS. No toolkit needed."""
    elf = Struct("<16sHHIQQQIHHHHHH")
    sh = Struct("<IIQQQQIIQQ")
    ph = pack("<II6Q", 1, 0, 0, 0, 0, 0, 0, 0)
    names = b"\0.shstrtab\0.strtab\0.symtab\0.text.entry\0.nv.info.entry\0"
    syms = bytes(24) + pack("<IBBHQQ", 1, 0x12, 0x10, 4, 0, 16)
    args = b"".join(pack("<BBHIHHI", 4, 0x17, 12, 0, i, i * 8, 8 << 18) for i in range(3))
    code = bytearray(elf.size) + ph
    headers = [bytes(sh.size)]
    for name, kind, flags, link, info, entsize, payload in [
        (b".shstrtab", 3, 0, 0, 0, 0, names),
        (b".strtab", 3, 0, 0, 0, 0, b"\0entry\0"),
        (b".symtab", 2, 0, 2, 1, 24, syms),
        (b".text.entry", 1, 6, 3, 1, 0, bytes(16)),
        (b".nv.info.entry", 0x70000000, 0x40, 3, 4, 0, args),
    ]:
        headers.append(sh.pack(names.index(name), kind, flags, 0, len(code), len(payload), link, info, 1, entsize))
        code.extend(payload)
    ident = b"\x7fELF\x02\x01\x01" + (b"\x33\x07" if elf_abi == 7 else b"\x41\x08")
    flags = (sm << 16) | 0x500 | sm if elf_abi == 7 else 0x6000004 | (sm << 8)
    elf.pack_into(code, 0, ident, 2, 190, 1, 0, elf.size, len(code), flags, elf.size, len(ph), 1,
                  sh.size, len(headers), 1)
    return code + b"".join(headers)


@pytest.mark.parametrize("elf_abi", [7, 8])
def test_external_cubin_contract(tmp_path, elf_abi):
    cubin, sidecar = tmp_path / "test.cubin", tmp_path / "test.json"
    good = cubin_fixture(80, elf_abi)
    meta = dict(entry_name="entry", abi_version=1, target_sm=80, target_feature_flags=0,
                binding_count=2, constant_count=1, binding_access=["RO", "RW"], binding_format=[U64] * 2,
                binding_min_align=[256] * 2, binding_min_byte_length=[512] * 2, fixed_block_dim=[32, 1, 1],
                max_dynamic_shared_bytes=0, in_place_pairs=[[0, 1]], code_sha256=sha256(good).hexdigest())

    def validate(*, code=good, sm=80, fmt=U64, spans=None, **change):
        cubin.write_bytes(code)
        sidecar.write_text(json.dumps(meta | change))
        return validate_extern_kernel(cubin, sidecar, sm, fmt, binding_spans=spans)

    assert validate(spans=[(0x1000, 512), (0x1000, 512)])["entry_name"] == "entry"
    assert validate(spans=[(0x1000, 512), (0x1200, 512)])["target_sm"] == 80
    with pytest.raises(ValueError, match="target SM"):
        validate(sm=70)
    with pytest.raises(ValueError, match="ELF SM"):
        validate(sm=70, target_sm=70)  # Can't disguise an sm_80 binary by editing the sidecar.
    with pytest.raises(ValueError, match="binding_format"):
        validate(fmt=U32)
    with pytest.raises(ValueError, match="SHA-256"):
        validate(code_sha256="0" * 64)
    ptx = b".version 7.0\n.target sm_80\n"
    with pytest.raises(ValueError, match="ELF"):
        validate(code=ptx, code_sha256=sha256(ptx).hexdigest())
    host_object = bytearray(good)
    pack_into("<H", host_object, 18, 62)  # EM_X86_64
    with pytest.raises(ValueError, match="NVIDIA"):
        validate(code=host_object, code_sha256=sha256(host_object).hexdigest())
    with pytest.raises(ValueError, match="binding_min_align"):
        validate(binding_min_align=[256, 64])
    with pytest.raises(ValueError, match="in_place_pairs"):
        validate(in_place_pairs=[[1, 0]])
    with pytest.raises(ValueError, match="overlap"):
        validate(spans=[(0x1000, 512), (0x1100, 512)])
    with pytest.raises(ValueError, match="overlap"):
        validate(spans=[(0x1000, 512), (0x1000, 768)])
    with pytest.raises(ValueError, match="overlap"):
        validate(spans=[(0x1000, 512), (0x1000, 512)], in_place_pairs=[])
    with pytest.raises(ValueError, match="parameter count or layout"):
        validate(constant_count=2)
    with pytest.raises(ValueError, match="missing.*section"):
        validate(entry_name="missing")


@pytest.mark.parametrize("sm", [70, 80])
@pytest.mark.parametrize("fmt", [U32, U64])
def test_real_cuda_cubin_when_supported(tmp_path, fmt, sm):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not installed")
    arches = subprocess.check_output([nvcc, "--list-gpu-code"], text=True).split()
    if f"sm_{sm}" not in arches:
        pytest.skip(f"installed nvcc does not support sm_{sm}")
    kernel = fused(fmt)
    cubin, sidecar = compile_cuda(kernel, tmp_path, target_sm=sm, nvcc=nvcc)
    assert cubin.suffix == ".cubin" and cubin.read_bytes().startswith(b"\x7fELF")
    meta = validate_extern_kernel(cubin, sidecar, sm, fmt)
    assert meta["abi_version"] == 1 and meta["code_sha256"] == sha256(cubin.read_bytes()).hexdigest()
    assert meta["target_sm"] == sm and meta["binding_min_align"] == (256,) * 5
    assert meta["fixed_block_dim"] == kernel.block and meta["in_place_pairs"] == kernel.in_place_pairs
    assert not sidecar.stat().st_mode & 0o222
    assert compile_cuda(kernel, tmp_path, target_sm=sm, nvcc=nvcc) == (cubin, sidecar)


def test_standalone_ptxas_uses_locked_offline_tool(tmp_path):
    ptxas = shutil.which("ptxas")
    if ptxas is None:
        pytest.skip("ptxas not installed")
    kernel = PointwiseKernel("entry", "coeff", ("q0",), U64, 1, (("mod_reduce", (0,), 1),),
                             (1,), 2, 2, (1, 1, 1), (2, 1, 1))
    ptx = """.version 7.0
.target sm_80
.address_size 64
.visible .entry entry(.param .u64 src, .param .u64 dst, .param .u64 modulus) {
    .reg .u64 a, b, m, off, v;
    .reg .u32 tid;
    ld.param.u64 a, [src];
    ld.param.u64 b, [dst];
    ld.param.u64 m, [modulus];
    mov.u32 tid, %tid.x;
    mul.wide.u32 off, tid, 8;
    add.u64 a, a, off;
    add.u64 b, b, off;
    ld.global.u64 v, [a];
    rem.u64 v, v, m;
    st.global.u64 [b], v;
    ret;
}
"""
    options = dict(target_sm=80, ptx=ptx, ptxas=ptxas)
    with pytest.raises(ValueError, match="toolchain lock mismatch"):
        compile_cuda(kernel, tmp_path, toolchain_lock="wrong version", **options)
    lock = subprocess.check_output([ptxas, "--version"], text=True).strip()
    paths = compile_cuda(kernel, tmp_path, toolchain_lock=lock, **options)
    assert validate_extern_kernel(*paths, 80, U64)["constant_count"] == 1
