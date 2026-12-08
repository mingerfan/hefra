"""Read-only external CUBIN/sidecar audits. No toolkit or driver required."""

from hashlib import sha256
import json
from struct import Struct, pack, pack_into

import pytest

from hefra.codegen.cuda_codegen import validate_extern_kernel, validate_extern_kernel_sidecar


U32, U64 = "canonical_u32_le", "canonical_u64_le"


def cubin_fixture(sm, elf_abi, entries=(("entry", 3),)):
    """Structural CUDA ELF with named packed parameter slots, never runnable SASS."""
    elf = Struct("<16sHHIQQQIHHHHHH")
    sh = Struct("<IIQQQQIIQQ")
    ph = pack("<II6Q", 1, 0, 0, 0, 0, 0, 0, 0)
    names = bytearray(b"\0.shstrtab\0.strtab\0.symtab\0")
    symnames, syms, exports = bytearray(b"\0"), bytearray(24), []
    for name, argc in entries:
        name = name.encode('ascii')
        text, info = b'.text.' + name, b'.nv.info.' + name
        names.extend(text + b'\0' + info + b'\0')
        idx = 4 + len(exports)
        syms.extend(pack('<IBBHQQ', len(symnames), 0x12, 0x10, idx, 0, 16))
        symnames.extend(name + b'\0')
        params = pack('<BBH', 3, 0x19, 8 * argc) + pack('<BBHIHH', 4, 0x0a, 8, 0, 0, 8 * argc)
        params += b''.join(pack('<BBHIHHI', 4, 0x17, 12, 0, i, i * 8, 8 << 18) for i in range(argc))
        exports.extend([(text, 1, 6, 3, 1, 0, bytes(16)), (info, 0x70000000, 0x40, 3, idx, 0, params)])
    code = bytearray(elf.size) + ph
    headers = [bytes(sh.size)]
    for name, kind, flags, link, info, entsize, payload in [
        (b".shstrtab", 3, 0, 0, 0, 0, names),
        (b".strtab", 3, 0, 0, 0, 0, symnames),
        (b".symtab", 2, 0, 2, 1, 24, syms),
        *exports,
    ]:
        headers.append(sh.pack(names.index(name), kind, flags, 0, len(code), len(payload), link, info, 1, entsize))
        code.extend(payload)
    ident = b"\x7fELF\x02\x01\x01" + (b"\x33\x07" if elf_abi == 7 else b"\x41\x08")
    flags = (sm << 16) | 0x500 | sm if elf_abi == 7 else 0x6000004 | (sm << 8)
    elf.pack_into(code, 0, ident, 2, 190, 1, 0, elf.size, len(code), flags, elf.size, len(ph), 1,
                  sh.size, len(headers), 1)
    return bytes(code) + b"".join(headers)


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


def test_sidecar_rejects_ambiguous_or_mutable_inputs():
    code = bytes(cubin_fixture(70, 7))
    with pytest.raises(ValueError, match='duplicate key'):
        validate_extern_kernel_sidecar(code, b'{"target_sm":70,"target_sm":80}', 80, U32)
    with pytest.raises(ValueError, match='immutable'):
        validate_extern_kernel_sidecar(bytearray(code), b'{}', 70, U32)
