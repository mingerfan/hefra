"""Read-only structural audit of externally supplied CUBINs and contracts.

The packer checks the binary structure and argument slots; access, residue
formats, lengths, and alias safety are declarations about the implementation,
not properties recoverable from SASS. Validate resolved spans before launch.
"""

from hashlib import sha256
import json
from math import prod
from pathlib import Path
from struct import Struct, unpack_from
from types import MappingProxyType

from . import ABI_VERSION, FORMAT_BITS, _dims, _entry_name, _pairs, _require, _uint, _validate_spans

_ALIGNMENT = 256
_BLOCK_LIMITS = (1024, 1024, 64)
_PARAM_LIMIT = 4096  # Portable kernel parameter budget, including pre-CUDA 12.1 drivers.
_FIELDS = {"entry_name", "abi_version", "code_sha256", "target_sm", "target_feature_flags",
           "binding_count", "constant_count", "binding_access", "binding_format", "binding_min_align",
           "binding_min_byte_length", "fixed_block_dim", "max_dynamic_shared_bytes", "in_place_pairs"}


def _sm(value):
    if value in ("sm_70", "sm_80"):
        value = int(value[3:])
    _require(type(value) is int and value in (70, 80), "expected exact CUDA SM sm_70 or sm_80")
    return value


def _per_binding(value, count):
    return tuple(value) if type(value) in (list, tuple) else (value,) * count


def _normalize_contract(meta, expected_sm, expected_formats):
    _require(type(meta) is dict and meta.keys() == _FIELDS, "invalid CUDA sidecar fields")
    _require(_uint(meta["abi_version"], ABI_VERSION, ABI_VERSION) and _entry_name(meta["entry_name"]),
             "invalid ABI version or entry_name")
    sm = _sm(meta["target_sm"])
    _require(sm == _sm(expected_sm), "sidecar target SM mismatch")
    _require(_uint(meta["target_feature_flags"], 0), "unsupported target feature flags")
    b, c = meta["binding_count"], meta["constant_count"]
    _require(_uint(b, _PARAM_LIMIT // 8, 1) and _uint(c, _PARAM_LIMIT // 8 - b),
             "invalid CUDA binding or constant count")
    access = meta["binding_access"]
    _require(type(access) is list and len(access) == b and all(a in ("RO", "RW") for a in access),
             "invalid binding_access")
    formats = _per_binding(meta["binding_format"], b)
    _require(len(formats) == b and all(type(f) is str and f in FORMAT_BITS for f in formats)
             and formats == _per_binding(expected_formats, b), "binding_format mismatch")
    alignment = _per_binding(meta["binding_min_align"], b)
    _require(len(alignment) == b and all(_uint(a, 2**32 - 1, _ALIGNMENT) and not a & (a - 1) for a in alignment),
             "invalid binding_min_align")
    lengths = _per_binding(meta["binding_min_byte_length"], b)
    _require(len(lengths) == b and all(_uint(n, 2**64 - 1) for n in lengths),
             "invalid binding_min_byte_length")
    block = meta["fixed_block_dim"]
    _require(type(block) is list and _dims(block, _BLOCK_LIMITS, variable=True) and prod(block) <= 1024
             and _uint(meta["max_dynamic_shared_bytes"], 96 * 1024 if sm == 70 else 163 * 1024),
             "invalid CUDA block or dynamic shared memory contract")
    _require(type(meta["in_place_pairs"]) is list, "invalid in_place_pairs")
    pairs = _pairs(meta["in_place_pairs"], access)
    return dict(meta, target_sm=sm, binding_access=tuple(access), binding_format=formats,
                binding_min_align=alignment, binding_min_byte_length=lengths, fixed_block_dim=tuple(block),
                in_place_pairs=pairs)


# ELF64 little endian layouts. Support the legacy CUDA e_flags encoding
# (ABI 7) and the new encoding (ABI 8), not host objects, fatbins or PTX.
_ELF = Struct("<16sHHIQQQIHHHHHH")
_SECTION = Struct("<IIQQQQIIQQ")
_SYMBOL = Struct("<IBBHQQ")


def _validate_cubin(data, sm, entry, argc):
    _require(len(data) >= _ELF.size and data.startswith(b"\x7fELF\x02\x01\x01"),
             "not a little-endian ELF64 CUBIN")
    ident, kind, machine, _, _, phoff, shoff, flags, ehsize, phsize, phnum, shsize, shnum, stridx = _ELF.unpack_from(data)
    os_abi = ident[7:9]
    _require(kind == 2 and machine == 190 and os_abi in (b"\x33\x07", b"\x41\x08"),
             "not an executable NVIDIA CUBIN (unsupported machine or CUDA ELF ABI)")
    actual_sm, feature_mask = (flags & 0xff, 0x800) if os_abi[1] == 7 else ((flags >> 8) & 0xff, 0x9)
    _require(actual_sm == sm, "CUBIN ELF SM mismatch")
    _require(not flags & feature_mask, "CUBIN ELF target feature mismatch")
    _require(ehsize == _ELF.size and phsize == 56 and phnum > 0 and ehsize <= phoff <= len(data) - phsize * phnum
             and shsize == _SECTION.size and 0 < stridx < shnum and ehsize <= shoff <= len(data) - shsize * shnum,
             "invalid CUBIN ELF tables")
    sections = [_SECTION.unpack_from(data, shoff + shsize * i) for i in range(shnum)]

    def contents(section):
        offset, size = section[4:6]
        _require(offset <= len(data) and size <= len(data) - offset, "truncated CUBIN section")
        return data[offset:offset + size]

    def name(strings, offset):
        end = strings.find(b"\0", offset)
        _require(end >= 0, "invalid CUBIN ELF string")
        return strings[offset:end]

    _require(sections[stridx][1] == 3, "invalid CUBIN section string table")
    strings = contents(sections[stridx])
    entry_bytes = entry.encode("ascii")

    def section(label, kind):
        matches = [i for i, s in enumerate(sections) if name(strings, s[0]) == label and s[1] == kind]
        _require(len(matches) == 1, f"missing or ambiguous CUBIN section {label.decode()}")
        return matches[0]

    textidx = section(b".text." + entry_bytes, 1)  # SHT_PROGBITS
    text = sections[textidx]
    _require((text[2] & 6) == 6 and text[5] >= 16 and text[5] % 16 == 0, "invalid CUBIN SASS section")
    contents(text)
    info = sections[section(b".nv.info." + entry_bytes, 0x70000000)]  # SHT_CUDA_INFO
    symidx = info[6]
    _require(symidx < shnum and sections[symidx][1] == 2 and info[7] == textidx, "invalid CUBIN kernel info links")
    symtab = sections[symidx]
    _require(symtab[9] == _SYMBOL.size and symtab[5] % _SYMBOL.size == 0
             and symtab[6] < shnum and sections[symtab[6]][1] == 3, "invalid CUBIN symbol table")
    symstrings = contents(sections[symtab[6]])
    _require(sum(1 for n, typ, other, idx, addr, size in _SYMBOL.iter_unpack(contents(symtab))
                 if typ == 0x12 and other & 0x10 and idx == textidx and 0 < size <= text[5]
                 and text[3] <= addr <= text[3] + text[5] - size and name(symstrings, n) == entry_bytes) == 1,
             "missing or ambiguous CUBIN entry symbol")

    # EIATTR_KPARAM_INFO gives ordinal, byte offset and packed size. The binary
    # only proves slot layout, not pointer-vs-integer meaning or buffer formats.
    info_bytes = contents(info)
    pos, params = 0, {}
    while pos < len(info_bytes):
        _require(pos + 4 <= len(info_bytes), "truncated CUBIN kernel attribute")
        form, attr, value = unpack_from("<BBH", info_bytes, pos)
        pos += 4
        _require(1 <= form <= 4, "invalid CUBIN kernel attribute format")
        size = value if form == 4 else 0
        _require(pos + size <= len(info_bytes), "truncated CUBIN kernel attribute payload")
        if attr == 0x17:
            _require(size == 12, "invalid CUBIN parameter record")
            _, ordinal, offset, packed = unpack_from("<IHHI", info_bytes, pos)
            _require(ordinal not in params, "duplicate CUBIN parameter ordinal")
            params[ordinal] = (offset, packed >> 18)
        pos += size
    _require(params == {i: (i * 8, 8) for i in range(argc)}, "CUBIN parameter count or layout mismatch")


def _unique_object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate key in CUDA sidecar")
    return result


def validate_extern_kernel(cubin_path, sidecar_path, expected_sm, expected_formats, *, binding_spans=None):
    """Return the immutable validated contract; reject mismatches with ValueError.

    ``expected_formats`` is the exact ordered physical format list (or one
    uniform format). If supplied, ``binding_spans`` contains resolved absolute
    (address, byte length) pairs from one launch for alignment/alias checking.
    """
    return validate_extern_kernel_sidecar(Path(cubin_path).read_bytes(), Path(sidecar_path).read_bytes(),
                                          expected_sm, expected_formats, binding_spans=binding_spans)


def validate_extern_kernel_sidecar(code, sidecar, expected_sm, expected_formats, *, binding_spans=None):
    """Validate immutable byte snapshots, e.g. the exact bytes a packer will publish."""
    _require(type(code) is type(sidecar) is bytes, "expected immutable CUBIN and sidecar bytes")
    meta = json.loads(sidecar, object_pairs_hook=_unique_object)
    contract = _normalize_contract(meta, expected_sm, expected_formats)
    _require(code.startswith(b"\x7fELF"), "not an ELF CUBIN")
    _require(sha256(code).hexdigest() == contract["code_sha256"], "CUBIN SHA-256 mismatch")
    _validate_cubin(code, contract["target_sm"], contract["entry_name"],
                    contract["binding_count"] + contract["constant_count"])
    if binding_spans is not None:
        _validate_spans(binding_spans, contract["binding_access"], contract["binding_min_align"],
                        contract["binding_min_byte_length"], contract["in_place_pairs"])
    return MappingProxyType(contract)
