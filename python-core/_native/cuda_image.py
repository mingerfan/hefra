"""Offline CUDA sidecar and ELF image validation shared by builds and AOT runtime."""

import json
from math import prod
from pathlib import Path
import re
import struct
from typing import NamedTuple

from ..extension_spec import ExtensionSpec


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unique_fields(pairs):
    fields = dict(pairs)
    _require(len(fields) == len(pairs), "duplicate CUDA sidecar field")
    return fields


def _uint(value, maximum=0xffffffff):
    return type(value) is int and 0 <= value <= maximum


_KERNEL_FIELDS = {
    "entry_name", "binding_count", "constant_count", "binding_access", "binding_format",
    "binding_min_align", "fixed_block_dim", "max_dynamic_shared_bytes", "in_place_pairs",
}
_BINDING_FORMATS = ("raw_bytes", "canonical_u32_le", "canonical_u64_le", "i64_le", "f64_le", "f32_le")


def validate_cuda_sidecar(sidecar_path: Path, expected_source: str | None = None) -> dict:
    """Read the extension's schema-v1 declarations, rejecting ambiguous JSON or ABI fields."""
    path = Path(sidecar_path)
    _require(path.is_file(), f"missing or non-regular CUDA sidecar: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    except (OSError, RecursionError) as exc:
        raise ValueError(f"cannot read CUDA sidecar: {exc}") from exc
    _require(isinstance(doc, dict) and doc.keys() == {"schema_version", "source", "kernels"},
             "invalid CUDA sidecar fields")
    _require(type(doc["schema_version"]) is int and doc["schema_version"] == 1, "unknown CUDA sidecar version")
    ExtensionSpec(cuda_kernels=(doc["source"],))  # same safe relative .cu paths as discovery
    _require(expected_source is None or doc["source"] == expected_source, "CUDA sidecar source mismatch")
    kernels = doc["kernels"]
    _require(isinstance(kernels, list) and 0 < len(kernels) <= 4096, "invalid CUDA kernel list")
    names = set()
    for k in kernels:
        _require(isinstance(k, dict) and k.keys() == _KERNEL_FIELDS, "invalid CUDA kernel fields")
        name = k["entry_name"]
        _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,254}", name)
                 and name not in names, "invalid or duplicate CUDA entry_name")
        names.add(name)
        b, c = k["binding_count"], k["constant_count"]
        _require(_uint(b) and _uint(c, 64) and (b + c) * 8 <= 32764, "invalid CUDA parameter counts")
        access, formats, align = k["binding_access"], k["binding_format"], k["binding_min_align"]
        for field in (access, formats, align):
            _require(isinstance(field, list) and len(field) == b, "CUDA binding array length mismatch")
        _require(all(a in ("RO", "RW") for a in access), "invalid binding_access")
        _require(all(f in _BINDING_FORMATS for f in formats), "invalid binding_format")
        _require(all(_uint(a) and a and not a & (a - 1) for a in align), "invalid binding_min_align")
        block = k["fixed_block_dim"]
        _require(isinstance(block, list) and len(block) == 3
                 and all(_uint(x, limit) for x, limit in zip(block, (1024, 1024, 64)))
                 and (not any(block) or 0 < prod(block) <= 1024), "invalid fixed_block_dim")
        _require(_uint(k["max_dynamic_shared_bytes"]), "invalid max_dynamic_shared_bytes")
        pairs = k["in_place_pairs"]
        _require(isinstance(pairs, list), "invalid in_place_pairs")
        seen = set()
        for pair in pairs:
            _require(isinstance(pair, list) and len(pair) == 2 and all(_uint(i, b - 1) for i in pair),
                     "invalid in_place_pairs indices")
            a, w = pair
            _require(access[a] == "RO" and access[w] == "RW" and formats[a] == formats[w]
                     and (a, w) not in seen, "invalid or duplicate (RO, RW) in-place pair")
            seen.add((a, w))
    return doc


_ELF = struct.Struct("<16sHHIQQQIHHHHHH")
_SHDR = struct.Struct("<IIQQQQIIQQ")
_SYM = struct.Struct("<IBBHQQ")


class _Section(NamedTuple):
    name: int
    kind: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    entsize: int


def _attributes(data):
    """NVIDIA EIFMT: four byte header, only SVAL (4) has trailing bytes."""
    pos = 0
    while pos < len(data):
        _require(pos + 4 <= len(data), "truncated CUDA attribute header")
        form, tag, value = struct.unpack_from("<BBH", data, pos)
        _require(1 <= form <= 4, "unknown CUDA attribute format")
        pos += 4
        end = pos + (value if form == 4 else 0)
        _require(end <= len(data), "truncated CUDA attribute payload")
        yield form, tag, value, data[pos:end]
        pos = end


def _check_cuda_params(info, count):
    seen = set()
    have_size = False
    for form, tag, value, payload in _attributes(info):
        if tag == 0x19:  # EIATTR_CBANK_PARAM_SIZE
            _require(not have_size and form == 3 and value == count * 8, "invalid CUDA parameter area size")
            have_size = True
        elif tag == 0x0a:  # EIATTR_PARAM_CBANK
            _require(form == 4 and value == 8 and struct.unpack_from("<H", payload, 6)[0] == count * 8,
                     "invalid CUDA parameter bank")
        elif tag == 0x17:  # EIATTR_KPARAM_INFO (descriptors need not be in ordinal order)
            _require(form == 4 and value == 12, "invalid CUDA KPARAM_INFO record")
            _, ordinal, offset, packed = struct.unpack("<IHHI", payload)
            _require(ordinal < count and ordinal not in seen and offset == 8 * ordinal and packed >> 18 == 8,
                     "expected distinct packed 8-byte CUDA parameter slots")
            seen.add(ordinal)
    _require(info and len(seen) == count and (not count or have_size), "incomplete CUDA parameter metadata")


def _cuda_target(ident, flags, compat, cuver, expected_sm):
    # ABI 7 encodes the real SM in bits 0..7; ABI 8 in bits 8..15 (not the virtual SM).
    match = re.fullmatch(r"(?:sm_)?([1-9][0-9]{1,2})(a?)", str(expected_sm))
    _require(match is not None, f"invalid expected SM: {expected_sm!r}")
    sm, suffix = int(match[1]), match[2]
    if ident[7:9] == b"\x33\x07":
        _require(flags & 0xff == sm, "CUBIN SM mismatch")
        _require(not flags & ~0x00ff1fff and compat is None, "unknown legacy CUDA target encoding")
        accelerated = bool(flags & 0x800)
    else:
        _require(ident[7:9] == b"\x41\x08", "unknown CUDA ELF ABI")
        _require((flags >> 8) & 0xff == sm, "CUBIN SM mismatch")
        _require(flags & ~0xff00 in (0x06000004, 0x06000002), "unknown CUDA target flags")
        accelerated = False
        if sm < 90:
            _require(compat is None and cuver is None, "unexpected CUDA compatibility metadata")
        else:
            _require(compat is not None, "missing CUDA compatibility metadata")
            if cuver is not None:
                link, note = cuver
                _require(sm >= 100 and link == compat[0] and link and len(note) == 36
                         and struct.unpack_from("<III12sH", note) == (12, 12, 1000, b"NVIDIA Corp\0", 1),
                         "invalid CUDA version note")
            seen = set()
            for form, tag, value, _ in _attributes(compat[1]):
                _require(tag not in seen, "duplicate CUDA compatibility attribute")
                seen.add(tag)
                if tag == 9:
                    _require(not cuver and form == 2 and value <= 1, "unknown CUDA accelerator target")
                    accelerated = bool(value)
                else:
                    _require((tag in (2, 3, 5, 6) and form == 2) or (tag in (7, 13, 14) and form == 3)
                             or (tag == 11 and form == 4 and value == 8) or (tag == 12 and form == 2 and value == 0),
                             "unknown CUDA compatibility attribute")
            _require(({2, 6} if cuver else {9}) <= seen, "missing CUDA target metadata")
    _require(bool(suffix) == accelerated and (not accelerated or sm == 90), "CUDA target suffix mismatch")
    return sm


def _audit_cuda_image(data, expected_sm, kernels):
    _require(len(data) >= _ELF.size, "truncated ELF64 header")
    ident, kind, machine, _, _, phoff, shoff, flags, ehsize, phsize, phnum, shsize, shnum, stridx = _ELF.unpack_from(data)
    _require(ident.startswith(b"\x7fELF\x02\x01\x01") and kind == 2 and machine == 190 and ehsize == _ELF.size,
             "expected final little-endian ELF64 EM_CUDA executable")
    _require(ehsize <= phoff and phsize == 56 and 0 < phnum < 65535 and phoff + phsize * phnum <= len(data)
             and ehsize <= shoff and shsize == _SHDR.size and 0 < stridx < shnum
             and shoff + shsize * shnum <= len(data), "invalid CUDA ELF header tables")
    for i in range(phnum):
        off, _, _, size = struct.unpack_from("<QQQQ", data, phoff + phsize * i + 8)
        _require(off + size <= len(data), "truncated CUDA ELF segment")
    sections = [_Section(*_SHDR.unpack_from(data, shoff + i * shsize)) for i in range(shnum)]

    def contents(s):
        _require(not s.flags & 0x800 and s.kind != 8 and s.offset + s.size <= len(data),
                 "compressed, missing or truncated CUDA ELF section")
        return data[s.offset:s.offset + s.size]

    def strings(s):
        buf = contents(s)
        _require(s.kind == 3 and buf.endswith(b"\0"), "invalid CUDA ELF string table")
        return buf

    def name(buf, offset):
        _require(offset < len(buf), "invalid CUDA ELF name offset")
        return buf[offset:buf.index(b"\0", offset)]

    names = strings(sections[stridx])
    by_name = {}
    compat = cuver = None
    for i, s in enumerate(sections):
        _require(s.kind == 8 or s.offset + s.size <= len(data), "truncated CUDA ELF section")
        label = name(names, s.name)
        by_name.setdefault(label, []).append(i)
        if s.kind == 0x70000086 or label == b".nv.compat":
            _require(compat is None and s.kind == 0x70000086 and label == b".nv.compat", "invalid .nv.compat")
            compat = i, contents(s)
        elif ident[8] == 8 and label == b".note.nv.cuver":
            _require(cuver is None and s.kind == 7, "invalid CUDA version note section")
            cuver = s.info, contents(s)

    def section(label, kind):
        idx = by_name.get(label, [])
        _require(len(idx) == 1 and sections[idx[0]].kind == kind, f"missing or ambiguous CUDA {label!r} section")
        return idx[0]

    sm = _cuda_target(ident, flags, compat, cuver, expected_sm)
    symidx = section(b".symtab", 2)
    # Like check_cubin, reject malformed/ambiguous metadata even for an entry
    # the caller didn't request. Only declared entries have an expected arity.
    for label in by_name:
        if label.startswith(b".nv.info."):
            info = sections[section(label, 0x70000000)]
            textidx = section(b".text." + label[9:], 1)
            _require(info.link == symidx and info.info == textidx and not info.flags & 0x800
                     and sections[textidx].flags & 4, "invalid CUDA kernel metadata links")
    syms = sections[symidx]
    _require(syms.link == section(b".strtab", 3) and syms.entsize == _SYM.size and syms.size % _SYM.size == 0,
             "invalid CUDA symbol table")
    symnames = strings(sections[syms.link])
    defined = set()
    for n, typ, _, idx, _, _ in _SYM.iter_unpack(contents(syms)):
        if typ == 0x12 and 0 < idx < shnum:  # STB_GLOBAL | STT_FUNC, defined in an actual section
            key = (name(symnames, n), idx)
            _require(key not in defined, "ambiguous CUDA function symbol")
            defined.add(key)
    for k in kernels:
        entry = k["entry_name"].encode("ascii")
        textidx = section(b".text." + entry, 1)
        text = sections[textidx]
        _require(text.flags & 4 and not text.flags & 0x800 and text.size and (entry, textidx) in defined,
                 f"missing defined global kernel symbol {entry!r}")
        info = sections[section(b".nv.info." + entry, 0x70000000)]
        count = k["binding_count"] + k["constant_count"]
        _require(count * 8 <= (32764 if sm >= 70 else 4096), "CUDA parameter area too large")
        _check_cuda_params(contents(info), count)


def audit_cuda_cubin(cubin_path: Path, expected_sm: int | str, sidecar_path: Path | None = None,
                     *, expected_source: str | None = None) -> list[str]:
    """Audit offline without loading CUDA. If omitted, use the staged sibling <stem>.meta.json."""
    cubin_path = Path(cubin_path)
    source = cubin_path.with_suffix("")
    try:
        sidecar = sidecar_path if sidecar_path is not None else source.with_suffix(".meta.json")
        meta = validate_cuda_sidecar(sidecar, expected_source)
        if source.suffix == ".cu":
            _require(Path(meta["source"]).name == source.name, "CUDA sidecar source mismatch")
        _audit_cuda_image(cubin_path.read_bytes(), expected_sm, meta["kernels"])
    except (OSError, ValueError) as exc:
        return [f"{cubin_path}: {exc}"]
    return []
