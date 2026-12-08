"""Hard hygiene gates for Hefra C++ extensions (source, preprocessor, include, and symbol audit)."""

import argparse
from collections.abc import Iterable
import json
from math import prod
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import subprocess
import sys
from typing import NamedTuple

from .extension_spec import ExtensionSpec
from .layers import layer_directories

_FORBIDDEN_CL_OPT = re.compile(r"\b(?:llvm\s*::\s*)?cl\s*::\s*(?:opt|list|bits|alias)\b")
_FORBIDDEN_USING_CL = re.compile(r"\busing\s+(?:namespace\s+)?llvm\s*::\s*cl\b")
_FORBIDDEN_STATIC_PASS_REG = re.compile(r"\b(?:mlir\s*::\s*)?Pass(?:Pipeline)?Registration\s*<")
_FORBIDDEN_NB_MODULE = re.compile(r"\bNB_MODULE\s*\(")
_FORBIDDEN_NAMESPACE_OPEN = re.compile(
    r"(\busing\s+)?(?:\binline\s+)?\bnamespace\s+(?:inline\s+)?"
    r"(mlir|llvm|std|hefra|__gnu_cxx|__cxxabiv1|__gnu_debug)\b\s*(?:::|\{)"
)
_REGISTER_MACROS = {
    "has_passes": "HEFRA_REGISTER_PASSES",
    "has_host_funcs": "HEFRA_REGISTER_EXT_FUNCS",
}

_INCLUDE_LINE = re.compile(r'^\s*#\s*include(_next)?\s*([<"])([^>"]+)[>"]', re.M)
_LINEMARKER = re.compile(r'^#\s+(\d+)\s+"((?:\\.|[^"\\])*)"')


def _forbidden_include_roots() -> frozenset[str]:
    return frozenset(layer_directories())

_STRONG_GLOBAL_TYPES = frozenset({"T", "D", "B", "R", "C", "G", "S"})
_WEAK_GLOBAL_TYPES = frozenset({"W", "V", "u"})
_ALLOWED_UPSTREAM_WEAK_PREFIXES = (
    "std::",
    "__gnu_cxx::",
    "__cxxabiv1::",
    "__gnu_debug::",
    "llvm::",
    "mlir::",
    "hefra::ext::detail::",
)
_DEMANGLED_PREFIXES = (
    "guard variable for ",
    "construction vtable for ",
    "vtable for ",
    "typeinfo name for ",
    "typeinfo for ",
    "non-virtual thunk to ",
    "virtual thunk to ",
    "VTT for ",
)


def join_cpp_line_continuations(text: str) -> str:
    """Splice C/C++ backslash-newline continuations while preserving line count."""
    out: list[str] = []
    lines = text.splitlines(keepends=True)
    i = 0
    n = len(lines)
    while i < n:
        logical = lines[i]
        deferred = 0
        while logical.endswith("\\\r\n") or logical.endswith("\\\n"):
            logical = logical[:-3] if logical.endswith("\\\r\n") else logical[:-2]
            deferred += 1
            i += 1
            if i < n:
                logical += lines[i]
            else:
                break
        if logical.endswith("\r\n"):
            out.append(logical[:-2] + "\n" * (deferred + 1))
        elif logical.endswith("\n"):
            out.append(logical[:-1] + "\n" * (deferred + 1))
        else:
            out.append(logical + "\n" * deferred)
        i += 1
    return "".join(out)


def strip_cpp_comments(text: str) -> str:
    """Strip C/C++ comments while keeping string/include literals and newlines intact."""
    text = join_cpp_line_continuations(text)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == "R" and nxt == '"':
            end_delim = text.find("(", i + 2)
            if end_delim != -1:
                delim = text[i + 2:end_delim]
                if not any(c in delim for c in ' \t\r\n()\\'):
                    closing = f'){delim}"'
                    close_pos = text.find(closing, end_delim + 1)
                    if close_pos != -1:
                        out.append(text[i:close_pos + len(closing)])
                        i = close_pos + len(closing)
                        continue
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            while i < n:
                cur = text[i]
                if cur == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if cur == quote:
                    break
            out.append(text[start:i])
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_cpp_comments_and_strings(text: str) -> str:
    """Replace C/C++ comments and string/char literals with spaces, preserving newlines."""
    text = join_cpp_line_continuations(text)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == "R" and nxt == '"':
            end_delim = text.find("(", i + 2)
            if end_delim != -1:
                delim = text[i + 2:end_delim]
                if not any(c in delim for c in ' \t\r\n()\\'):
                    closing = f'){delim}"'
                    close_pos = text.find(closing, end_delim + 1)
                    if close_pos != -1:
                        chunk = text[i:close_pos + len(closing)]
                        out.append("\n" * chunk.count("\n"))
                        i = close_pos + len(closing)
                        continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            out.append(" ")
            while i < n:
                cur = text[i]
                if cur == "\\" and i + 1 < n:
                    if text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if cur == "\n":
                    out.append("\n")
                i += 1
                if cur == quote:
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _line_number(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_directory_symlinks(
    ext_root: Path, ext_id: str, *, forbid_all: bool = False,
) -> list[str]:
    """Reject symlinks escaping ``ext_root`` (or all symlinks when ``forbid_all`` is set)."""
    errors: list[str] = []
    resolved_root = ext_root.resolve()
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current = Path(dirpath)
        for name in [*dirnames, *filenames]:
            candidate = current / name
            if not candidate.is_symlink():
                continue
            rel = candidate.relative_to(resolved_root).as_posix()
            try:
                target = candidate.resolve(strict=True)
            except (OSError, RuntimeError):  # Path.resolve on a symlink cycle (Python < 3.13)
                errors.append(f"{ext_id} ({rel}): broken symlink is forbidden inside extension directory.")
                continue
            if not target.is_relative_to(resolved_root):
                errors.append(
                    f"{ext_id} ({rel}): symlink resolves outside extension directory ({target}); "
                    "cross-directory symlinks are forbidden."
                )
            elif forbid_all:
                errors.append(
                    f"{ext_id} ({rel}): symlinks are forbidden in packaged extension layers; "
                    "replace with a regular file."
                )
    return errors


def _check_includes(no_comments: str, file_path: Path, ext_root: Path, ext_id: str, rel: str) -> list[str]:
    errors: list[str] = []
    for match in _INCLUDE_LINE.finditer(no_comments):
        lineno = _line_number(no_comments, match.start())
        is_next, _, raw_inc = match.group(1), match.group(2), match.group(3).strip()
        if is_next:
            errors.append(f"{ext_id} ({rel}:{lineno}): #include_next is forbidden in extensions.")
            continue
        normalized = raw_inc.replace("\\", "/")
        inc_path = PurePosixPath(normalized)
        if inc_path.is_absolute() or ".." in inc_path.parts:
            errors.append(
                f"{ext_id} ({rel}:{lineno}): cross-directory or absolute include '{raw_inc}' is forbidden; "
                "include only headers inside this extension, include/hefra/, or MLIR/LLVM."
            )
            continue
        if inc_path.parts and inc_path.parts[0] in _forbidden_include_roots():
            errors.append(
                f"{ext_id} ({rel}:{lineno}): include '{raw_inc}' references another extension layer."
            )
            continue
        # Check BOTH "..." and <...> against local directory / symlink escape.
        for base in (file_path.parent, ext_root):
            candidate = base / normalized
            if candidate.exists() or candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    errors.append(f"{ext_id} ({rel}:{lineno}): include '{raw_inc}' targets a broken symlink.")
                    break
                if not resolved.is_relative_to(ext_root):
                    errors.append(
                        f"{ext_id} ({rel}:{lineno}): include '{raw_inc}' resolves outside "
                        f"the extension directory ({resolved})."
                    )
                break
    return errors


def _check_forbidden_cpp_constructs(cleaned: str, ext_id: str, rel: str) -> list[str]:
    errors: list[str] = []
    for pattern, message in (
        (
            _FORBIDDEN_CL_OPT,
            "global llvm::cl option is forbidden; use mlir::Pass::Option<T> on the Pass class instead.",
        ),
        (
            _FORBIDDEN_USING_CL,
            "importing llvm::cl namespace is forbidden; use mlir::Pass::Option<T> instead.",
        ),
        (
            _FORBIDDEN_STATIC_PASS_REG,
            "static mlir::PassRegistration is forbidden; register passes via HEFRA_REGISTER_PASSES(registry).",
        ),
        (
            _FORBIDDEN_NB_MODULE,
            "hand-written NB_MODULE is forbidden; Hefra generates nanobind bindings automatically.",
        ),
    ):
        for match in pattern.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            errors.append(f"{ext_id} ({rel}:{lineno}): {message}")

    for match in _FORBIDDEN_NAMESPACE_OPEN.finditer(cleaned):
        if match.group(1) is not None:
            continue
        lineno = _line_number(cleaned, match.start())
        ns = match.group(2)
        errors.append(
            f"{ext_id} ({rel}:{lineno}): reopening reserved namespace '{ns}' is forbidden; "
            "define extension symbols inside an anonymous namespace or `namespace HEFRA_EXT_NAMESPACE`."
        )
    return errors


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


def check_extension_sources(entry: dict) -> list[str]:
    """Validate source-level, symlink, namespace, and include-boundary rules for an extension."""
    kernels = entry.get("cuda_kernels", ())
    if not entry["sources"] and not kernels:
        return []
    root = Path(entry["root_dir"]).resolve()
    ext_id = entry["id"]
    errors = check_directory_symlinks(root, ext_id)
    if kernels:
        # Device code has the same source boundary but never contributes a
        # host registration or an object to the C++/nm checks.
        for rel in (*kernels, *entry.get("cuda_headers", ())):
            try:
                path = (root / rel).resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                errors.append(f"{ext_id} ({rel}): {exc}")
                continue
            if not path.is_relative_to(root):
                errors.append(f"{ext_id} ({rel}): device source outside extension directory.")
                continue
            errors.extend(_check_includes(strip_cpp_comments(path.read_text(encoding="utf-8")),
                                          path, root, ext_id, rel))
        for rel in kernels:
            sidecar = (root / rel).with_suffix(".meta.json")
            try:
                if not sidecar.resolve().is_relative_to(root):
                    raise ValueError("sidecar resolves outside extension directory")
                validate_cuda_sidecar(sidecar, expected_source=rel)
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append(f"{ext_id} ({rel}): {exc}")
    counts = dict.fromkeys(_REGISTER_MACROS, 0)

    files = [*entry["sources"], *entry.get("headers", ())]
    for rel in files:
        path = root / rel
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            errors.append(f"{ext_id} ({rel}): file resolves outside extension directory ({resolved}).")
            continue
        raw = resolved.read_text(encoding="utf-8")
        no_comments = strip_cpp_comments(raw)
        errors.extend(_check_includes(no_comments, resolved, root, ext_id, rel))

        cleaned = strip_cpp_comments_and_strings(raw)
        for bit, macro in _REGISTER_MACROS.items():
            count = len(re.findall(rf"\b{macro}\s*\(", cleaned))
            if count and rel not in entry["sources"]:
                errors.append(f"{ext_id} ({rel}): {macro} must be defined in a .cpp source.")
            counts[bit] += count
        errors.extend(_check_forbidden_cpp_constructs(cleaned, ext_id, rel))

    for bit, macro in _REGISTER_MACROS.items():
        expected = int(entry.get(bit, bool(entry["sources"]) and bit == "has_passes"))
        if counts[bit] != expected:
            errors.append(f"{ext_id}: expected {expected} {macro} definition(s), found {counts[bit]}.")
    return errors


def audit_preprocessed_sources(
    *,
    compiler: str,
    extension_id: str,
    source_root: Path,
    project_root: Path,
    sources: list[str],
    include_dirs: list[str],
    system_include_dirs: list[str],
    defines: list[str],
    register_symbols: tuple[str, ...] = (),
    flags: tuple[str, ...] = (),
) -> list[str]:
    """Run the C++ preprocessor (-E) to catch macro-obfuscated violations and cross-layer includes."""
    ext_root = source_root.resolve()
    proj_root = project_root.resolve()
    forbidden_layer_roots: list[Path] = []
    for layer in _forbidden_include_roots():
        layer_path = proj_root / layer
        forbidden_layer_roots.append(layer_path)
        if layer_path.exists():
            resolved_layer = layer_path.resolve()
            if resolved_layer != layer_path:
                forbidden_layer_roots.append(resolved_layer)
    forbidden_layer_roots_tuple = tuple(dict.fromkeys(forbidden_layer_roots))

    cpp_flags = ["-E", "-std=c++17", *flags]
    for inc in include_dirs:
        cpp_flags.extend(["-I", inc])
    for sys_inc in system_include_dirs:
        cpp_flags.extend(["-isystem", sys_inc])
    for definition in defines:
        cpp_flags.extend(["-D", definition])

    errors: list[str] = []
    counts = dict.fromkeys(register_symbols, 0)
    for rel in sources:
        src_path = (ext_root / rel).resolve(strict=True)
        result = subprocess.run(
            [compiler, *cpp_flags, str(src_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            errors.append(
                f"{extension_id} ({rel}): preprocessor audit failed (exit {result.returncode}): "
                f"{result.stderr.strip()}"
            )
            continue

        current_in_ext = False
        current_rel = rel
        seen_forbidden_includes: set[Path] = set()
        ext_code_by_file: dict[str, list[str]] = {}

        for line in result.stdout.splitlines():
            marker = _LINEMARKER.match(line)
            if marker:
                raw_file = marker.group(2).replace('\\"', '"').replace("\\\\", "\\")
                if raw_file.startswith("<"):
                    current_in_ext = False
                    continue
                candidate = Path(raw_file)
                if not candidate.is_absolute():
                    candidate = (proj_root / candidate)
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    current_in_ext = False
                    continue
                if resolved.is_relative_to(ext_root):
                    current_in_ext = True
                    current_rel = resolved.relative_to(ext_root).as_posix()
                else:
                    current_in_ext = False
                    if any(resolved.is_relative_to(layer_root) for layer_root in forbidden_layer_roots_tuple):
                        if resolved not in seen_forbidden_includes:
                            seen_forbidden_includes.add(resolved)
                            display_path = (
                                resolved.relative_to(proj_root).as_posix()
                                if resolved.is_relative_to(proj_root)
                                else resolved.as_posix()
                            )
                            errors.append(
                                f"{extension_id} ({rel}): preprocessor included file outside "
                                f"this extension ({display_path})."
                            )
                continue

            if current_in_ext:
                ext_code_by_file.setdefault(current_rel, []).append(line)

        for file_rel, lines in ext_code_by_file.items():
            cleaned = strip_cpp_comments_and_strings("\n".join(lines))
            errors.extend(_check_forbidden_cpp_constructs(cleaned, extension_id, f"{file_rel}[preprocessed]"))
            for symbol in counts:
                definition = rf"\b{re.escape(symbol)}\s*\(\s*\)\s*(?:noexcept\s*)?\{{"
                counts[symbol] += len(re.findall(definition, cleaned))

    errors.extend(f"{extension_id}: expected one preprocessed {s} definition, found {n}."
                  for s, n in counts.items() if n != 1)
    return errors


def _strip_abi_prefix(symbol: str) -> str:
    stripped = symbol
    changed = True
    while changed:
        changed = False
        for prefix in _DEMANGLED_PREFIXES:
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):]
                changed = True
    return stripped


def _extract_symbol_name(symbol: str) -> str:
    """Extract the leading qualified symbol name from a demangled C++ signature."""
    core = _strip_abi_prefix(symbol).strip()
    angle = 0
    paren = 0
    param_start = None
    i = 0
    n = len(core)
    while i < n:
        if core.startswith("(anonymous namespace)", i):
            i += len("(anonymous namespace)")
            continue
        if core.startswith("operator()", i):
            i += len("operator()")
            continue
        ch = core[i]
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(" and angle == 0 and paren == 0:
            param_start = i
            break
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        i += 1

    head = core[:param_start].strip() if param_start is not None else core
    angle = 0
    last_sep = -1
    i = 0
    m = len(head)
    while i < m:
        if head.startswith("(anonymous namespace)", i):
            i += len("(anonymous namespace)")
            continue
        ch = head[i]
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == " " and angle == 0:
            before = head[:i]
            if not before.endswith("operator"):
                last_sep = i
        i += 1
    if last_sep != -1:
        return head[last_sep + 1:].strip()
    return head


def check_nm_lines(
    lines: Iterable[str],
    *,
    extension_id: str,
    register_symbol: str | None = None,
    register_ext_funcs_symbol: str | None = None,
    cpp_namespace: str,
) -> list[str]:
    """Audit demangled `nm -g --defined-only -C` output for leaked strong or weak globals."""
    errors: list[str] = []
    allowed_ns = f"{cpp_namespace}::"
    counts = {s: 0 for s in (register_symbol, register_ext_funcs_symbol) if s}
    register_names = {alias: s for s in counts for alias in (s, f"_{s}")}

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.endswith(":"):
            continue
        parts = line.split(None, 2)
        if len(parts) == 3 and all(c in "0123456789abcdefABCDEF" for c in parts[0]):
            sym_type, symbol = parts[1], parts[2]
        elif len(parts) >= 2 and len(parts[0]) == 1:
            sym_type = parts[0]
            symbol = line[2:].strip()
        else:
            continue

        if symbol in register_names:
            if sym_type != "T":
                errors.append(f"{extension_id}: expected strong text symbol {symbol}, got {sym_type}.")
            counts[register_names[symbol]] += 1
            continue
        if sym_type in _STRONG_GLOBAL_TYPES:
            extracted = _extract_symbol_name(symbol)
            if extracted.startswith(allowed_ns):
                continue
            errors.append(
                f"{extension_id}: disallowed global symbol '{symbol}' (type {sym_type}). "
                f"Wrap internal code in an anonymous namespace `namespace {{ ... }}` or "
                f"`namespace {cpp_namespace} {{ ... }}` (or `namespace HEFRA_EXT_NAMESPACE {{ ... }}`)."
            )
            continue

        if sym_type in _WEAK_GLOBAL_TYPES:
            extracted = _extract_symbol_name(symbol)
            if (
                extracted.startswith(allowed_ns)
                or extracted.startswith("(anonymous namespace)::")
                or extracted.startswith(_ALLOWED_UPSTREAM_WEAK_PREFIXES)
            ):
                continue
            errors.append(
                f"{extension_id}: disallowed weak/inline global symbol '{symbol}' (type {sym_type}). "
                f"Move inline functions, templates, and types into `namespace {{ ... }}` or "
                f"`namespace {cpp_namespace} {{ ... }}` (or `namespace HEFRA_EXT_NAMESPACE {{ ... }}`)."
            )
    errors.extend(f"{extension_id}: expected one nm definition of {s}, found {n}."
                  for s, n in counts.items() if n != 1)
    return errors


def audit_object_files(
    objects: list[Path],
    *,
    extension_id: str,
    register_symbol: str | None = None,
    register_ext_funcs_symbol: str | None = None,
    cpp_namespace: str,
    nm_path: str | None = None,
) -> list[str]:
    nm = nm_path if nm_path and Path(nm_path).is_file() else shutil.which(nm_path or "nm")
    if not nm:
        return [
            f"{extension_id}: required 'nm' tool not found; cannot verify extension symbol isolation."
        ]
    result = subprocess.run(
        [nm, "-g", "--defined-only", "-C", *[str(obj) for obj in objects]],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return [f"{extension_id}: nm failed (exit {result.returncode}): {result.stderr.strip()}"]
    return check_nm_lines(
        result.stdout.splitlines(),
        extension_id=extension_id,
        register_symbol=register_symbol,
        register_ext_funcs_symbol=register_ext_funcs_symbol,
        cpp_namespace=cpp_namespace,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify source, preprocessor, include, and symbol isolation for a compiled Hefra extension.",
    )
    parser.add_argument("--audit-cubin", type=Path, help="audit an offline CUDA executable and its JSON contract")
    parser.add_argument("--expected-sm", help="exact compiled target, e.g. 80")
    parser.add_argument("--expected-source", help="extension-relative CUDA source declared by the manifest")
    parser.add_argument("--sidecar", type=Path, help="defaults to the companion <stem>.meta.json")
    parser.add_argument("--extension-id")
    parser.add_argument("--register-passes-symbol", "--register-symbol", dest="passes_symbol")
    parser.add_argument("--register-ext-funcs-symbol", dest="funcs_symbol")
    parser.add_argument("--cpp-flag", action="append", default=[])
    parser.add_argument("--namespace", dest="cpp_namespace")
    parser.add_argument("--nm", default="", dest="nm_path")
    parser.add_argument("--compiler", default="")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source", action="append", default=[], dest="sources")
    parser.add_argument("--header", action="append", default=[], dest="headers")
    parser.add_argument("--include-dir", action="append", default=[], dest="include_dirs")
    parser.add_argument("--system-include-dir", action="append", default=[], dest="system_include_dirs")
    parser.add_argument("--define", action="append", default=[], dest="defines")
    parser.add_argument("--stamp", type=Path)
    parser.add_argument("objects", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if args.audit_cubin is not None:
        if not args.expected_sm or args.objects:
            parser.error("--audit-cubin requires --expected-sm and no host objects")
        errors = audit_cuda_cubin(args.audit_cubin, args.expected_sm, args.sidecar, expected_source=args.expected_source)
        for error in errors:
            print(error, file=sys.stderr)
        return int(bool(errors))
    if (args.sidecar or args.expected_sm or args.expected_source
            or not (args.extension_id and args.cpp_namespace and args.stamp and args.objects)):
        parser.error("host audit requires --extension-id, --namespace, --stamp and object files")

    symbols = tuple(s for s in (args.passes_symbol, args.funcs_symbol) if s)
    if not symbols or len(set(symbols)) != len(symbols):
        parser.error("specify distinct registration symbols for the extension's capabilities")
    missing = [str(obj) for obj in args.objects if not obj.is_file()]
    if missing:
        print(f"[hefra] Extension symbol check missing object files: {', '.join(missing)}", file=sys.stderr)
        return 1

    errors: list[str] = []
    if args.source_root is not None and args.sources:
        errors.extend(check_extension_sources({
            "id": args.extension_id,
            "has_passes": bool(args.passes_symbol),
            "has_host_funcs": bool(args.funcs_symbol),
            "root_dir": str(args.source_root),
            "sources": tuple(args.sources),
            "headers": tuple(args.headers),
        }))
        if args.compiler and args.project_root is not None:
            errors.extend(audit_preprocessed_sources(
                compiler=args.compiler,
                extension_id=args.extension_id,
                source_root=args.source_root,
                project_root=args.project_root,
                sources=args.sources,
                include_dirs=args.include_dirs,
                system_include_dirs=args.system_include_dirs,
                defines=args.defines,
                register_symbols=symbols,
                flags=tuple(args.cpp_flag),
            ))
    errors.extend(audit_object_files(
        args.objects,
        extension_id=args.extension_id,
        register_symbol=args.passes_symbol,
        register_ext_funcs_symbol=args.funcs_symbol,
        cpp_namespace=args.cpp_namespace,
        nm_path=args.nm_path or None,
    ))
    if errors:
        print(f"[hefra] Extension hygiene check failed for {args.extension_id}:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    args.stamp.parent.mkdir(parents=True, exist_ok=True)
    args.stamp.write_text("ok\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
