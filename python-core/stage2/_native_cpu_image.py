"""Offline checks on trusted Linux CPU and host DSOs; never dlopen at compile time.

These compatibility checks are not a sandbox or a proof of what the code does.
Each query returns an ABI-specific live function table. Its version, entries
and contracts can only be validated at session_open on the deployment machine.
"""
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory


_MACHINE = {'x86_64': 62, 'aarch64': 183}
_SYSTEM_LIBS = {'libc.so.6', 'libm.so.6', 'libgcc_s.so.1', 'libstdc++.so.6',
                'libpthread.so.0', 'libdl.so.2', 'librt.so.1'}
_HEADER = struct.Struct('<16sHHIQQQIHHHHHH')
_PROGRAM = struct.Struct('<IIQQQQQQ')


def audit_cpu_image(image: bytes, machine: str) -> None:
    """Require the CPU workgroup executable query, not a host callback."""
    _audit_image(image, machine, 'hefra_cpu_executable_query_v1')


def audit_host_image(image: bytes, machine: str, *, cuda=False) -> bool:
    """Identify the single advertised host ABI without executing author code."""
    return _audit_image(image, machine, 'hefra_host_executable_query_v1',
                        alternate='hefra_host_executable_query_v2', cuda=cuda)


def _audit_image(image: bytes, machine: str, query: str, *, alternate=None, cuda=False) -> bool:
    if machine not in _MACHINE or type(image) is not bytes or len(image) < _HEADER.size:
        raise ValueError('unsupported CPU target or truncated ELF header')
    ident, kind, arch, version, _, phoff, _, _, ehsize, entsize, count, *_ = _HEADER.unpack_from(image)
    if not (ident[:7] == b'\x7fELF\x02\x01\x01' and ident[7] in (0, 3) and kind == 3
            and arch == _MACHINE[machine] and version == 1 and ehsize == _HEADER.size
            and entsize == _PROGRAM.size and phoff >= ehsize and count > 0 and phoff + entsize*count <= len(image)):
        raise ValueError(f'expected a final ELF64 little-endian {machine} shared library')
    dynamic, text = 0, []
    for i in range(count):
        ptype, flags, offset, va, _, filesz, memsz, _ = _PROGRAM.unpack_from(image, phoff + i*entsize)
        if ptype == 3 or offset + filesz > len(image):
            raise ValueError('ELF image is an executable or has an invalid segment')
        if ptype == 2:
            dynamic += 1
        if ptype == 1 and flags & 1 and filesz and filesz <= memsz:
            text.append((va, va+filesz))
    if dynamic != 1 or not text:
        raise ValueError('ELF image needs a dynamic segment and executable code')

    # Inspect the dynamic symbol table, not a coincidentally matching static or
    # undefined symbol. Use the same bytes we will embed, not the author path.
    with TemporaryDirectory(prefix='hefra-elf-audit-') as tmp:
        path = Path(tmp) / 'kernel.so'
        path.write_bytes(image)
        report = subprocess.run(['readelf', '-W', '-d', '-D', '-s', path], capture_output=True,
                                env=dict(os.environ, LC_ALL='C'), check=False)
    if report.returncode or report.stderr:
        raise ValueError('invalid CPU ELF (readelf could not inspect dynamic metadata)')
    output = report.stdout.decode('ascii', errors='replace')
    found, needed = [], set()
    for line in output.splitlines():
        tag = re.match(r'^\s*0x[0-9a-f]+\s+\((\w+)\)\s+(.*)$', line)
        if tag:
            name, value = tag.groups()
            if name == 'NEEDED':
                needed.add(value)
            if name in ('RPATH', 'RUNPATH', 'FILTER', 'AUXILIARY', 'AUDIT', 'DEPAUDIT') or (
                    name == 'FLAGS_1' and 'PIE' in value.split()):
                raise ValueError(f'unsupported CPU ELF dynamic tag: {name}')
        cols = line.split()
        if len(cols) == 8 and cols[0].endswith(':') and cols[-1] in (query, alternate):
            if cols[3:6] == ['FUNC', 'GLOBAL', 'DEFAULT'] and cols[6].isdigit():
                address = int(cols[1], 16)
                if any(lo <= address < hi for lo, hi in text):
                    found.append(cols[-1])
    if len(found) != 1:
        raise ValueError(f'ELF image must export one defined function {query}' + (f' or {alternate}' if alternate else ''))
    buffers = found[0] == alternate
    allowed = _SYSTEM_LIBS | ({'libcuda.so.1'} if cuda and buffers else set())
    unexpected = needed - {f'Shared library: [{lib}]' for lib in allowed}
    if unexpected:
        raise ValueError(f'private CPU ELF dependency not supported: {min(unexpected)}')
    return buffers
