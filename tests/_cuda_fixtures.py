"""Structural CUDA ELF fixtures for offline audits; never executable device code."""

from struct import Struct, pack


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
