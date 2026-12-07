"""HAL/VM lowering and the HFR0 little-endian bundle codec.

write_bundle preserves the planner's descriptor-based HVM0 representation.
emit_native_runtime_bundle lowers session HAL operations to the runtime's HVM1
ABI. These are distinct contracts: a planner descriptor is not a native import.
"""
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
import json
import math
import os
import re
import struct
import tempfile

from .ir import CompileError, canonical_json, mlir_op, require, verify_scale
from .sharding import DUAL_PRIME, OPAQUE_RESEARCH, U32, U64


HEADER = struct.Struct("<4sHHQQII32s")
TOC_ENTRY = struct.Struct("<IIQQII32s")


class Kind(IntEnum):
    PLAN_INDEX = 1
    PLAN_META = 2
    VM_CODE = 3
    IMPORTS = 4
    RODATA = 5
    EXEC_META = 6
    CPU_ELF = 7
    CUDA_CUBIN = 8
    PARAM_INDEX = 9


@dataclass(frozen=True)
class HalOp:
    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict


@dataclass(frozen=True)
class HalProgram:
    ops: tuple[HalOp, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    refs: dict[str, str]
    globals: dict = field(default_factory=dict)
    stream: object = None

    def to_mlir(self):
        args = ", ".join(f"%{n}: {self.refs[n]}" for n in self.inputs)
        outs = ", ".join(self.refs[n] for n in self.outputs)
        ret = ", ".join(f"%{n}" for n in self.outputs)
        return "\n".join(["module {", f"  func.func @main({args}) -> ({outs}) {{",
                          *["    " + mlir_op(o.op, o.inputs, o.outputs, o.attrs,
                                            [self.refs[n] for n in o.inputs], [self.refs[n] for n in o.outputs])
                            for o in self.ops],
                          f"    return {ret} : {outs}", "  }", "}"])


def lower_to_hal(stream):
    ops, refs, globals_, names, fences = [], {}, {}, {}, {}

    def ref(ty):
        n = f"r{len(refs)}"
        refs[n] = ty
        return n

    def add(op, ins=(), types=(), **attrs):
        out = tuple(ref(ty) for ty in types)
        ops.append(HalOp(op, tuple(ins), out, attrs))
        return out

    def global_(name, ty, **desc):
        if name not in globals_:
            globals_[name] = dict(type=ty, **desc)
            value, = add("hal.global.load", types=(ty,), key=name)
            globals_[name]["value"] = value
        return globals_[name]["value"]

    def buffer_type(b):
        is_view = b.device == stream.metadata.get("host") and (b.kind in ("host", "pinned") or
                                                               b.kind == "external" and not b.basis)
        return "!hal.host_view" if is_view else "!hal.buffer"

    for n in stream.inputs:
        names[n] = ref(buffer_type(stream.buffers[n]))
    for d, entry in stream.ledger.items():
        for category in ("transient_arena", "comm_buffers", "persistent_tables", "library_workspace"):
            if entry[category]:
                globals_[f"{d}.{category}"] = dict(type="!hal.buffer", device=d, byte_length=entry[category],
                                                    category=category)
    host_returns = {n for e in stream.events if e.op == "stream.cmd.ext_call" for n in e.writes}
    for name, b in stream.buffers.items():
        if name in names or name in host_returns:
            continue
        if name in stream.arena_offsets:
            category = "comm_buffers" if b.kind == "comm" else "transient_arena"
            root = f"{b.device}.{category}"
            if "value" not in globals_[root]:
                value, = add("hal.global.load", types=(globals_[root]["type"],), key=root)
                globals_[root]["value"] = value
            names[name], = add("hal.buffer.subspan", (globals_[root]["value"],), (buffer_type(b),),
                                offset=stream.arena_offsets[name], byte_length=b.size)
        elif b.kind in ("slot", "pinned", "library", "persistent"):
            key = f"{b.device}.library_workspace" if b.kind == "library" else name
            if key in globals_:
                value, = add("hal.global.load", types=(globals_[key]["type"],), key=key)
                names[name] = value
            else:
                names[name] = global_(key, buffer_type(b), device=b.device, byte_length=b.size, category=b.kind)
        else:
            alloc = "hal.allocator.allocate" if buffer_type(b) == "!hal.buffer" else "hal.host.allocate_view"
            names[name], = add(alloc, types=(buffer_type(b),), device=b.device, byte_length=b.size)
    fence = "!hal.fence"
    for e in stream.events:
        wait, = add("hal.fence.join" if e.deps else "hal.fence.create", (fences[i] for i in e.deps), (fence,))
        reads = tuple(names[n] for n in e.reads)
        if e.op == "stream.cmd.ext_call":
            out = add(e.attrs["callee"], reads, tuple(buffer_type(stream.buffers[n]) for n in e.writes),
                      host_import=True, side_effect=e.attrs.get("side_effect", "none"))
            names.update(zip(e.writes, out))
            fences[e.id], = add("hal.fence.create", types=(fence,))
            continue
        writes = tuple(names[n] for n in e.writes)
        if e.op == "stream.timepoint.await":
            add("hal.fence.await", (wait,))
            fences[e.id] = wait
        elif e.op == "stream.param.load":
            fences[e.id], = add("hal.device.queue.param_load", (*writes, wait), (fence,),
                                 queues=e.queues, **e.attrs)
        elif e.op == "stream.cmd.collective":
            channel = global_("channel." + e.attrs["domain"], "!hal.channel", members=e.attrs["members"])
            rank_fences = add("hal.channel.collective_group", (channel, wait, *reads, *writes),
                              (fence,) * len(e.queues), queues=e.queues, **e.attrs)
            fences[e.id], = add("hal.fence.join", rank_fences, (fence,))
        else:
            d, _ = e.queues[0]
            dev = global_("device." + d, "!hal.device", device=d)
            cb, = add("hal.command_buffer.create", (dev,), ("!hal.command_buffer",), mode="one_shot")
            add("hal.command_buffer.begin", (cb,))
            if e.op == "stream.cmd.dispatch":
                kernel = e.attrs.get("symbol", e.attrs["kernel"])
                exe = global_("executable." + d + "." + kernel, "!hal.executable", symbol=kernel, device=d)
                add("hal.command_buffer.dispatch", (cb, exe, *reads, *writes),
                    read_count=len(reads), write_count=len(writes), **e.attrs)
            elif e.op == "stream.cmd.fill":
                add("hal.command_buffer.fill", (cb, *writes), pattern=0)
            else:
                require(e.op in ("stream.resource.transfer", "stream.cmd.copy"), f"unknown stream op {e.op}")
                add("hal.command_buffer.copy", (cb, *reads, *writes), **e.attrs)
            add("hal.command_buffer.finalize", (cb,))
            fences[e.id], = add("hal.device.queue.execute", (dev, wait, cb), (fence,), queues=e.queues)
    tails = {q: fences[e.id] for e in stream.events for q in e.queues}
    end, = add("hal.fence.join" if tails else "hal.fence.create", tuple(dict.fromkeys(tails.values())), (fence,))
    return HalProgram(tuple(ops), tuple(names[n] for n in stream.inputs),
                      (*[names[n] for n in stream.outputs], end), refs, globals_, stream)


class Opcode(IntEnum):
    CONST_I64 = 1
    GLOBAL_REF = 2
    CALL_IMPORT = 3
    REF_RELEASE = 4
    RETURN = 5


VM_HEADER = struct.Struct("<4sHHIIII")   # magic, version, flags, i64, ref, input refs, instruction count
INS_HEADER = struct.Struct("<HH")     # opcode, count of u32 words that follow


@dataclass(frozen=True)
class VmProgram:
    code: bytes
    imports: tuple[dict, ...]
    descriptors: tuple[dict, ...]
    globals: tuple[dict, ...]
    instructions: tuple[tuple[int, tuple[int, ...]], ...]

    def to_mlir(self):
        _, _, _, _, _, ninputs, _ = VM_HEADER.unpack_from(self.code)
        args = ", ".join(f"%r{i}: !vm.ref<!hal.buffer>" for i in range(ninputs))
        lines = ["vm.module @plan {"]
        lines.extend(f'  vm.global.ref @g{i} : !vm.ref<{g["type"]}>' for i, g in enumerate(self.globals))
        lines.extend(f'  vm.import @{d["symbol"]}' for d in self.imports)
        lines.append(f"  vm.func @main({args}) {{")
        for op, words in self.instructions:
            if op == Opcode.CALL_IMPORT:
                imp, a, b, c, *regs = words
                call = tuple(f"i{i}" for i in regs[:a]) + tuple(f"r{i}" for i in regs[a:a+b])
                out = tuple(f"r{i}" for i in regs[a+b:])
                d = self.imports[imp]
                text = mlir_op("vm.call.import", call, out, {"callee": d["symbol"]},
                               ("i64",)*a + tuple(f"!vm.ref<{t}>" for t in d["ref_inputs"]),
                               tuple(f"!vm.ref<{t}>" for t in d["ref_outputs"]))
            elif op == Opcode.CONST_I64:
                i, lo, hi = words
                text = mlir_op("vm.const.i64", (), (f"i{i}",), {"value": lo | hi << 32}, (), ("i64",))
            elif op == Opcode.RETURN:
                text = 'vm.return ' + ', '.join(f"%r{i}" for i in words)
            elif op == Opcode.GLOBAL_REF:
                r, g = words
                text = f"%r{r} = vm.global.load.ref @g{g}"
            else:
                text = f"vm.ref.release %r{words[0]}"
            lines.append("    " + text)
        return "\n".join([*lines, "  }", "}"])


def _import_symbol(op, inputs, outputs):
    """Builtins are keyed by operation AND signature in the flat host registry."""
    return op + "$" + sha256(canonical_json((inputs, outputs))).hexdigest()[:16]


def _initializer(hal):
    """Build a separate VM frame whose results populate the session globals.

    Startup binds devices and executable metadata before running this frame.
    Table imports derive and verify from the selected Plan's RODATA seeds.
    """
    ops, refs, outputs, devices = [], {}, {}, {}
    pending = sorted(hal.globals.items(), key=lambda item: item[1]["type"] != "!hal.device")
    for key, desc in pending:
        ty, device, category = desc["type"], desc.get("device"), desc.get("category")
        n = f"r{len(refs)}"
        refs[n] = ty
        args = ()
        if ty == "!hal.device":
            op = "hal.device.lookup"
            devices[device] = n
        elif ty == "!hal.channel":
            op = "hal.channel.lookup"
        elif ty == "!hal.executable":
            op = "hal.executable.lookup"
        elif category == "persistent_tables":
            op = "hal.tables.derive_and_verify"
        elif ty == "!hal.host_view":
            op = "hal.host.allocate_view"
        else:
            op = "hal.allocator.allocate"
        if device in devices and ty != "!hal.device":
            args = (devices[device],)
        ops.append(HalOp(op, args, (n,), {"key": key, **{k: v for k, v in desc.items() if k != "value"}}))
        outputs[key] = n
    return HalProgram(tuple(ops), (), tuple(outputs[n] for n in hal.globals), refs, {}, hal.stream)


def lower_to_vm(hal, *, native=False, views=None):
    """Lower planner HAL to HVM0, or session-ABI HAL to HVM1 with native=True."""
    if native:
        return _lower_session(hal, views or {})
    require(views is None, "static view contracts require native=True")
    refs = {n: i for i, n in enumerate(hal.refs)}
    globals_, global_ids = [], {}
    for n, item in hal.globals.items():
        global_ids[n] = len(globals_)
        globals_.append({"name": n, **{k: v for k, v in item.items() if k != "value"}})
    imports, index, code, descriptors = [], {}, [], []
    host_signatures = {}
    uses = Counter(n for op in hal.ops for n in op.inputs) + Counter(hal.outputs)

    def append(op, *words):
        code.append((op, words))

    for n in hal.inputs:
        if not uses[n]:
            append(Opcode.REF_RELEASE, refs[n])
    for op in hal.ops:
        ids = tuple(refs[n] for n in op.inputs)
        out = tuple(refs[n] for n in op.outputs)
        if op.op == "hal.global.load":
            append(Opcode.GLOBAL_REF, out[0], global_ids[op.attrs["key"]])
        else:
            host = op.attrs.get("host_import", False)
            ins = tuple(hal.refs[n] for n in op.inputs)
            outs = tuple(hal.refs[n] for n in op.outputs)
            symbol = op.op if host else _import_symbol(op.op, ins, outs)
            sig = (symbol, 0 if host else 1, ins, outs)
            if host:
                require(host_signatures.setdefault(symbol, sig) == sig, f"inconsistent host import signature: {symbol}")
            if sig not in index:
                index[sig] = len(imports)
                imports.append(dict(symbol=symbol, operation=op.op, i64_inputs=sig[1],
                                    ref_inputs=ins, ref_outputs=outs))
            consts = ()
            if not host:
                i = len(descriptors)
                descriptors.append(dict(op=op.op, attrs=op.attrs))
                append(Opcode.CONST_I64, i, i, 0)
                consts = (i,)
            append(Opcode.CALL_IMPORT, index[sig], len(consts), len(ids), len(out), *consts, *ids, *out)
        uses.subtract(op.inputs)
        for n in dict.fromkeys(op.inputs + op.outputs):
            if not uses[n]:
                append(Opcode.REF_RELEASE, refs[n])
    append(Opcode.RETURN, *(refs[n] for n in hal.outputs))
    data = bytearray(VM_HEADER.pack(b"HVM0", 1, 0, len(descriptors), len(refs), len(hal.inputs), len(code)))
    for op, words in code:
        require(len(words) < 65536, "VM instruction too large")
        data.extend(INS_HEADER.pack(op, len(words)))
        data.extend(struct.pack(f"<{len(words)}I", *words))
    return VmProgram(bytes(data), tuple(imports), tuple(descriptors), tuple(globals_), tuple(code))


def verify_vm(data, imports, descriptors, globals_, input_types, output_types):
    require(len(data) >= VM_HEADER.size, "truncated VM header")
    magic, version, flags, ni, nr, inputs, count = VM_HEADER.unpack_from(data)
    require((magic, version, flags) == (b"HVM0", 1, 0) and inputs == len(input_types) <= nr and
            ni == len(descriptors) and max(ni, nr, count) <= 1_000_000, "invalid VM header")
    ints, refs, offset = {}, dict(enumerate(input_types)), VM_HEADER.size
    for i in range(count):
        require(offset + INS_HEADER.size <= len(data), "truncated VM instruction")
        opcode, n = INS_HEADER.unpack_from(data, offset)
        offset += INS_HEADER.size
        require(offset + 4*n <= len(data), "truncated VM operands")
        words = struct.unpack_from(f"<{n}I", data, offset)
        offset += 4*n
        if opcode == Opcode.CONST_I64:
            require(n == 3 and words[0] < ni, "invalid VM i64 register")
            ints[words[0]] = words[1] | words[2] << 32
        elif opcode == Opcode.GLOBAL_REF:
            require(n == 2 and words[0] < nr and words[1] < len(globals_), "invalid VM global ref")
            refs[words[0]] = globals_[words[1]]["type"]
        elif opcode == Opcode.CALL_IMPORT:
            require(n >= 4 and words[0] < len(imports), "invalid VM import")
            ordinal, a, b, c, *regs = words
            imp = imports[ordinal]
            require(n == 4+a+b+c and a == imp["i64_inputs"] and b == len(imp["ref_inputs"]) and
                    c == len(imp["ref_outputs"]) and all(r in ints for r in regs[:a]) and
                    [refs.get(r) for r in regs[a:a+b]] == list(imp["ref_inputs"]) and
                    all(r < nr for r in regs[a+b:]), "invalid VM call signature/registers")
            symbol, operation = imp["symbol"], imp["operation"]
            if operation in _HAL_IMPORTS:
                require(a == 1 and ints[regs[0]] < len(descriptors) and descriptors[ints[regs[0]]]["op"] == operation
                        and symbol == _import_symbol(operation, imp["ref_inputs"], imp["ref_outputs"]),
                        "unknown HAL import or descriptor")
            else:
                require(a == 0 and operation == symbol and symbol.startswith(("ext_", "bench_", "example_")),
                        "invalid host import")
            refs.update(zip(regs[a+b:], imp["ref_outputs"]))
        elif opcode == Opcode.REF_RELEASE:
            require(n == 1 and words[0] in refs, "invalid VM ref release")
            del refs[words[0]]
        elif opcode == Opcode.RETURN:
            require(i == count-1 and [refs.get(r) for r in words] == list(output_types), "invalid VM return")
        else:
            raise CompileError(f"unknown VM opcode {opcode}")
        require(opcode != Opcode.RETURN if i < count-1 else opcode == Opcode.RETURN, "invalid VM termination")
    require(count and offset == len(data), "empty VM code or trailing bytes")


_HAL_IMPORTS = {"hal.allocator.allocate", "hal.host.allocate_view", "hal.buffer.subspan", "hal.fence.create",
                "hal.fence.join", "hal.fence.await", "hal.device.queue.param_load", "hal.channel.collective_group",
                "hal.command_buffer.create", "hal.command_buffer.begin", "hal.command_buffer.dispatch",
                "hal.command_buffer.copy", "hal.command_buffer.fill", "hal.command_buffer.finalize",
                "hal.device.queue.execute", "hal.device.lookup", "hal.channel.lookup",
                "hal.executable.lookup", "hal.tables.derive_and_verify"}


@dataclass(frozen=True)
class Section:
    kind: Kind
    id: int
    data: bytes
    alignment: int = 64


def _no_paths(value):
    if isinstance(value, str):
        require(not value.startswith(("/", "file:")) and not PureWindowsPath(value).drive and
                not value.startswith("\\"), "bundle metadata must not contain host absolute paths")
    elif isinstance(value, dict):
        for key, item in value.items():
            _no_paths(key)
            _no_paths(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _no_paths(item)


def _json(value):
    _no_paths(value)

    def portable(v):
        if type(v) is int and abs(v) >= 2**53:
            return str(v)
        if isinstance(v, dict):
            return {k: portable(item) for k, item in v.items()}
        if isinstance(v, (tuple, list)):
            return [portable(item) for item in v]
        return v

    return canonical_json(portable(value))


def _byte_length(value):
    if type(value) is str:
        require(value.isascii() and value.isdecimal() and len(value) <= 20, "invalid byte length")
        number = int(value)
        require(number >= 2**53 and str(number) == value, "noncanonical byte length")
        value = number
    require(type(value) is int and 0 <= value < 2**64, "invalid byte length")
    return value


def _sections(plans, *, native_link=None, require_native=False):
    sections, index, binaries = [], [], {}

    def add(kind, data):
        id_ = len(sections) + 1
        sections.append(Section(kind, id_, data if isinstance(data, bytes) else _json(data)))
        return id_

    add(Kind.PLAN_INDEX, b"")   # filled after resolving all TOC IDs
    for name, stream in plans.items():
        hal = lower_to_hal(stream)
        vm = lower_to_vm(hal)
        init = lower_to_vm(_initializer(hal))
        blobs = dict(stream.binaries)
        dispatches = [e for e in stream.events if e.op == "stream.cmd.dispatch"]
        requirements = {}
        for e in dispatches:
            symbol = e.attrs.get("symbol", e.attrs["kernel"])
            d = e.queues[0][0]
            requirements[d, symbol] = e.attrs
        execs = []
        for (device, symbol), attrs in requirements.items():
            targets = next(d["exec_targets"] for d in stream.metadata["target"]["devices"] if d["id"] == device)
            binary = blobs.get(symbol)
            if binary is None and native_link is not None:
                binary = native_link(symbol, device, targets, stream.executables.get(symbol), attrs)
            desc = dict(symbol=symbol, device=device, binding_format=attrs["binding_format"],
                        entry=attrs.get("entry", symbol), ir=stream.executables.get(symbol))
            if binary is not None:
                target, data = binary
                require(target in targets and isinstance(data, bytes) and data, "invalid linked executable target/code")
                kind = Kind.CUDA_CUBIN if target.startswith("cuda-") else Kind.CPU_ELF
                key = (kind, sha256(data).digest())
                if key not in binaries:
                    binaries[key] = add(kind, data)
                desc.update(target=target, toc_id=binaries[key])
            elif require_native:
                raise CompileError(f"unresolved native kernel {symbol} on {device}")
            execs.append(desc)
        scopes = {scope: {} for scope in ("raw", "coeff", "pt", "evk")}
        for e in stream.events:
            if e.op == "stream.param.load":
                a = e.attrs
                scope = scopes[a["scope"]]
                descriptor = a.get("descriptor", {})
                # Identical bytes may have distinct typed uses (e.g. an all-zero PT at two scales).
                entry = scope.setdefault(a["key"], {"descriptors": [], "loads": []})
                if descriptor not in entry["descriptors"]:
                    entry["descriptors"].append(descriptor)
                entry["loads"].append(dict(device=e.queues[0][0], spans=a["spans"],
                                           descriptor=entry["descriptors"].index(descriptor)))
        meta = {k: v for k, v in stream.metadata.items() if k != "crypto_context"}
        meta.update(schema_version=1, name=name, memory=stream.ledger,
                    native_link_complete=all("toc_id" in x for x in execs))
        plan = dict(name=name, plan_meta=add(Kind.PLAN_META, meta), vm_code=add(Kind.VM_CODE, vm.code),
                    vm_initializer=add(Kind.VM_CODE, init.code),
                    imports=add(Kind.IMPORTS, dict(schema_version=1, imports=vm.imports,
                                                  initializer_imports=init.imports)),
                    rodata=add(Kind.RODATA, dict(schema_version=1, crypto_context=stream.metadata.get("crypto_context", {}))),
                    exec_meta=add(Kind.EXEC_META, dict(schema_version=1, executables=execs,
                        descriptors=vm.descriptors, initializer_descriptors=init.descriptors,
                        globals=vm.globals, inputs=[hal.refs[n] for n in hal.inputs],
                        outputs=[hal.refs[n] for n in hal.outputs])),
                    param_index=add(Kind.PARAM_INDEX, dict(schema_version=1, scopes=scopes)))
        index.append(plan)
    sections[0] = Section(Kind.PLAN_INDEX, 1, _json(dict(schema_version=1, plans=index)))
    return sections


def encode_bundle(sections):
    """Encode sections at aligned offsets; header and entries are exactly 64 B."""
    sections = tuple(sections)
    require(0 < len(sections) <= 65536 and len({s.id for s in sections}) == len(sections), "invalid TOC count or duplicate ID")
    end = HEADER.size + len(sections) * TOC_ENTRY.size
    toc, payload = bytearray(), bytearray()
    for s in sections:
        require(isinstance(s.kind, Kind) and type(s.id) is int and 0 < s.id < 2**32 and
                type(s.alignment) is int and 0 < s.alignment < 2**32 and s.alignment & (s.alignment - 1) == 0,
                "invalid section identifier/alignment")
        require(s.data or s.kind in (Kind.IMPORTS, Kind.RODATA), "empty bundle section")
        offset = (end + s.alignment - 1) & -s.alignment
        toc.extend(TOC_ENTRY.pack(s.kind, s.id, offset, len(s.data), s.alignment, 0, sha256(s.data).digest()))
        payload.extend(bytes(offset - end))
        payload.extend(s.data)
        end = offset + len(s.data)
    return HEADER.pack(b"HFR0", 1, 0, end, HEADER.size, len(sections), 0, sha256(toc).digest()) + toc + payload


def _write_sections(path, sections):
    data = encode_bundle(sections)
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def write_bundle(path, plans, *, native_link=None, require_native=True):
    """Write a planner Plan mapping atomically. Opt out of kernel linking for reference execution."""
    require(plans and all(isinstance(name, str) and name for name in plans), "bundle requires named Plans")
    return _write_sections(path, _sections(plans, native_link=native_link, require_native=require_native))


def emit_bundle(path, plans, **options):
    """Emit either a planner mapping or a session-ABI HalProgram."""
    if isinstance(plans, HalProgram):
        return emit_native_runtime_bundle(path, plans, **options)
    return write_bundle(path, plans, **options)


# Session ABI subset of vm.h: one exported straight-line function, separate
# scalar and HOST_VIEW banks, no initializer/globals. Session roots are bound
# by PLAN_META/deployment, not allocated by synthetic VM imports.
_VIEW = "!hal.host_view"
_VIEW_ID = 8
_DTYPES = {"i64": (1, 8), "u64": (2, 8), "f64": (3, 8), "i32": (4, 4),
           "f32": (5, 4), "u8": (6, 1), "u32": (7, 4)}
_ALU = {"arith.addi": 2, "arith.subi": 3, "arith.muli": 4, "arith.divsi": 5}
_BUILTIN_SIGS = {"hal.fill": (4, 0, 0, 0), "hal.copy": (5, 0, 0, 0), "hal.read_i64": (2, 0, 1, 0),
                 "hal.upload": (2, 1, 0, 0), "hal.download_like": (2, 1, 0, 1), "param.load": (1, 0, 0, 0)}


@dataclass(frozen=True)
class NativeVmProgram:
    code: bytes
    imports: bytes
    rodata: bytes
    symbols: tuple[str, ...]


def _signature(args, rets):
    ia, ra = args
    io, ro = rets
    counts = tuple(map(len, (ia, ra, io, ro)))
    require(max(counts) <= 64, "native VM signature too large")
    return bytes(counts) + bytes([_VIEW_ID]) * (len(ra) + len(ro))


def _view_contract(spec):
    dtype, shape = spec
    require(dtype in _DTYPES and len(shape) <= 8 and
            all(type(n) is int and 0 <= n < 2**63 for n in shape), "invalid native view type/shape")
    tag, width = _DTYPES[dtype]
    require(width * math.prod(shape) <= 64 << 20, "native view too large")
    return struct.pack(f"<BB{len(shape)}q", tag, len(shape), *shape)


def _check_import(name, counts, shapes):
    require(re.fullmatch(r"[A-Za-z0-9_.]{1,255}", name), "invalid native import name")
    if name.startswith(("hal.", "param.")):
        expected = _BUILTIN_SIGS.get(name)
        dispatch = re.fullmatch(r"hal\.dispatch\.6\.(0|[1-9][0-9]{0,3})", name)
        if dispatch and int(dispatch[1]) < 4096:
            expected = (counts[0], 0, 0, 0)
        require(tuple(counts) == expected, f"unsupported session builtin or signature: {name}")
        if name == "hal.download_like":
            require(shapes[0] == shapes[1], "download_like result must match its template view")


def _lower_session(hal, views):
    require(not hal.globals and len(hal.ops) < 8192, "native VM requires bounded, session-local operations")
    regs, counts, symbols, contracts, constants = {}, [0, 0], {}, [], {}
    body = bytearray()

    def banks(names, define=False):
        groups = ([], [])
        for n in names:
            ty = hal.refs.get(n)
            require(ty in ("i64", _VIEW), f"unsupported native VM type for {n}: {ty}")
            bank = int(ty == _VIEW)
            if define:
                require(n not in regs and counts[bank] < 64, "duplicate SSA value or exhausted native VM bank")
                regs[n] = counts[bank]
                counts[bank] += 1
            require(n in regs, f"undefined native VM operand: {n}")
            groups[bank].append(regs[n])
        return groups

    inputs = banks(hal.inputs, True)
    for op in hal.ops:
        a, r = banks(op.inputs)
        b, s = banks(op.outputs, True)
        sig = _signature((a, r), (b, s))
        if op.op == "arith.constant":
            v = op.attrs.get("value")
            require(sig == bytes((0, 0, 1, 0)) and op.attrs.keys() == {"value"} and
                    type(v) is int and -2**63 <= v < 2**63, "expected i64 constant")
            body.extend(struct.pack("<BBI", 21, b[0], constants.setdefault(v, len(constants))))  # RODATA
        elif op.op in _ALU:
            require(sig == bytes((2, 0, 1, 0)) and not op.attrs, "invalid native i64 arithmetic")
            body.extend((_ALU[op.op], *b, *a))
        else:
            builtin = op.op.startswith(("hal.", "param."))
            require(op.attrs == ({} if builtin else {"host_import": True}), "invalid native import attributes")
            view_names = [n for n in (*op.inputs, *op.outputs) if hal.refs[n] == _VIEW]
            require(all(n in views for n in view_names), "missing static native import view contract")
            shapes = [_view_contract(views[n]) for n in view_names]
            _check_import(op.op, sig[:4], shapes)
            contract = sig + b"".join(shapes)
            ordinal = symbols.setdefault(op.op, len(symbols))
            if ordinal == len(contracts):
                require(ordinal < 64, "too many native imports")
                contracts.append(contract)
            require(contract == contracts[ordinal], f"inconsistent import contract: {op.op}")
            body.extend((15, ordinal, *a, *r, *b, *s))  # CALL_IMPORT
    outputs = banks(hal.outputs)
    body.extend((16, *outputs[0], *outputs[1]))  # RETURN
    code = (b"HVM1" + bytes((1, 255, 0, 0, 1, *counts)) + _signature(inputs, outputs) +
            bytes([_VIEW_ID]) * counts[1] + struct.pack("<I", len(body)) + body)
    imports = bytearray(b"HIM1" + bytes([len(symbols)]) if symbols else b"")
    for name, contract in zip(symbols, contracts, strict=True):
        imports.extend(bytes([len(name)]) + name.encode("ascii") + contract)
    return NativeVmProgram(code, bytes(imports), struct.pack(f"<{len(constants)}q", *constants), tuple(symbols))


def _wire_u64(value):
    require(isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]{0,19}", value) and
            int(value) < 2**64, "invalid native decimal u64")
    return int(value)


def _check_raw_entries(entries):
    seen = set()
    for entry in entries:
        require(entry.keys() == {"scope", "byte_length", "content_id", "slot_bytes", "spans"} and
                entry["scope"] == "raw", "expected a native raw parameter descriptor")
        content = entry["content_id"]
        require(re.fullmatch("[0-9a-f]{64}", content) and content not in seen, "invalid/duplicate raw content_id")
        seen.add(content)
        size, slot = map(_wire_u64, (entry["byte_length"], entry["slot_bytes"]))
        ranges = []
        for span in entry["spans"]:
            require(span.keys() == {"src_byte_offset", "dst_byte_offset", "byte_length"}, "invalid native span")
            src, dst, n = (_wire_u64(span[k]) for k in ("src_byte_offset", "dst_byte_offset", "byte_length"))
            require(n and src+n <= size and dst+n <= slot, "native parameter span out of bounds")
            ranges.append((dst, dst+n))
        ranges.sort()
        require(ranges and all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "empty/overlapping native spans")


def _session_controls(symbols, entries, arena_bytes, staging_chunk_bytes, residue_format, feature_bits):
    require(residue_format in (U32, U64) and type(feature_bits) is int and feature_bits >= 0 and
            not feature_bits & ~(DUAL_PRIME | OPAQUE_RESEARCH), "invalid native residue format or feature_bits")
    require(type(arena_bytes) is int and 0 <= arena_bytes < 2**64 and type(staging_chunk_bytes) is int and
            0 <= staging_chunk_bytes < 2**63 and (not entries or staging_chunk_bytes), "invalid native resource sizes")
    _check_raw_entries(entries)
    common = dict(feature_bits=str(feature_bits), residue_format=residue_format, version=1)
    resources = dict(arena_alignment=64, arena_bytes=str(arena_bytes), device_kind="cpu", event_capacity=8,
                     queue_count=1, staging_chunk_bytes=str(staging_chunk_bytes), staging_chunks=int(bool(staging_chunk_bytes)),
                     target_sm=0, workspace_bytes="0")
    # IDs deliberately stable for separately approved mounts/executable sidecars.
    meta = dict(common, imports_id=4, numerical_status="Unknown", param_index_id=9, resources=resources,
                rodata_id=5, vm_code_id=3)
    controls = {Kind.PLAN_INDEX: struct.pack("<I", 2), Kind.PARAM_INDEX: canonical_json(dict(common, entries=entries))}
    if any(s.startswith("hal.dispatch.") for s in symbols):
        meta["exec_meta_ids"] = [6]
        controls[Kind.EXEC_META] = canonical_json(common)  # static CPU table supplied by deployment
    controls[Kind.PLAN_META] = canonical_json(meta)
    require(all(len(data) <= 16 << 20 for data in controls.values()), "native metadata too large")
    return controls


def emit_native_runtime_bundle(path, hal, *, views=None, param_entries=(), arena_bytes=0, staging_chunk_bytes=0,
                               residue_format=U64, feature_bits=0):
    """Emit one executable CPU session plan (id 2, export ordinal 0), without loading a DSO.

    hal is a straight-line HalProgram of i64 and !hal.host_view SSA values.
    arith.constant/addi/subi/muli/divsi lower to VM instructions. Session HAL
    builtins and explicit host_import operations use exact names and inferred
    two-bank signatures. views maps imported view values to (dtype, shape).
    param_entries are untyped raw bundle.h descriptors, never paths/payloads.
    Nonempty entries require staging; hal.dispatch.6.N requires a trusted
    static executable sidecar for EXEC_META 6. No permissions come from here.
    """
    vm = lower_to_vm(hal, native=True, views=views)
    parts = _session_controls(vm.symbols, tuple(param_entries), arena_bytes, staging_chunk_bytes,
                              residue_format, feature_bits)
    parts.update({Kind.VM_CODE: vm.code, Kind.IMPORTS: vm.imports, Kind.RODATA: vm.rodata})
    return _write_sections(path, [Section(k, int(k), data) for k, data in sorted(parts.items())])


class _Reader(BytesIO):
    def take(self, n):
        data = self.read(n)
        require(len(data) == n, "truncated native VM section")
        return data

    def signature(self):
        ia, ra, io, ro = self.take(4)
        require(max(ia, ra, io, ro) <= 64 and self.take(ra + ro) == bytes([_VIEW_ID]) * (ra + ro),
                "unsupported native VM signature")
        return ia, ra, io, ro


def _native_imports(data):
    if not data:
        return {}
    r = _Reader(data)
    require(r.take(4) == b"HIM1", "invalid native import section")
    count, = r.take(1)
    require(count <= 64, "too many native imports")
    imports = {}
    for _ in range(count):
        name = r.take(r.take(1)[0]).decode("ascii")
        require(name not in imports, "duplicate native import")
        sig, shapes = r.signature(), []
        for _ in range(sig[1] + sig[3]):
            tag, rank = r.take(2)
            dtype = next((k for k, (v, _) in _DTYPES.items() if v == tag), None)
            require(rank <= 8, "invalid native view rank")
            shapes.append(_view_contract((dtype, struct.unpack(f"<{rank}q", r.take(8 * rank)))))
        _check_import(name, sig, shapes)
        imports[name] = sig
    require(not r.read(1), "trailing native import bytes")
    return imports


def _inspect_function(code, sigs, rodata):
    """Offline checks for the straight-line HVM1 profile generated here, not a session linker."""
    r = _Reader(code)
    require(r.take(9) == b"HVM1\x01\xff\0\0\x01", "unsupported native VM module")
    ni, nr = r.take(2)
    ia, ra, io, ro = r.signature()
    require(ia <= ni <= 64 and ra <= nr <= 64 and r.take(nr) == bytes([_VIEW_ID]) * nr,
            "invalid native VM register declaration")
    body_len, = struct.unpack("<I", r.take(4))
    require(body_len == len(code) - r.tell() and len(rodata) % 8 == 0, "invalid native VM body/rodata size")
    defined = [set(range(ia)), set(range(ra))]

    def operands(sig):
        for j, n in enumerate(sig):
            regs = r.take(n)
            bank = j % 2
            if j < 2:
                require(defined[bank].issuperset(regs), "undefined native VM operand")
            else:
                require(all(v < (nr if bank else ni) for v in regs) and len(set(regs)) == n,
                        "invalid native VM destination")
                defined[bank].update(regs)

    for _ in range(8192):
        op, = r.take(1)
        if op == 21:  # RODATA dst, u32 word index
            operands((0, 0, 1, 0))
            require(struct.unpack("<I", r.take(4))[0] < len(rodata)//8, "invalid native RODATA index")
        elif op in _ALU.values():
            dst, x, y = r.take(3)
            require(dst < ni and {x, y} <= defined[0], "invalid native arithmetic operand")
            defined[0].add(dst)
        elif op == 15:
            ordinal, = r.take(1)
            require(ordinal < len(sigs), "invalid native import ordinal")
            operands(sigs[ordinal])
        elif op == 16:
            operands((io, ro))
            require(not r.read(1), "trailing instructions after native return")
            return
        else:
            raise CompileError(f"unsupported native VM opcode {op}")
    raise CompileError("native VM instruction limit exceeded")


def _inspect_native(sections, index, allow_research):
    # The stage2 native CPU profile uses stable IDs. Rebuild its canonical
    # control records to check every reference, key, type and feature claim.
    try:
        require(index.data == struct.pack("<I", 2) and all(s.id == s.kind for s in sections.values()),
                "unsupported native plan directory")
        def data(kind):
            return sections[kind].data

        require(all(len(s.data) <= 16 << 20 for s in sections.values()), "native section too large")
        meta = json.loads(data(Kind.PLAN_META))
        bits = _wire_u64(meta["feature_bits"])
        require(allow_research or not bits & OPAQUE_RESEARCH, "disabled native feature_bits")
        resources = meta["resources"]
        entries = json.loads(data(Kind.PARAM_INDEX))["entries"]
        require(isinstance(entries, list), "invalid native parameter entries")
        vm_kinds = (Kind.VM_CODE, Kind.IMPORTS, Kind.RODATA)
        require(all(len(data(k)) <= 1 << 20 for k in vm_kinds), "native VM section too large")
        imports = _native_imports(data(Kind.IMPORTS))
        controls = _session_controls(imports, entries, _wire_u64(resources["arena_bytes"]),
                                     _wire_u64(resources["staging_chunk_bytes"]), meta["residue_format"], bits)
        require(sections.keys() == controls.keys() | set(vm_kinds) and all(data(k) == v for k, v in controls.items()),
                "inconsistent or noncanonical native controls")
        _inspect_function(data(Kind.VM_CODE), tuple(imports.values()), data(Kind.RODATA))
    except (KeyError, TypeError, AttributeError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CompileError(f"invalid native plan: {exc}") from exc
    return {"2": dict(metadata=dict(meta, numeric_conclusion=meta["numerical_status"], memory={}),
                      h2d_bytes={}, peak_vram={}, encoding_routes={}, evk_requirements={},
                      param_entries=entries, imports=[dict(symbol=s, signature=sig) for s, sig in imports.items()],
                      executables=meta.get("exec_meta_ids", []))}


def _read_metadata(data):
    try:
        value = json.loads(data)
        require(isinstance(value, dict) and type(value.get("schema_version")) is int and
                value["schema_version"] == 1 and _json(value) == data, "noncanonical or unsupported metadata")
    except (UnicodeError, ValueError, TypeError, RecursionError) as exc:
        raise CompileError(f"invalid canonical metadata: {exc}") from exc
    return value


def _read_sections(path):
    data = Path(path).read_bytes()
    require(len(data) >= HEADER.size, "truncated bundle header")
    magic, major, minor, size, offset, count, flags, digest = HEADER.unpack_from(data)
    require((magic, major, minor, size, flags) == (b"HFR0", 1, 0, len(data), 0), "invalid bundle header")
    toc_end = offset + count * TOC_ENTRY.size
    require(offset >= HEADER.size and offset % 8 == 0 and 0 < count <= 65536 and toc_end <= size, "invalid TOC bounds/alignment")
    toc = data[offset:toc_end]
    require(sha256(toc).digest() == digest, "TOC SHA-256 mismatch")
    sections, ranges = {}, [(0, HEADER.size), (offset, toc_end)]
    for kind, id_, off, length, alignment, flags, content in TOC_ENTRY.iter_unpack(toc):
        require(kind in Kind._value2member_map_ and id_ and id_ not in sections and not flags,
                "invalid TOC kind, ID or flags")
        require(alignment and alignment & (alignment-1) == 0 and off % alignment == 0 and off >= HEADER.size and
                off + length <= size and (length or kind in (Kind.IMPORTS, Kind.RODATA)), "invalid section alignment or bounds")
        ranges.append((off, off+length))
        sections[id_] = (Kind(kind), off, length, alignment, content)
    end = 0
    for start, stop in sorted(ranges):
        require(start >= end, "overlapping bundle sections")
        require(not any(memoryview(data)[end:start]), "nonzero bundle padding")
        end = stop
    require(end == size, "unassigned trailing bytes")
    for id_, (kind, off, length, alignment, content) in sections.items():
        section = data[off:off+length]
        require(sha256(section).digest() == content, "section SHA-256 mismatch")
        sections[id_] = Section(kind, id_, section, alignment)
    return sections


def read_bundle(path, *, allow_research=False):
    """Verify the bounded control plane and return sections by unique TOC ID."""
    sections = _read_sections(path)
    _verify_plans(sections, allow_research)
    return sections


def _verify_plans(sections, allow_research):
    indices = [s for s in sections.values() if s.kind == Kind.PLAN_INDEX]
    require(len(indices) == 1, "bundle requires one PLAN_INDEX")
    if not indices[0].data.startswith(b'{"plans":'):
        return _inspect_native(sections, indices[0], allow_research)
    by_plan, referenced = {}, {indices[0].id}

    def find(i, kind):
        require(type(i) is int and i in sections and sections[i].kind == kind, f"invalid {kind.name} reference")
        referenced.add(i)
        return sections[i].data

    try:
        plans = _read_metadata(indices[0].data)["plans"]
        require(isinstance(plans, list) and plans, "empty Plan index")
        for p in plans:
            name = p["name"]
            require(isinstance(name, str) and name and name not in by_plan, "invalid Plan name")
            m = _read_metadata(find(p["plan_meta"], Kind.PLAN_META))
            bits = m["feature_bits"]
            supported = DUAL_PRIME | (OPAQUE_RESEARCH if allow_research else 0)
            require(type(bits) is int and bits >= 0 and not bits & ~supported, "unknown or disabled feature_bits")
            require(m["name"] == name and m["residue_format"] in (U32, U64) and
                    m["numeric_conclusion"] in ("Proven Safe", "Unknown"), "invalid Plan metadata")
            im = _read_metadata(find(p["imports"], Kind.IMPORTS))
            imports = im["imports"]
            for functions in (imports, im["initializer_imports"]):
                require(len({imp["symbol"] for imp in functions}) == len(functions), "duplicate VM import symbol")
            require(all(imp["operation"] in _HAL_IMPORTS for imp in im["initializer_imports"]),
                    "initializer cannot call host extensions")
            x = _read_metadata(find(p["exec_meta"], Kind.EXEC_META))
            param = _read_metadata(find(p["param_index"], Kind.PARAM_INDEX))["scopes"]
            _read_metadata(find(p["rodata"], Kind.RODATA))
            require(set(param) == {"raw", "coeff", "pt", "evk"}, "invalid parameter scopes")
            for scope in param.values():
                for entry in scope.values():
                    for descriptor in entry["descriptors"]:
                        if descriptor.get("scale_bits") is not None:
                            verify_scale(descriptor["scale_bits"])
                        fmt = descriptor.get("residue_format")
                        require(fmt is None or fmt == m["residue_format"], "parameter binding format mismatch")
                    for load in entry["loads"]:
                        i = load["descriptor"]
                        require(type(i) is int and 0 <= i < len(entry["descriptors"]), "invalid parameter descriptor")
                        total = entry["descriptors"][i].get("byte_length")
                        if total is not None:
                            total = _byte_length(total)
                        end = 0
                        spans = [tuple(map(_byte_length, span)) for span in load["spans"]]
                        for src, length, dst in sorted(spans, key=lambda s: s[2]):
                            require(length > 0 and dst == end and src + length < 2**64 and
                                    (total is None or src + length <= total), "invalid parameter span")
                            end += length
            for exe in x["executables"]:
                require(exe["binding_format"] == m["residue_format"], "executable binding format mismatch")
                if "toc_id" in exe:
                    find(exe["toc_id"], Kind.CUDA_CUBIN if exe["target"].startswith("cuda-") else Kind.CPU_ELF)
            require(m["native_link_complete"] is all("toc_id" in exe for exe in x["executables"]),
                    "inconsistent native link status")
            verify_vm(find(p["vm_code"], Kind.VM_CODE), imports, x["descriptors"], x["globals"], x["inputs"], x["outputs"])
            verify_vm(find(p["vm_initializer"], Kind.VM_CODE), im["initializer_imports"], x["initializer_descriptors"],
                      (), (), [g["type"] for g in x["globals"]])
            by_plan[name] = dict(metadata=m, h2d_bytes=m.get("h2d_bytes", {}),
                                 peak_vram={d: info["peak_bytes"] for d, info in m["memory"].items()},
                                 encoding_routes=m.get("encoding_routes", {}), evk_requirements=param["evk"],
                                 imports=imports, executables=x["executables"])
    except (KeyError, AttributeError, TypeError, IndexError) as exc:
        raise CompileError(f"malformed bundle metadata: {exc}") from exc
    require(referenced == sections.keys(), "unreferenced bundle section")
    return by_plan


def inspect_bundle(path, *, allow_research=False):
    sections = _read_sections(path)
    return dict(magic="HFR0", version=[1, 0], file_bytes=Path(path).stat().st_size, toc_count=len(sections),
                toc=[dict(id=s.id, kind=s.kind.name, length=len(s.data), alignment=s.alignment,
                          sha256=sha256(s.data).hexdigest()) for s in sections.values()],
                plans=_verify_plans(sections, allow_research))
