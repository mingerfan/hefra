"""Structured, static Stage 2 IR. Printers use MLIR's generic operation form
where the roadmap does not define custom assembly. All sizes are bytes.
"""

from dataclasses import dataclass, field
import json
import re
import struct
import math


class CompileError(ValueError):
    """No legal Plan can be generated for this input and configuration."""


def require(condition, message):
    if not condition:
        raise CompileError(message)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def verify_scale(bits):
    require(isinstance(bits, str) and re.fullmatch(r"[0-9a-f]{16}", bits), "invalid scale_bits")
    scale, = struct.unpack(">d", bytes.fromhex(bits))
    require(math.isfinite(scale) and scale > 0, "scale must be positive and finite")


@dataclass(frozen=True)
class Tensor:
    """Frozen Stage 1 port. Raw ports specify raw_bytes instead of a basis."""
    name: str
    basis: tuple = ()
    domain: str = "ntt"
    components: int = 1
    scale_bits: str | None = None
    batch: int = 1
    raw_bytes: int = 0

    def signature(self):
        return {"basis": list(self.basis), "domain": self.domain, "components": self.components,
                "scale_bits": self.scale_bits, "batch": self.batch, "raw_bytes": self.raw_bytes}


@dataclass(frozen=True)
class RnsOp:
    op: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[Tensor, ...] = ()
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RnsProgram:
    """Adapter input from verified Stage 1 RNS (prime IDs are strings or ints)."""
    logN: int
    primes: dict
    working_prime_universe: tuple
    ordered_P: tuple
    inputs: tuple[Tensor, ...]
    ops: tuple[RnsOp, ...]
    outputs: tuple[str, ...]
    context_id: str = ""
    numeric_conclusion: str = "Unknown"
    # Prime ID -> audited primitive 2N-th root. Only needed for offline materialization.
    roots: dict = field(default_factory=dict)
    encoder_convention: str = "ckks_bit_reversed"


@dataclass(frozen=True)
class Layout:
    domain: str
    axis: str
    members: tuple[str, ...]
    rank_map: tuple[tuple, ...]
    kind: str = "shard"

    def mlir(self):
        return (f'#hefra.dist.layout<domain = @{self.domain}, kind = {self.kind}, '
                f'axis = "{self.axis}", rank_map = {_attr(self.rank_map)}>')


@dataclass(frozen=True)
class Buffer:
    name: str
    device: str
    size: int
    kind: str = "transient"
    basis: tuple = ()
    domain: str = ""
    components: int = 1
    batch: int = 1

    @property
    def tensor_type(self):
        return f"tensor<{self.size}xi8>"


@dataclass(frozen=True)
class Launch:
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int = 0

    def __post_init__(self):
        for xyz in (self.grid, self.block):
            require(len(xyz) == 3 and all(type(x) is int and 0 < x < 2**32 for x in xyz),
                    "launch requires three explicit positive u32 dimensions")
        require(type(self.smem) is int and 0 <= self.smem < 2**32, "invalid launch smem")

    def attrs(self):
        return dict(grid=self.grid, block=self.block, smem=self.smem)


def launch(elements):
    return Launch((max(1, (elements + 255) // 256), 1, 1), (256, 1, 1)).attrs()


@dataclass(frozen=True)
class FlowOp:
    op: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[Buffer, ...] = ()
    device: str = ""
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FlowProgram:
    ops: list[FlowOp]
    inputs: tuple[Buffer, ...]
    outputs: tuple[str, ...]
    metadata: dict = field(default_factory=dict)
    binaries: dict = field(default_factory=dict)
    executables: dict = field(default_factory=dict)
    param_blobs: dict = field(default_factory=dict)

    def to_mlir(self):
        table = {b.name: b for b in self.inputs}
        args = ", ".join(f"%{_name(b.name)}: {b.tensor_type}" for b in self.inputs)
        table.update((b.name, b) for op in self.ops for b in op.outputs)
        result_types = tuple(table[n].tensor_type for n in self.outputs)
        target = self.metadata.get("target", {})
        topo = (f' attributes {{hefra.topology = #hefra.device.topology<domains = '
                f'{_attr(target.get("collective_domains", []))}, links = {_attr(target.get("links", []))}>}}')
        lines = [f"module{topo} {{"]
        for symbol, body in self.executables.items():
            lane = "i32" if body["binding_format"] == "canonical_u32_le" else "i64"
            ins = ", ".join([lane] * (body["input_count"] + 1))  # last scalar is the modulus
            outs = ", ".join([lane] * len(body["results"]))
            lines += [f'  "flow.executable"() ({{',
                      '    "flow.executable.export"() {sym_name = "entry"} : () -> ()',
                      f'    func.func private @entry({ins}) -> ({outs})',
                      f'  }}) {{sym_name = {_attr(symbol)}, body = {_attr(body)}}} : () -> ()']
        lines.append(f"  func.func @main({args}) -> ({', '.join(result_types)}) {{")
        for op in self.ops:
            attrs = dict(op.attrs)
            if op.device:
                queue = (1 if op.op == "flow.param.ref" else
                         2 if op.op == "flow.tensor.transfer" and attrs["route"] == "p2p" else
                         1 if op.op == "flow.tensor.transfer" else 0)
                attrs["affinity"] = _Asm(f"#hefra.device.affinity<@{_name(op.device)}, [{queue}]>")
            lines.append("    " + mlir_op(op.op, op.inputs, [b.name for b in op.outputs], attrs,
                                         [table[n].tensor_type for n in op.inputs],
                                         [b.tensor_type for b in op.outputs]))
        ret = ", ".join("%" + _name(n) for n in self.outputs)
        lines.append("    return" + (f" {ret} : {', '.join(result_types)}" if ret else ""))
        return "\n".join([*lines, "  }", "}"])


@dataclass(frozen=True)
class StreamEvent:
    id: int
    op: str
    queues: tuple[tuple[str, int], ...]
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    deps: tuple[int, ...]
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StreamProgram:
    events: tuple[StreamEvent, ...]
    buffers: dict[str, Buffer]
    outputs: tuple[str, ...]
    inputs: tuple[str, ...]
    arena_offsets: dict[str, int]
    ledger: dict[str, dict[str, int]]
    metadata: dict
    binaries: dict
    executables: dict
    param_blobs: dict

    def to_mlir(self):
        res = lambda n: f"!stream.resource<{self.buffers[n].kind if self.buffers[n].kind != 'comm' else 'transient'}>"
        args = ", ".join(f"%{_name(n)}: {res(n)}" for n in self.inputs)
        returns = ", ".join(res(n) for n in self.outputs)
        lines = ["module {", f"  func.func @main({args}) -> ({returns}) {{"]
        roots = {}
        for device, details in self.ledger.items():
            for kind, key in (("transient", "transient_arena"), ("comm", "comm_buffers")):
                if details[key]:
                    root = roots[device, kind] = f"$root.{device}.{kind}"
                    lines.append("    " + mlir_op("stream.resource.pack", (), (root,),
                                                 dict(owner_device=device, alloc_id=root, length=details[key]),
                                                 (), ("!stream.resource<persistent>",)))
        for name, buf in self.buffers.items():
            if name not in self.inputs:
                offset = self.arena_offsets.get(name)
                root = roots.get((buf.device, buf.kind)) if offset is not None else None
                operands = (root,) if root else ()
                types = ("!stream.resource<persistent>",) if root else ()
                op = "subview" if root else "slot" if buf.kind == "slot" else "alloc"
                lines.append("    " + mlir_op("stream.resource." + op, operands, (name,),
                                             dict(owner_device=buf.device, length=buf.size, alloc_id=root or name,
                                                  checked_abs_offset=offset or 0), types, (res(name),)))
        tp = "!stream.timepoint"
        for event in self.events:
            deps = tuple(f"tp{i}" for i in event.deps)
            lines.append("    " + mlir_op("stream.timepoint.join" if deps else "stream.timepoint.immediate",
                                         deps, (f"wait{event.id}",), {}, (tp,) * len(deps), (tp,)))
            names = tuple(dict.fromkeys(event.reads + event.writes))
            args = tuple(res(n) for n in names) + (tp,)
            attrs = dict(event.attrs, queues=event.queues)
            if event.op in ("stream.cmd.dispatch", "stream.cmd.copy", "stream.cmd.fill"):
                body = mlir_op(event.op, names, (), attrs, args[:-1], ())
                lines.append(f'    %tp{event.id} = "stream.cmd.execute"('
                             + ", ".join("%" + _name(n) for n in (*names, f"wait{event.id}"))
                             + f") ({{\n      {body}\n    }}) : ({', '.join(args)}) -> {tp}")
            else:
                lines.append("    " + mlir_op(event.op, (*names, f"wait{event.id}"), (f"tp{event.id}",),
                                             attrs, args, (tp,)))
        names = ", ".join("%" + _name(n) for n in self.outputs)
        return "\n".join(lines + ["    return" + (f" {names} : {returns}" if names else ""), "  }", "}"])


@dataclass(frozen=True)
class _Asm:
    text: str


def _name(name):
    return re.sub(r"[^A-Za-z0-9_$.-]", lambda m: f"_{ord(m[0]):x}_", str(name))


def _attr(value):
    if isinstance(value, _Asm):
        return value.text
    if isinstance(value, Layout):
        return value.mlir()
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(map(_attr, value)) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(f'{json.dumps(k)} = {_attr(v)}' for k, v in value.items()
                               if v is not None and not isinstance(v, bytes)) + '}'
    if type(value) is int:
        return f"{value} : i64" if -(1 << 63) <= value < (1 << 64) else json.dumps(str(value))
    if type(value) is float:
        return f"{value!r} : f64"
    return json.dumps(value)


def mlir_op(op, operands, results, attrs, operand_types, result_types):
    lhs = ", ".join("%" + _name(v) for v in results)
    args = ", ".join("%" + _name(v) for v in operands)
    return (f'{lhs + " = " if lhs else ""}"{op}"({args}) {_attr(attrs)} : '
            f'({", ".join(operand_types)}) -> ({", ".join(result_types)})')
