"""Flat, hardware-independent Stage 1 SSA and its textual MLIR subset.

This codec checks syntax and SSA wiring, not CKKS semantics or the artifact
allowlist. Those checks belong to the Stage 1 verification gates.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields
from typing import Iterable


@dataclass(frozen=True)
class FheCT:
    ctx: str = "ctx0"
    keyset: str = "ks"
    level: int | None = None
    ncomp: int = 2
    scale: float | None = None


@dataclass(frozen=True)
class FhePT:
    ctx: str = "ctx0"
    level: int | None = None
    scale: float | None = None


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    dtype: str = "f64"


@dataclass(frozen=True)
class RnsPoly:
    ctx: str
    basis: tuple[int, ...]
    domain: str


@dataclass(frozen=True)
class RnsCT:
    ctx: str
    keyset: str
    basis: tuple[int, ...]
    ncomp: int
    domain: str
    scale: float


@dataclass(frozen=True)
class RnsPT:
    ctx: str
    basis: tuple[int, ...]
    domain: str
    scale: float


@dataclass(frozen=True)
class RnsEVK:
    ctx: str
    keyset: str
    kind: str
    galois_elt: int | None
    src: str
    dst: str
    basis: tuple[int, ...]
    active_digits: tuple[int, ...]


Type = FheCT | FhePT | Tensor | RnsPoly | RnsCT | RnsPT | RnsEVK


@dataclass(eq=False)
class Value:
    id: int
    type: Type | None


@dataclass
class Op:
    name: str
    operands: tuple[Value, ...]
    results: tuple[Value, ...]
    attrs: dict


@dataclass
class Program:
    name: str
    args: tuple[Value, ...]
    ops: tuple[Op, ...]
    returns: tuple[Value, ...]


class Builder:
    def __init__(self, name: str, arg_types: Iterable[Type | None]):
        self.name = name
        self._ops: list[Op] = []
        self._values: set[Value] = set()
        self.args = self._new_values(arg_types)

    def _new_values(self, types: Iterable[Type | None]) -> tuple[Value, ...]:
        values = tuple(Value(i, ty) for i, ty in enumerate(types, len(self._values)))
        self._values.update(values)
        return values

    def _uses(self, values: Iterable[Value]) -> tuple[Value, ...]:
        uses = tuple(values)
        if any(v not in self._values for v in uses):
            raise ValueError("SSA value was not defined by this builder")
        return uses

    def emit(self, name: str, operands: Iterable[Value] = (),
             types: Iterable[Type | None] = (None,), attrs: dict | None = None) -> tuple[Value, ...]:
        operands = self._uses(operands)
        attrs = {} if attrs is None else dict(attrs)
        results = self._new_values(types)
        self._ops.append(Op(name, operands, results, attrs))
        return results

    def finish(self, returns: Iterable[Value]) -> Program:
        return Program(self.name, self.args, tuple(self._ops), self._uses(returns))


_DIALECT_TYPES = {
    "!fhe.ct": FheCT, "!fhe.pt": FhePT, "!rns.poly": RnsPoly,
    "!rns.ct": RnsCT, "!rns.pt": RnsPT, "!rns.evk": RnsEVK,
}
_TYPE_NAMES = {cls: name for name, cls in _DIALECT_TYPES.items()}
_SYMBOL = r"[A-Za-z_][A-Za-z0-9_.$-]*"
_OP_NAME = r"[A-Za-z_][A-Za-z0-9_$-]*\.[A-Za-z_][A-Za-z0-9_.$-]*"
_UINT = r"(?:0|[1-9][0-9]*)"
_INT = rf"-?{_UINT}"
_FLOAT = rf"{_INT}\.[0-9]+(?:[eE][+-]?[0-9]+)?"
_DTYPE = r"(?:[su]?i[1-9][0-9]*|bf16|f16|f32|f64|index|complex<f(?:32|64)>)"
_TENSOR = rf"tensor\s*<\s*(?P<dims>(?:{_UINT}\s*x\s*)*)(?P<dtype>{_DTYPE})\s*>"
_TENSOR_RE = re.compile(_TENSOR)
_STRING_RUN = r'[^"\\\x00-\x1f]*'
_QUOTED = rf'"{_STRING_RUN}(?:\\(?:[0-9a-fA-F]{{2}}|["\\]){_STRING_RUN})*"'
_SSA = rf"%{_UINT}"
_SYMBOL_REF = rf"@(?:{_SYMBOL}|{_QUOTED})"
_ESCAPE = re.compile(r"[^ -~]|[\\\"]")
_NUMERIC_FIELDS = {"scale", "target_scale"}
_I32_ATTRS = {"step", "level", "target_level", "digit_idx"}
_BASIS_ATTRS = {"basis", "src_basis", "dst_basis", "target_basis"}
_DENSE_ATTRS = {("fhe.poly_eval", "coeffs"): "f64", ("rns.key_switch_inner", "active_digit_ids"): "i64"}


def _quote(s: str) -> str:
    # MLIR strings escape bytes as \XX (not JSON's \uXXXX).
    return '"' + _ESCAPE.sub(lambda m: ''.join(f"\\{b:02X}" for b in m[0].encode()), s) + '"'


def _unquote(s: str) -> str:
    data = bytearray()
    for m in re.finditer(r'\\([0-9a-fA-F]{2}|["\\])|([^\\]+)', s[1:-1]):
        esc, plain = m.groups()
        data.extend(plain.encode() if plain is not None else
                    bytes.fromhex(esc) if len(esc) == 2 else esc.encode())
    try:
        return data.decode()
    except UnicodeDecodeError as e:
        raise ValueError("MLIR string is not valid UTF-8") from e


def _symbol(s: str) -> str:
    return "@" + (s if re.fullmatch(_SYMBOL, s) else _quote(s))


def _float_number(f: float) -> str:
    f = float(f)
    if not math.isfinite(f):
        raise ValueError("expected a finite f64")
    mantissa, sep, exponent = repr(f).partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    return mantissa + sep + exponent


def _float(f: float) -> str:
    return _float_number(f) + " : f64"


def _int(x: int) -> str:
    if type(x) is not int:
        raise TypeError(f"expected an integer, got {x!r}")
    return str(x)


def _int_list(xs: Iterable[int]) -> str:
    return "[" + ", ".join(map(_int, xs)) + "]"


def _basis(xs: Iterable[int]) -> str:
    return "#rns.basis<ids=" + _int_list(xs) + ">"


def type_str(ty: Type | None) -> str:
    """Return the canonical spelling of a Stage 1 value type."""
    if ty is None:
        return "none"
    if isinstance(ty, Tensor):
        if not re.fullmatch(_DTYPE, ty.dtype) or any(type(d) is not int or d < 0 for d in ty.shape):
            raise ValueError("expected a static tensor with a supported element type")
        return "tensor<" + "".join(f"{d}x" for d in ty.shape) + ty.dtype + ">"
    if type(ty) not in _TYPE_NAMES:
        raise TypeError(f"unsupported Stage 1 type: {ty!r}")
    parts = []
    for field in fields(ty):
        key, value = field.name, getattr(ty, field.name)
        if key == "galois_elt" and value is None:
            continue
        if value is None and isinstance(ty, (FheCT, FhePT)) and key in ("level", "scale"):
            text = "?"
        elif key in ("ctx", "keyset"):
            text = _symbol(value)
        elif key == "basis":
            text = _basis(value)
        elif key == "scale":
            text = _float(value)
        elif key in ("src", "dst"):
            text = _quote(value)
        elif key in ("level", "ncomp", "galois_elt"):
            text = _int(value)
        elif key == "active_digits":
            text = _int_list(value)
        else:
            allowed = ("coeff", "ntt") if key == "domain" else ("relin", "rot", "conj")
            if value not in allowed:
                raise ValueError(f"invalid {key}: {value!r}")
            text = value
        parts.append(f"{key}={text}")
    return _TYPE_NAMES[type(ty)] + "<" + ", ".join(parts) + ">"


def _fits_int(value: int, width: int) -> bool:
    return -(1 << (width - 1)) <= value < 1 << width


def _int_number(value: int, width: int) -> str:
    text = _int(value)
    if not _fits_int(value, width):
        raise ValueError(f"integer attribute does not fit i{width}")
    return text


def _int_attr(value: int, width: int) -> str:
    return f"{_int_number(value, width)} : i{width}"


def _attr(value, key=None, op=None) -> str:
    if op is not None and key in _NUMERIC_FIELDS:
        return _float(value)
    if op is not None and key in _I32_ATTRS:
        return _int_attr(value, 32)
    if dtype := _DENSE_ATTRS.get((op, key)):
        element = _float_number if dtype == "f64" else lambda v: _int_number(v, 64)
        items = ", ".join(map(element, value))
        return f"dense<[{items}]> : tensor<{len(value)}x{dtype}>"
    if isinstance(value, str):
        return _symbol(value) if key == "callee" and op == "fhe.custom_call" else _quote(value)
    if isinstance(value, bytes) and key == "data" and op == "fhe.const_raw":
        return _quote(value.hex())
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return _float(value)
    if isinstance(value, int):
        return _int_attr(value, 64)
    if isinstance(value, (tuple, list)):
        if op is not None and key in _BASIS_ATTRS:
            return _basis(value)
        return "[" + ", ".join(map(_attr, value)) + "]"
    if isinstance(value, dict):
        text = _attr_dict(value)
        if op == 'fhe.region' and key == 'contract':
            return '#fhe.region_contract<' + text + '>'
        return text
    raise TypeError(f"unsupported attribute {key!r}: {value!r}")


def _attr_dict(attrs: dict, op: str | None = None) -> str:
    entries = []
    for key, value in sorted(attrs.items()):
        name = key if re.fullmatch(_SYMBOL, key) else _quote(key)
        entries.append(f"{name} = {_attr(value, key, op)}")
    return "{" + ", ".join(entries) + "}"


def print_mlir(program: Program) -> str:
    """Print one module containing a single-block function with generic ops.

    Source-only ``fhe.const_raw`` paths and inline bytes are preserved as attrs.
    Disk artifacts use ``rns.raw_ref`` instead; a content cache should replace
    the source attrs with independently established raw content identities.
    """
    top_ids = [v.id for v in program.args] + [v.id for op in program.ops for v in op.results]
    if any(type(i) is not int or i < 0 for i in top_ids):
        raise ValueError('invalid SSA definition ID')
    next_id = max(top_ids, default=-1) + 1

    def types(values):
        return "(" + ", ".join(type_str(v.type) for v in values) + ")"

    def scoped(p, indent, *, region=False, ancestors=()):
        if id(p) in ancestors:
            raise ValueError('recursive fhe.region')
        seen_values, seen_ids = {}, set()

        def define(v):
            nonlocal next_id
            if type(v.id) is not int or v.id < 0 or v.id in seen_ids:
                raise ValueError(f"invalid or duplicate SSA id {v.id!r}")
            seen_ids.add(v.id)
            seen_values[v] = f'%{next_id if region else v.id}'
            next_id += region
            return seen_values[v]

        def use(v):
            if v not in seen_values:
                raise ValueError(f"undefined SSA operand %{v.id}")
            return seen_values[v]

        def generic(name, operands, results, attrs):
            if not re.fullmatch(_OP_NAME, name):
                raise ValueError(f"invalid operation name: {name!r}")
            inputs = ", ".join(map(use, operands))
            result_names = ", ".join(map(define, results))
            lhs = result_names + " = " if result_names else ""
            body_text = ''
            if name == 'fhe.region':
                attrs = dict(attrs)
                body = attrs.pop('body')
                if type(body) is not Program:
                    raise ValueError('fhe.region must contain an isolated Program')
                args, lines = scoped(body, indent + '    ', region=True, ancestors=(*ancestors, id(p)))
                label = f'^bb0({args}):' if args else '^bb0:'
                body_text = ' ({\n' + indent + '  ' + label + '\n' + '\n'.join(lines) + '\n' + indent + '})'
            attributes = " " + _attr_dict(attrs, name) if attrs else ""
            return f"{indent}{lhs}{_quote(name)}({inputs}){body_text}{attributes} : {types(operands)} -> {types(results)}"

        args = ", ".join(f"{define(v)}: {type_str(v.type)}" for v in p.args)
        lines = []
        for op in p.ops:
            if op.name in ('func.return', 'fhe.yield'):
                raise ValueError('terminators must be expressed through Program.returns')
            lines.append(generic(op.name, op.operands, op.results, op.attrs))
        lines.append(generic('fhe.yield' if region else 'func.return', p.returns, (), {}))
        return args, lines

    args, lines = scoped(program, '    ')
    output = " -> " + types(program.returns) if program.returns else ""
    return "\n".join(["module {", f"  func.func {_symbol(program.name)}({args}){output} {{", *lines, "  }", "}", ""])


_TOKEN = re.compile(
    rf"\s+|//[^\n]*|{_TENSOR}|{_QUOTED}|{_SYMBOL_REF}|{_SSA}|->|[{{}}()\[\]<>,:=?]|"
    rf"\^bb0|[!#]?{_SYMBOL}|{_FLOAT}|{_INT}"
)


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.start = 0
        self.token = ""
        self.values: dict[int, Value] = {}
        self._advance()

    def fail(self, message):
        line = self.text.count("\n", 0, self.start) + 1
        col = self.start - self.text.rfind("\n", 0, self.start)
        raise ValueError(f"{line}:{col}: {message}")

    def _advance(self):
        while self.pos < len(self.text):
            self.start = self.pos
            match = _TOKEN.match(self.text, self.pos)
            if not match:
                self.fail(f"unexpected character {self.text[self.pos]!r}")
            self.pos = match.end()
            token = match[0]
            if not token.isspace() and not token.startswith("//"):
                self.token = token
                return
        self.start = self.pos
        self.token = ""

    def accept(self, token):
        if self.token == token:
            self._advance()
            return True
        return False

    def expect(self, token):
        if not self.accept(token):
            self.fail(f"expected {token!r}, got {self.token!r}")

    def match(self, pattern, what):
        token = self.token
        if not re.fullmatch(pattern, token):
            self.fail(f"expected {what}, got {token!r}")
        self._advance()
        return token

    def string(self):
        return _unquote(self.match(_QUOTED, "a quoted string"))

    def symbol(self):
        name = self.match(_SYMBOL_REF, "a symbol reference")[1:]
        return _unquote(name) if name.startswith('"') else name

    def number(self):
        return int(self.match(_INT, "an integer"))

    def float_number(self):
        value = float(self.match(_FLOAT, "a decimal f64"))
        if not math.isfinite(value):
            self.fail("expected a finite f64")
        return value

    def float_attr(self):
        value = self.float_number()
        self.expect(":")
        self.expect("f64")
        return value

    def comma_list(self, close, item):
        values = []
        if not self.accept(close):
            values.append(item())
            while self.accept(","):
                values.append(item())
            self.expect(close)
        return tuple(values)

    def int_list(self):
        self.expect("[")
        return self.comma_list("]", self.number)

    def basis(self):
        self.expect("#rns.basis")
        self.expect("<")
        self.expect("ids")
        self.expect("=")
        value = self.int_list()
        self.expect(">")
        return value

    def type(self):
        if self.accept("none"):
            return None
        match = _TENSOR_RE.fullmatch(self.token)
        if match:
            self._advance()
            return Tensor(tuple(map(int, re.findall(r"[0-9]+", match["dims"]))), match["dtype"])
        name = self.token
        if name not in _DIALECT_TYPES:
            self.fail(f"unsupported type {name!r}")
        cls = _DIALECT_TYPES[name]
        keys = {f.name for f in fields(cls)}
        self._advance()
        self.expect("<")
        values = dict(self.comma_list(">", lambda: self.type_field(cls, keys)))
        missing = keys - ({"galois_elt"} if cls is RnsEVK else set())
        if missing:
            self.fail(f"missing {name} fields: {', '.join(sorted(missing))}")
        if cls is RnsEVK:
            values.setdefault("galois_elt", None)
        return cls(**values)

    def type_field(self, cls, keys):
        key = self.match(_SYMBOL, "a type field name")
        if key not in keys:
            self.fail(f"unexpected or duplicate {_TYPE_NAMES[cls]} field {key!r}")
        keys.remove(key)
        self.expect("=")
        if cls in (FheCT, FhePT) and key in ("level", "scale") and self.accept("?"):
            value = None
        elif key in ("ctx", "keyset"):
            value = self.symbol()
        elif key == "basis":
            value = self.basis()
        elif key == "scale":
            value = self.float_attr()
        elif key in ("src", "dst"):
            value = self.string()
        elif key in ("level", "ncomp", "galois_elt"):
            value = self.number()
        elif key == "active_digits":
            value = self.int_list()
        else:
            choices = "coeff|ntt" if key == "domain" else "relin|rot|conj"
            value = self.match(choices, choices)
        return key, value

    def types(self):
        self.expect("(")
        return self.comma_list(")", self.type)

    def attr(self, key=None, op=None):
        if op == 'fhe.region' and key == 'contract':
            self.expect('#fhe.region_contract')
            self.expect('<')
            data = self.attr_dict()
            self.expect('>')
            return data
        if op is not None and key in _NUMERIC_FIELDS:
            return self.float_attr()
        if op is not None and key in _I32_ATTRS:
            return self.int_attr("i32")
        if dtype := _DENSE_ATTRS.get((op, key)):
            self.expect("dense")
            self.expect("<")
            self.expect("[")
            values = self.comma_list("]", self.float_number if dtype == "f64" else self.number)
            self.expect(">")
            self.expect(":")
            if self.type() != Tensor((len(values),), dtype):
                self.fail(f"dense {key} does not match its tensor type")
            if dtype == "i64" and any(not _fits_int(x, 64) for x in values):
                self.fail(f"dense {key} element does not fit i64")
            return values
        if key == "callee" and op == "fhe.custom_call":
            return self.symbol()
        if self.token == "#rns.basis" and op is not None and key in _BASIS_ATTRS:
            return self.basis()
        if self.token.startswith('"'):
            value = self.string()
            if key == "data" and op == "fhe.const_raw":
                try:
                    data = bytes.fromhex(value)
                except ValueError:
                    self.fail("fhe.const_raw data must be a hex-encoded byte string")
                if len(data) * 2 != len(value):
                    self.fail("fhe.const_raw hex data must not contain whitespace")
                return data
            return value
        if self.accept("true"):
            return True
        if self.accept("false"):
            return False
        if self.accept("["):
            return self.comma_list("]", self.attr)
        if self.token == "{":
            return self.attr_dict()
        if re.fullmatch(_FLOAT, self.token):
            return self.float_attr()
        return self.int_attr("i64")

    def int_attr(self, ty):
        value = self.number()
        self.expect(":")
        self.expect(ty)
        if not _fits_int(value, int(ty[1:])):
            self.fail(f"integer attribute does not fit {ty}")
        return value

    def attr_dict(self, op=None):
        attrs = {}

        def entry():
            key = self.string() if self.token.startswith('"') else self.match(_SYMBOL, "an attribute name")
            if key in attrs:
                self.fail(f"duplicate attribute {key!r}")
            self.expect("=")
            attrs[key] = self.attr(key, op)

        self.expect("{")
        self.comma_list("}", entry)
        return attrs

    def ssa_id(self):
        return int(self.match(_SSA, "a numeric SSA id")[1:])

    def define(self, id_, ty):
        if id_ in self.values:
            self.fail(f"duplicate SSA id %{id_}")
        value = self.values[id_] = Value(id_, ty)
        return value

    def use(self):
        id_ = self.ssa_id()
        if id_ not in self.values:
            self.fail(f"undefined SSA operand %{id_}")
        return self.values[id_]

    def arg(self):
        id_ = self.ssa_id()
        self.expect(":")
        return self.define(id_, self.type())

    def program(self):
        self.expect("module")
        self.expect("{")
        self.expect("func.func")
        name = self.symbol()
        self.expect("(")
        args = self.comma_list(")", self.arg)
        if self.accept("->"):
            expected_returns = self.types() if self.token == "(" else (self.type(),)
        else:
            expected_returns = ()
        self.expect("{")
        ops, output = self.block('func.return')
        if tuple(v.type for v in output) != expected_returns:
            self.fail('invalid function result types')
        self.expect('}')
        self.expect('}')
        if self.token:
            self.fail('unexpected text after module')
        return Program(name, args, ops, output)

    def region(self):
        self.expect('(')
        self.expect('{')
        self.expect('^bb0')
        outer, self.values = self.values, {}
        try:
            args = self.comma_list(')', self.arg) if self.accept('(') else ()
            self.expect(':')
            ops, output = self.block('fhe.yield')
            self.expect('}')
            self.expect(')')
            return Program('region_body', args, ops, output)
        finally:
            self.values = outer

    def block(self, terminator):
        ops = []
        while True:
            ids = []
            if self.token.startswith("%"):
                ids.append(self.ssa_id())
                while self.accept(","):
                    ids.append(self.ssa_id())
                self.expect("=")
            op = self.string()
            if not re.fullmatch(_OP_NAME, op):
                self.fail(f"invalid operation name {op!r}")
            self.expect("(")
            operands = self.comma_list(")", self.use)
            body = self.region() if op == 'fhe.region' else None
            attrs = self.attr_dict(op) if self.token == "{" else {}
            if body is not None:
                if 'body' in attrs or tuple(x.type for x in body.args) != tuple(x.type for x in operands):
                    self.fail('fhe.region argument types must match its isolated block')
                attrs['body'] = body
            self.expect(":")
            if self.types() != tuple(v.type for v in operands):
                self.fail(f"operand types do not match SSA definitions for {op}")
            self.expect("->")
            result_types = self.types() if self.token == "(" else (self.type(),)
            if len(ids) != len(result_types):
                self.fail(f"result count does not match type signature for {op}")
            if op in ('func.return', 'fhe.yield'):
                if op != terminator or ids or attrs:
                    self.fail(f'invalid terminator {op}')
                return tuple(ops), operands
            if body is not None and tuple(v.type for v in body.returns) != result_types:
                self.fail('fhe.region result types must match its yield')
            results = tuple(self.define(id_, ty) for id_, ty in zip(ids, result_types))
            ops.append(Op(op, operands, results, attrs))


def parse_mlir(text: str) -> Program:
    """Read the supported generic MLIR subset; reject malformed SSA or syntax.

    MLIR arrays have no Python list/tuple distinction and decode to tuples.
    """
    return _Parser(text).program()
