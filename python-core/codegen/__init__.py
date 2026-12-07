"""Offline native codegen for the structured Stage 2 pointwise executable body.

Bindings are ordered inputs (RO), then results (RW). Buffers are contiguous
[batch, component, limb, coefficient] in the executable's ordered basis.
Dispatch constants are the modulus values in that same order. The caller
resolves prime IDs from its verified catalog and supplies the physical extent.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from ..cache import canonical_json, kernel_key

ABI_VERSION = 1
FORMAT_BITS = {"canonical_u32_le": 32, "canonical_u64_le": 64}
_ARITY = dict(poly_add=2, poly_sub=2, poly_neg=1, poly_mul=2, poly_madd=3, mod_reduce=1)
_U64_MAX = 2**64 - 1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _uint(x, maximum, minimum=0):
    return type(x) is int and minimum <= x <= maximum


def _entry_name(name):
    return isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is not None


def _dims(xyz, limits=(2**32 - 1,) * 3, *, variable=False):
    return (type(xyz) in (list, tuple) and len(xyz) == 3
            and (all(_uint(x, limit, 1) for x, limit in zip(xyz, limits))
                 or (variable and all(_uint(x, 0) for x in xyz))))


def _pairs(pairs, access):
    result = []
    for pair in pairs:
        _require(isinstance(pair, (list, tuple)) and len(pair) == 2
                 and all(_uint(i, min(65535, len(access) - 1)) for i in pair)
                 and tuple(access[i] for i in pair) == ("RO", "RW"),
                 "invalid in_place_pairs: expected (RO, RW) binding indices")
        result.append(tuple(pair))
    _require(len(set(result)) == len(result), "duplicate in_place_pairs")
    return tuple(result)


def _validate_spans(spans, access, alignment, min_lengths, pairs):
    # Spans are resolved absolute addresses and byte lengths, not relative offsets.
    _require(len(spans) == len(access), "wrong number of binding spans")
    for (addr, size), align, minimum in zip(spans, alignment, min_lengths):
        _require(_uint(addr, _U64_MAX, 1) and _uint(size, _U64_MAX - addr, minimum),
                 "invalid binding span or byte length")
        _require(addr % align == 0, "misaligned binding span")
    allowed = set(pairs)
    for i, (addr, size) in enumerate(spans):
        for j, (other, length) in enumerate(spans[:i]):
            if access[i] == access[j] == "RO" or not size or not length:
                continue
            if addr < other + length and other < addr + size:
                _require((addr, size) == (other, length) and ((i, j) in allowed or (j, i) in allowed),
                         "forbidden binding overlap (only declared identical spans may alias)")


@dataclass(frozen=True)
class PointwiseKernel:
    """Validated specialization of one entry from ``FlowProgram.executables``."""

    entry_name: str
    domain: str
    basis: tuple
    binding_format: str
    input_count: int
    steps: tuple
    results: tuple
    degree: int
    elements: int
    grid: tuple
    block: tuple
    in_place_pairs: tuple = ()

    @classmethod
    def from_flow(cls, executable, launch, *, degree, elements=None, in_place_pairs=()):
        """Use the body from fuse_pointwise and the matching flow.dispatch attrs.

        ``elements`` is the number of residue words per binding, defaulting to
        one polynomial. Same-width mod_reduce accepts an unreduced word; mixed
        storage widths are not part of this fused executable representation.
        """
        _require(type(launch.get("smem")) is int and launch["smem"] == 0,
                 "pointwise launch requires explicit zero dynamic shared memory")
        basis = tuple(executable["basis"])
        _require(tuple(launch.get("basis", basis)) == basis and all(
            launch.get(field, executable[field]) == executable[field]
            for field in ("entry", "domain", "binding_format")), "dispatch does not match its pointwise executable")
        return cls(executable["entry"], executable["domain"], basis, executable["binding_format"],
                   executable["input_count"],
                   tuple((s["op"], tuple(s["inputs"]), s["result"]) for s in executable["steps"]),
                   tuple(executable["results"]), degree,
                   degree * len(basis) if elements is None else elements,
                   tuple(launch["grid"]), tuple(launch["block"]), tuple(in_place_pairs))

    def __post_init__(self):
        _require(_entry_name(self.entry_name), "invalid executable entry name")
        _require(self.binding_format in FORMAT_BITS, "unsupported pointwise binding_format")
        _require(self.domain in ("coeff", "ntt") and self.basis
                 and all(type(p) in (str, int) for p in self.basis)
                 and len(set(self.basis)) == len(self.basis), "invalid ordered RNS basis or domain")
        _require(_uint(self.degree, _U64_MAX, 2) and not self.degree & (self.degree - 1)
                 and _uint(self.elements, _U64_MAX // (self.bits // 8), 1)
                 and self.elements % (self.degree * len(self.basis)) == 0, "invalid RNS extent")
        _require(_dims(self.grid) and _dims(self.block)
                 and self.elements <= prod(self.grid) * prod(self.block) <= _U64_MAX,
                 "invalid launch dimensions or insufficient coverage")
        _require(_uint(self.input_count, 65535, 1) and self.steps and self.results
                 and self.input_count + len(self.results) <= 65536, "invalid binding count or empty body")
        for i, (op, inputs, result) in enumerate(self.steps, self.input_count):
            _require(op in _ARITY and len(inputs) == _ARITY[op]
                     and all(_uint(v, i - 1) for v in inputs) and type(result) is int and result == i,
                     "invalid pointwise SSA step")
            _require(op not in ("poly_mul", "poly_madd") or self.domain == "ntt",
                     "polynomial multiplication requires NTT domain")
        _require(all(_uint(v, self.input_count + len(self.steps) - 1, self.input_count) for v in self.results)
                 and len(set(self.results)) == len(self.results), "invalid executable results")
        object.__setattr__(self, "in_place_pairs", _pairs(self.in_place_pairs, self.access))

    @property
    def bits(self):
        return FORMAT_BITS[self.binding_format]

    @property
    def byte_length(self):
        return self.elements * (self.bits // 8)

    @property
    def access(self):
        return ("RO",) * self.input_count + ("RW",) * len(self.results)

    def lane_code(self, indent):
        # Read every input before any store, including when an output aliases an input.
        word = f"uint{self.bits}_t"
        lines = [f"uint64_t v{k} = ((const {word}*)binding_{k})[i];" for k in range(self.input_count)]
        for op, args, result in self.steps:
            a, *rest = (f"v{k}" for k in args)
            # Only external words can be unreduced. Helpers consume canonical operands.
            if op != "mod_reduce":
                a, *rest = (f"hefra_reduce(v{k}, m)" if k < self.input_count else f"v{k}" for k in args)
            if op == "mod_reduce":
                expr = f"hefra_reduce({a}, m)"
            elif op == "poly_neg":
                expr = f"hefra_sub(0, {a}, m)"
            elif op == "poly_madd":
                b, c = rest
                expr = f"hefra_add(hefra_mul({a}, {b}, m), {c}, m)"
            else:
                expr = f"hefra_{op[5:]}({a}, {rest[0]}, m)"
            lines.append(f"uint64_t v{result} = {expr};")
        lines.extend(f"(({word}*)binding_{k})[i] = ({word})v{v};"
                     for k, v in enumerate(self.results, self.input_count))
        return "\n".join(indent + line for line in lines)


def _arithmetic(qualifier, multiply):
    return f"""{qualifier} uint64_t hefra_reduce(uint64_t a, uint64_t m) {{
  return a < m ? a : a % m;
}}
{qualifier} uint64_t hefra_add(uint64_t a, uint64_t b, uint64_t m) {{
  return a >= m - b ? a - (m - b) : a + b;
}}
{qualifier} uint64_t hefra_sub(uint64_t a, uint64_t b, uint64_t m) {{
  return a >= b ? a - b : m - (b - a);
}}
{qualifier} uint64_t hefra_mul(uint64_t a, uint64_t b, uint64_t m) {{
{multiply}
}}
"""


def _compiler(name):
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"offline compiler not found: {name}")
    return Path(path).absolute()


def _run(args, **kwargs):
    result = subprocess.run(args, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout.strip()


def _cache_key(kernel, *, source, alignment, triple, isa, sm, options, toolchain, profile):
    return kernel_key(dispatch_abi_version=ABI_VERSION, executable_ir=canonical_json(asdict(kernel)),
                      bindings=dict(access=kernel.access, min_align=alignment, min_byte_length=kernel.byte_length,
                                    constant_count=len(kernel.basis)), aliasing=kernel.in_place_pairs,
                      binding_format=kernel.binding_format, launch=dict(grid=kernel.grid, block=kernel.block, smem=0),
                      triple=triple, isa=isa, sm=sm, feature_flags=(),
                      codegen_options=dict(source_sha256=sha256(source.encode()).hexdigest(), **options),
                      toolchain_fingerprint=toolchain, build_profile=profile)


def _cached_build(cache_dir, key, files, build):
    """Publish a complete, read-only artifact directory into a trusted local cache."""
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / key
    if not target.exists():
        with TemporaryDirectory(dir=root, prefix=".native-") as tmp:
            output = Path(tmp) / "artifact"
            output.mkdir()
            build(Path(tmp), output)
            for name in files:
                (output / name).chmod(0o444)
            try:
                output.rename(target)
            except OSError:
                # Another writer may have published the same content identity.
                if not target.is_dir():
                    raise
    paths = tuple(target / name for name in files)
    _require(not target.is_symlink() and all(p.is_file() and not p.is_symlink() for p in paths),
             "incomplete or invalid native cache entry")
    return paths
