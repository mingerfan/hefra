"""Trace CKKS arithmetic directly into registered MLIR ops.

SSA values live in the current insertion block. File paths and literal slot
payloads live only in the raw-source table returned alongside the module.
Host orchestration is a separate, inert contract, not executable FHE IR.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from concurrent.futures import wait
from dataclasses import dataclass, field
from functools import update_wrapper
from hashlib import file_digest, sha256 as _sha256
from inspect import Parameter, isasyncgenfunction, iscoroutinefunction, isgeneratorfunction, signature
from itertools import batched
import json
import math
from operator import index
import os
from pathlib import Path
import re
import stat
from typing import get_type_hints

import numpy as np

from ..cache import PackWriter
from ..mlir import create_context, dialect_module, inspect_type, ir

__all__ = ['fhe', 'fhe_func', 'FheFunction', 'Ciphertext', 'Plaintext',
           'host', 'host_pipeline', 'HostPipeline']


# Used by both host orchestration and native custom contracts. Keeping these
# here also lets a standalone DSL trace avoid initializing the compiler package.
_LOGICAL_ID = re.compile(r'[A-Za-z_][A-Za-z0-9_.@-]*\Z')
_PHYSICAL_KEY = re.compile(r'(^|[_.-])(device|gpu[0-9]*|cuda|cpu|sm[0-9]*|path|file|binding_format|residue_format|binary|kernel|layout)([_.-]|$)')


def logical_id(value):
    return (type(value) is str and _LOGICAL_ID.fullmatch(value) is not None
            and not value.lower().endswith(('.py', '.cubin', '.so', '.dll', '.bin', '.cpp')))


def logical_data(value):
    if type(value) is dict:
        return all(logical_id(k) and not _PHYSICAL_KEY.search(k.lower()) and logical_data(v) for k, v in value.items())
    if type(value) in (list, tuple):
        return all(map(logical_data, value))
    if type(value) is str:
        return logical_id(value)
    return type(value) is bool or (type(value) is int and -(1 << 63) <= value < 1 << 63) or (
        type(value) is float and math.isfinite(value))


@dataclass
class _Trace:
    logN: int
    stat_index: object
    store: object
    sources: dict[str, bytes | Path] = field(default_factory=dict)
    digests: dict[str, str] = field(default_factory=dict)
    literal_id: int = 0
    region_depth: int = 0
    prepared: dict = field(default_factory=dict)
    manual: bool = False
    inferred: set | None = None
    range_edges: dict | None = None

    @property
    def raw_batch(self):
        return self.store._raw_batch if isinstance(self.store, PackWriter) else None

    @property
    def slots(self):
        return 1 << (self.logN - 1)


_current = ContextVar('hefra_native_trace', default=None)
_scope = ContextVar('hefra_native_block', default=None)
_host_current = ContextVar('hefra_native_host', default=None)


def _trace():
    trace = _current.get()
    if trace is None:
        raise RuntimeError('expected an active @fhe_func trace')
    return trace


def _i32(value):
    n = index(value)
    if not -(1 << 31) <= n < 1 << 31:
        raise ValueError('value outside i32 range')
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), n)


def _encoded(kind, ctx='ctx0', *, keyset='ks0', ncomp=2, level=None, scale=None):
    fields = [f'ctx={ir.FlatSymbolRefAttr.get(ctx)}']
    if kind == 'ct':
        fields += [f'keyset={ir.FlatSymbolRefAttr.get(keyset)}', f'ncomp={ncomp}']
    if level is not None:
        fields.append(f'level={index(level)}')
    if scale is not None:
        fields.append(f'scale={ir.FloatAttr.get_f64(float(scale))}')
    return ir.Type.parse(f'!fhe.{kind}<{", ".join(fields)}>')


def _slots_type(shape):
    return ir.RankedTensorType.get(shape, ir.F64Type.get())


def _attr(value):
    # Only reached for checked logical parameters and f64 domains.
    if type(value) is dict:
        return ir.DictAttr.get({k: _attr(v) for k, v in value.items()})
    if type(value) in (list, tuple):
        return ir.ArrayAttr.get([_attr(v) for v in value])
    if type(value) is str:
        return ir.StringAttr.get(value)
    if type(value) is bool:
        return ir.BoolAttr.get(value)
    if type(value) is int:
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
    return ir.FloatAttr.get_f64(value)


def _file_digest(path, size, trace):
    if trace.stat_index is not None:
        return trace.stat_index.digest(path, store=trace.store, expected_size=size)

    return _snapshot_raw(path, size, trace.store)


def _snapshot_raw(path, size, store):
    # No persistent index: one pass on one regular-file descriptor. Do not
    # pair a digest from one observation with the size of a different file.
    flags = os.O_RDONLY | os.O_NONBLOCK
    if store is not None:
        flags |= os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags), 'rb') as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != size:
            raise ValueError('raw source must be a regular file matching the declared byte length')
        digest = file_digest(f, 'sha256').hexdigest() if store is None else store.put(f, expected_size=size)
        after = os.fstat(f.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('raw source changed while tracing')
        return digest


def _op(name, operands, results, attrs=None, **kw):
    if _host_current.get() is not None and _current.get() is None:
        raise TypeError('FHE ops in a host pipeline must be inside an @fhe_func')
    return ir.Operation.create('fhe.' + name, operands=operands, results=results, attributes=attrs or {}, **kw)


class _Symbolic:
    __slots__ = ('value', '_scope')
    __array_priority__ = 1000

    def __init__(self, value):
        self.value, self._scope = value, _scope.get()

    def __bool__(self):
        raise TypeError('a symbolic FHE value has no Python truth value')

    def _compare(self, other):
        raise TypeError('symbolic FHE values cannot be compared')

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _compare


def _value(x):
    if not isinstance(x, _Symbolic):
        raise TypeError('expected a symbolic FHE value')
    if x._scope is not _scope.get():
        raise ValueError('captured SSA value from outside the current trace block')
    return x.value


class Ciphertext(_Symbolic):
    """A ciphertext SSA value, also usable with a manually set insertion point."""

    __slots__ = ()

    def __add__(self, other):
        return fhe.add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return fhe.sub(self, other)

    def __rsub__(self, other):
        return fhe.add(-self, other)

    def __mul__(self, other):
        return fhe.mul(self, other)

    __rmul__ = __mul__

    def __neg__(self):
        return fhe.neg(self)

    def __pow__(self, exponent):
        n = index(exponent)
        if n <= 0:
            raise ValueError('ciphertext powers require a positive integer')
        factor, result = self, None
        while n:
            if n & 1:
                result = factor if result is None else result * factor
            n >>= 1
            if n:
                factor = fhe.square(factor)
        return result


class _Product(Ciphertext):
    """A real ct3 SSA result; explicit management ops may consume it as-is."""

    __slots__ = ('normalized',)

    def __init__(self, value):
        super().__init__(value)
        self.normalized = None


class Plaintext(_Symbolic):
    """A raw slot tensor (at function entry) or the result of fhe.encode."""

    __slots__ = ()


def _ct_info(x):
    if isinstance(x, Ciphertext):
        info = inspect_type(_value(x).type)
        if info is not None and info['kind'] == 'fhe.ct':
            return info
    raise TypeError('expected a symbolic ciphertext')


def _math(name, x, *others, ncomp=None, attrs=None, preserve=False):
    info = _ct_info(x)
    ty = x.value.type if preserve else _encoded('ct', info['ctx'], keyset=info['keyset'],
                                               ncomp=info['ncomp'] if ncomp is None else ncomp)
    wrap = _Product if name in ('mul', 'square') else Ciphertext
    return wrap(_op(name, [_value(v) for v in (x, *others)], [ty], attrs).result)


def _ordinary(x):
    # Source math sees a normal ciphertext after a product. Materialize its
    # management chain once, on first use; explicit relin/rescale consume the
    # ct3 directly. This keeps even chained products verifiable *before*
    # planning, without assigning a guessed level or scale.
    if isinstance(x, _Product):
        _value(x)  # Check region isolation even on a memo hit.
        trace = _current.get()
        if trace is not None and trace.manual:
            return x
        if x.normalized is None:
            reduced = fhe.relin(x)
            x.normalized = fhe.rescale_next(reduced)
            if trace is not None and trace.inferred is not None:
                trace.inferred.update((reduced.value.owner, x.normalized.value.owner))
        return x.normalized
    return x


def _ct2(x):
    x = _ordinary(x)
    if _ct_info(x)['ncomp'] == 2:
        return x
    trace = _current.get()
    if trace is not None and trace.manual:
        raise ValueError('strict scale: CT2 consumer requires an explicit fhe.relin')
    result = fhe.relin(x)
    if trace is not None and trace.inferred is not None:
        trace.inferred.add(result.value.owner)
    return result


def _literal_array(x):
    if not isinstance(x, (int, float, np.integer, np.floating, list, tuple, np.ndarray)):
        raise TypeError('expected real scalar or slot array')
    trace = _trace()
    a = np.asarray(x)
    if a.dtype.kind not in 'iuf':
        raise TypeError('raw slots must be real numbers')
    a = np.asarray(a, dtype='<f8')
    if a.ndim == 0:
        a = np.broadcast_to(a, (trace.slots,))
    if a.ndim != 1 or not 0 < a.size <= trace.slots:
        raise ValueError('slot array must be one dimensional and fit the selected ring')
    return a


def _literal_digest(data):
    return _sha256(data).hexdigest()


def _prepared(data):
    trace = _current.get()
    entry = trace.prepared.get(id(data)) if trace is not None else None
    if entry is not None and entry[0] is data and entry[1] is _scope.get():
        return entry[2]
    return None


def _as_raw(x):
    if isinstance(x, Plaintext):
        if isinstance(_value(x).type, ir.RankedTensorType):
            return x
        raise TypeError('cannot encode an already encoded plaintext')
    if type(x) is bytes and _prepared(x) is not None:
        data, shape = x, (len(x) // 8,)
    else:
        a = _literal_array(x)
        data, shape = a.tobytes(), a.shape
    trace = _trace()
    while (name := f'literal_{trace.literal_id}') in trace.sources:
        trace.literal_id += 1
    trace.literal_id += 1
    return fhe.const_raw(name, data=data, shape=shape)


def _plain(name, ct, other):
    ct = _ordinary(ct)
    ctx = _ct_info(ct)['ctx']
    if not (isinstance(other, Plaintext) and not isinstance(_value(other).type, ir.RankedTensorType)):
        other = fhe.encode(other, ctx=ctx)
    return _math(name + '_plain', ct, other)


def _binary(name, lhs, rhs):
    lhs, rhs = _ordinary(lhs), _ordinary(rhs)
    info = _ct_info(lhs)
    if not isinstance(rhs, Ciphertext):
        return _plain(name, lhs, rhs)
    rhs_info = _ct_info(rhs)
    if name == 'mul':
        if lhs.value == rhs.value:
            return fhe.square(lhs)
        return _math(name, _ct2(lhs), _ct2(rhs), ncomp=3)
    # Keep the exact concrete types for the original S0 insertion-point API.
    return _math(name, lhs, rhs, ncomp=max(info['ncomp'], rhs_info['ncomp']),
                 preserve=_current.get() is None and lhs.value.type == rhs.value.type)


def _domain(domain):
    try:
        lo, hi = map(float, domain)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('domain needs two finite increasing endpoints') from None
    if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
        raise ValueError('domain needs two finite increasing endpoints')
    return lo, hi


def _params(params):
    if params is None:
        return {}
    if type(params) is not dict or not logical_data(params):
        raise ValueError('expected a dictionary of inert logical parameters')
    return {'params': _attr(params)}


def _results(result):
    xs = result if isinstance(result, (tuple, list)) else (result,)
    # Leave unconsumed ct3 products for the scale planner. If the expression
    # already has a normal math use, share that use's management chain.
    return [x.normalized if isinstance(x, _Product) and x.normalized is not None else x for x in xs]


def _wrap(value):
    info = inspect_type(value.type)
    if info is not None and info['kind'] == 'fhe.ct':
        return Ciphertext(value)
    return Plaintext(value)


def _pack(xs):
    xs = tuple(xs)
    return xs[0] if len(xs) == 1 else xs


class _Fhe:
    Ciphertext = Ciphertext
    Plaintext = Plaintext

    @staticmethod
    def _prepare_literals(rows):
        """Look ahead only in a pure producer of (*metadata, real slots) rows.

        Snapshot each value before advancing the producer. Only immutable
        bytes enter workers. No names or ops are reserved in advance:
        normal encode/const_raw calls still emit on the tracing thread.
        """
        trace, scope = _trace(), _scope.get()
        batch = trace.raw_batch
        count = min(32, batch.limits.memory_bytes // (8 * trace.slots + 256)) if batch else 0
        if count < 2 or trace.slots < 256:  # hashlib retains the GIL below 2048 bytes
            yield from rows
            return

        failure = None

        def snapshots():
            nonlocal failure
            try:
                for row in rows:
                    yield row[:-1], _literal_array(row[-1]).tobytes()
            except Exception as exc:
                # A later bad mask must not hide an earlier DSL diagnostic.
                failure = exc

        for window in batched(snapshots(), count):
            # Finish all hashes before an op can flush a shard batch. Inspect
            # each result only when its own source position is reached.
            hashes = [batch.executor.submit(_literal_digest, data) for _, data in window]
            wait(hashes)
            for (metadata, data), future in zip(window, hashes, strict=True):
                digest = future.result()
                if trace is not _current.get() or scope is not _scope.get():
                    raise ValueError('prepared literal outside the current trace block')
                # No caller-provided digest or mutable array can identify a
                # prepared value. Expire the exact object as iteration advances.
                trace.prepared[id(data)] = data, scope, digest
                try:
                    yield (*metadata, data)
                finally:
                    del trace.prepared[id(data)]
        if failure is not None:
            raise failure

    @staticmethod
    def const_raw(name, *, path=None, data=None, shape=None, dtype='f64', sha256=None):
        trace = _trace()
        if not logical_id(name) or (path is None) == (data is None):
            raise ValueError('const_raw requires a logical raw_id and exactly one of path= or data=')
        shape = (trace.slots,) if shape is None else tuple(map(index, shape))
        if len(shape) != 1 or not 0 < shape[0] <= trace.slots or dtype != 'f64':
            raise ValueError('raw slots require a nonempty rank-one f64 tensor within the ring capacity')
        size = shape[0] * 8
        store = trace.store
        if sha256 is not None and (type(sha256) is not str or not re.fullmatch('[0-9a-f]{64}', sha256)):
            raise ValueError('expected a 64-lowercase-hex sha256')
        if path is not None:
            if trace.region_depth:
                raise ValueError('an isolated fhe.region may not read an external raw source')
            source = Path(path)
            if sha256 is not None and trace.stat_index is None and store is None:
                # Trace may defer content validation until the immutable store
                # ingests this source. Never declare an absent/wrong-sized file.
                st = source.stat()
                if not stat.S_ISREG(st.st_mode) or st.st_size != size:
                    raise ValueError('raw source type or byte length mismatch')
                digest = sha256
            else:
                digest = _file_digest(source, size, trace)
        else:
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError('data must be a bytes-like object')
            source = bytes(data)
            if len(source) != size:
                raise ValueError('raw data byte length does not match declared type')
            digest = _prepared(source) if sha256 is None else None
            if digest is None:
                digest = _literal_digest(source)
            # A callback can catch a declaration error. Keep its original
            # synchronous put (and physical first occurrence), but never
            # retain rejected data outside the source table in a batch.
            if store is not None and (trace.raw_batch is None or
                                      (sha256 is not None and digest != sha256) or
                                      trace.digests.get(name, digest) != digest):
                store.put_bytes(source, expected_size=size, verified_sha256=digest)
        if sha256 is not None and digest != sha256:
            raise ValueError('raw content does not match declared sha256')
        if trace.digests.setdefault(name, digest) != digest:
            raise ValueError(f'conflicting raw sources for {name!r}')
        trace.sources.setdefault(name, source)
        if path is None and trace.raw_batch is not None:
            store._stage_literal(source, digest)
        attrs = dict(raw_id=ir.StringAttr.get(name), sha256=ir.StringAttr.get(digest),
                     shape=ir.DenseI64ArrayAttr.get(shape))
        return Plaintext(_op('const_raw', [], [_slots_type(shape)], attrs).result)

    @staticmethod
    def encode(raw, *, level=None, scale=None, ctx='ctx0'):
        raw = _as_raw(raw)
        ty = _encoded('pt', ctx, level=level, scale=scale)
        attrs = {}
        if level is not None:
            attrs['level'] = _i32(level)
        if scale is not None:
            attrs['scale'] = ir.FloatAttr.get_f64(float(scale))
        return Plaintext(_op('encode', [_value(raw)], [ty], attrs).result)

    @staticmethod
    def range_anchor(x, name):
        """Name a ciphertext for a compile_stage1 range hint without emitting an op."""
        _ct_info(x)
        if type(name) is not str or not name:
            raise ValueError('expected a nonempty range anchor name')
        edges = _trace().range_edges
        if edges is not None:
            if name in edges:
                raise ValueError(f'duplicate range anchor {name!r}')
            edges[name] = _value(x)
        return x

    @staticmethod
    def add(lhs, rhs): return _binary('add', lhs, rhs)

    @staticmethod
    def sub(lhs, rhs): return _binary('sub', lhs, rhs)

    @staticmethod
    def mul(lhs, rhs): return _binary('mul', lhs, rhs)

    @staticmethod
    def add_plain(ct, pt): return _plain('add', ct, pt)

    @staticmethod
    def sub_plain(ct, pt): return _plain('sub', ct, pt)

    @staticmethod
    def mul_plain(ct, pt): return _plain('mul', ct, pt)

    @staticmethod
    def square(x): return _math('square', _ct2(x), ncomp=3)

    @staticmethod
    def neg(x): return _math('neg', _ordinary(x), preserve=True)

    @staticmethod
    def rotate(x, step): return _math('rotate', _ct2(x), attrs={'step': _i32(step)})

    @staticmethod
    def conjugate(x): return _math('conjugate', _ct2(x))

    @staticmethod
    def relin(x): return _math('relin', x, ncomp=2)

    @staticmethod
    def rescale_next(x): return _math('rescale_next', x)

    @staticmethod
    def mod_drop(x, target_level): return _math('mod_drop', x, attrs={'target_level': _i32(target_level)})

    @staticmethod
    def reinterpret_scale(x, target_scale):
        return _math('reinterpret_scale', x, attrs={'target_scale': ir.FloatAttr.get_f64(float(target_scale))})

    @staticmethod
    def bootstrap(x, target_level=None, *, real_projection=False):
        """Refresh x, or explicitly refresh Re(x). Stage 1 chooses an omitted level."""
        if isinstance(target_level, bool):
            raise TypeError('bootstrap target_level must be an integer')
        if type(real_projection) is not bool:
            raise TypeError('bootstrap real_projection must be a bool')
        attrs = {} if target_level is None else {'target_level': _i32(target_level)}
        if real_projection:
            attrs['real_projection'] = ir.BoolAttr.get(True)
        return _math('bootstrap', _ct2(x), attrs=attrs)

    @staticmethod
    def region(fn, *operands, depth_cost=0):
        trace = _trace()
        operands = _results(operands)
        args = [_value(x) for x in operands]
        contract = ir.Attribute.parse(f'#fhe.region_contract<depth_cost={index(depth_cost)}, scale_mode="preserve">')
        # The body determines its own result types. Trace it once in a
        # detached region, then transfer the real block, including its yield.
        tmp = _op('region', [], [], {'contract': contract}, regions=1, ip=False)
        block = ir.Block.create_at_start(tmp.regions[0], [v.type for v in args])
        token = _scope.set(block)
        trace.region_depth += 1
        try:
            with ir.InsertionPoint(block):
                formals = (type(x)(v) for x, v in zip(operands, block.arguments, strict=True))
                outputs = _results(fn(*formals))
                if not outputs:
                    raise TypeError('fhe.region must yield symbolic values')
                yielded = [_value(x) for x in outputs]
                _op('yield', yielded, [])
                types = [v.type for v in yielded]
        finally:
            trace.region_depth -= 1
            _scope.reset(token)
        op = _op('region', args, types, {'contract': contract}, regions=1)
        block.append_to(op.regions[0])
        return _pack(type(x)(v) for x, v in zip(outputs, op.results, strict=True))

    @staticmethod
    def poly_eval(x, coeffs, *, basis='monomial', domain=(-1., 1.), normalize_domain=False):
        """Evaluate ascending coefficients on x, or map domain to [-1, 1] first."""
        if type(normalize_domain) is not bool:
            raise TypeError('normalize_domain must be a bool')
        domain = _domain((-1., 1.) if domain is None else domain)
        try:
            coeffs = np.asarray(tuple(map(float, coeffs)), dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise ValueError('expected finite polynomial coefficients') from None
        if not coeffs.size or not np.isfinite(coeffs).all():
            raise ValueError('expected nonempty finite polynomial coefficients')
        x = _ct2(x)
        if normalize_domain:
            lo, hi = domain
            width = hi - lo
            alpha, beta = 2. / width, -(hi + lo) / width
            if not (0. < alpha < math.inf and math.isfinite(beta)):
                raise ValueError('unrepresentable domain normalization coefficients')
            # A constant has no use for the transformed input. Otherwise expose
            # the actual level and encoding costs via ordinary plaintext ops.
            if coeffs[1:].any():
                if alpha != 1.:
                    x = fhe.mul_plain(x, alpha)
                if beta != 0.:
                    x = fhe.add_plain(x, beta)
                domain = (-1., 1.)
        attrs = dict(coeffs=ir.DenseElementsAttr.get(coeffs), basis=ir.StringAttr.get(basis),
                     domain=_attr(domain))
        return _math('poly_eval', x, ncomp=2, attrs=attrs)

    @staticmethod
    def nonlinear(x, *, fn, profile, params=None, domain=None):
        if not logical_id(fn) or not logical_id(profile):
            raise ValueError('expected logical nonlinear recipe identifiers')
        attrs = dict(fn=ir.StringAttr.get(fn), profile=ir.StringAttr.get(profile), **_params(params))
        if domain is not None:
            attrs['domain'] = _attr(_domain(domain))
        return _math('nonlinear', _ct2(x), ncomp=2, attrs=attrs)

    @staticmethod
    def relu(x, *, profile='hefra.relu.composite@1', **kw):
        return fhe.nonlinear(x, fn='hefra.relu@1', profile=profile, **kw)

    @staticmethod
    def gelu(x, *, profile='hefra.gelu.quadratic@1', **kw):
        return fhe.nonlinear(x, fn='hefra.gelu@1', profile=profile, **kw)

    @staticmethod
    def silu(x, *, profile='hefra.silu.quadratic@1', **kw):
        return fhe.nonlinear(x, fn='hefra.silu@1', profile=profile, **kw)

    @staticmethod
    def exp(x, *, profile, **kw): return fhe.nonlinear(x, fn='hefra.exp@1', profile=profile, **kw)

    @staticmethod
    def inv_sqrt(x, *, profile, **kw): return fhe.nonlinear(x, fn='hefra.inv_sqrt@1', profile=profile, **kw)

    @staticmethod
    def custom_call(callee, *args, params=None, result_types=None):
        trace = _trace()
        if trace.region_depth or not logical_id(callee):
            raise ValueError('custom_call requires a logical callee outside isolated regions')
        operands = [_value(x) for x in args]
        if any((inspect_type(v.type) or {}).get('kind') not in ('fhe.ct', 'fhe.pt') for v in operands):
            raise TypeError('expected ciphertext or encoded plaintext custom_call operands')
        if result_types is None:
            ct = next((x for x in args if isinstance(x, Ciphertext)), None)
            info = _ct_info(ct) if ct is not None else {'ctx': 'ctx0', 'keyset': 'ks0'}
            types = [_encoded('ct', info['ctx'], keyset=info['keyset'])]
        else:
            # At a call boundary Plaintext is already encoded. The raw slot
            # tensor spelling is reserved for function arguments/const_raw.
            types = [_encoded('pt') if t is Plaintext else _port(t, trace.slots) for t in result_types]
        kinds = [(inspect_type(t) or {}).get('kind') for t in types]
        if not kinds or not set(kinds) <= {'fhe.ct', 'fhe.pt'}:
            raise TypeError('custom_call results must be ciphertexts or encoded plaintexts')
        attrs = dict(callee=ir.FlatSymbolRefAttr.get(callee), **_params(params))
        results = _op('custom_call', operands, types, attrs).results
        return _pack(Ciphertext(v) if k == 'fhe.ct' else Plaintext(v) for v, k in zip(results, kinds, strict=True))


fhe = _Fhe()


def _port(ty, slots):
    if ty is Ciphertext:
        return _encoded('ct')
    if ty is Plaintext:
        return _slots_type([slots])
    if isinstance(ty, str):
        ty = ir.Type.parse(ty)
    if not isinstance(ty, ir.Type):
        raise TypeError('expected Ciphertext, Plaintext, or a native MLIR port type')
    if ty.context != ir.Context.current:
        ty = ir.Type.parse(str(ty))
    if (inspect_type(ty) or {}).get('kind') in ('fhe.ct', 'fhe.pt'):
        return ty
    if isinstance(ty, ir.RankedTensorType):
        t = ir.RankedTensorType(ty)
        if t.element_type == ir.F64Type.get() and len(t.shape) == 1 and 0 < t.shape[0] <= slots:
            return ty
    raise TypeError('expected a native ciphertext, plaintext, or rank-one f64 slot type')


def _signature(fn):
    if isasyncgenfunction(fn) or iscoroutinefunction(fn) or isgeneratorfunction(fn):
        raise TypeError('tracing requires a synchronous non-generator function')
    sig = signature(fn)
    if any(p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD) for p in sig.parameters.values()):
        raise TypeError('tracing does not support variadic signatures')
    return sig


def _invoke(fn, sig, args):
    pos, kw = [], {}
    for p, v in zip(sig.parameters.values(), args, strict=True):
        if p.kind == Parameter.KEYWORD_ONLY:
            kw[p.name] = v
        else:
            pos.append(v)
    return fn(*pos, **kw)


class FheFunction:
    def __init__(self, fn, *, scheme, logN, input_bounds, input_types, options):
        if not isinstance(scheme, str) or scheme.lower() != 'ckks':
            raise ValueError('only CKKS is supported')
        if isinstance(logN, bool) or index(logN) < 1:
            raise ValueError('logN must be a positive integer')
        update_wrapper(self, fn, updated=())
        self.fn, self.signature = fn, _signature(fn)
        self.input_names = tuple(self.signature.parameters)
        self.scheme, self.logN = scheme.lower(), index(logN)
        self.input_bounds = dict(input_bounds or {})
        self.metadata = dict(options, scheme=self.scheme, logN=self.logN, input_bounds=self.input_bounds)
        if input_types is None:
            self.input_types = {}
        elif isinstance(input_types, Mapping):
            if input_types.keys() - self.signature.parameters.keys():
                raise ValueError('input_types names unknown inputs')
            self.input_types = dict(input_types)
        elif isinstance(input_types, Sequence) and not isinstance(input_types, str):
            self.input_types = dict(zip(self.input_names, input_types, strict=True))
        else:
            raise TypeError('input_types must specify a type per input or map names to types')

    def _types(self, slots):
        hints = None
        for name, p in self.signature.parameters.items():
            ty = self.input_types.get(name, p.annotation)
            if isinstance(ty, str):
                ty = ty.strip("'\"")
                if ty in ('Ciphertext', 'fhe.Ciphertext', 'Plaintext', 'fhe.Plaintext'):
                    ty = Ciphertext if ty.endswith('Ciphertext') else Plaintext
                elif name not in self.input_types and not ty.startswith(('!fhe.', 'tensor<')):
                    if hints is None:
                        hints = get_type_hints(self.fn)
                    ty = hints[name]
            yield _port(ty, slots)

    def trace(self, context=None, *, stat_index=None, store=None, manual=False,
              _inferred=None, _range_edges=None) -> tuple[ir.Module, dict[str, bytes | Path]]:
        """Trace in a fresh module. manual=True never inserts implicit product management."""
        if type(manual) is not bool:
            raise TypeError('manual must be boolean')
        trace = _Trace(self.logN, stat_index, store, manual=manual, inferred=_inferred, range_edges=_range_edges)
        ctx = create_context() if context is None else context
        with ctx, ir.Location.unknown():
            if not ctx.is_registered_operation('fhe.add') or not ctx.is_registered_operation('func.func'):
                raise ValueError('trace requires a context with the registered fhe and func dialects')
            func = dialect_module('func')
            module = ir.Module.create()
            types = list(self._types(trace.slots))
            with ir.InsertionPoint(module.body):
                fn = func.FuncOp(self.__name__, (types, []))
                block = fn.add_entry_block()
            if _range_edges is not None:
                _range_edges.update(zip(self.input_names, block.arguments, strict=True))
            token, scope = _current.set(trace), _scope.set(block)
            try:
                with ir.InsertionPoint(block):
                    results = _invoke(self.fn, self.signature, map(_wrap, block.arguments))
                    returns = [_value(x) for x in _results(results)]
                    func.ReturnOp(returns)
                    fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(types, [v.type for v in returns]))
                module.operation.verify()
            finally:
                _scope.reset(scope)
                _current.reset(token)
            return module, trace.sources

    def __call__(self, *args, **kwargs):
        if _current.get() is None and (pipeline := _host_current.get()) is not None:
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if self not in pipeline.arities:
                module, _ = self.trace(pipeline.context, stat_index=pipeline.stat_index, store=pipeline.store)
                pipeline.arities[self] = len(module.body.operations[0].type.results)
            return pipeline.emit('fhe_call', self.__name__, bound.arguments.values(), pipeline.arities[self])
        if _trace().logN != self.logN:
            raise ValueError('cannot inline a function with a different logN')
        return self.fn(*args, **kwargs)


def fhe_func(*, scheme='ckks', logN, input_bounds=None, input_types=None, **metadata):
    def decorate(fn):
        return FheFunction(fn, scheme=scheme, logN=logN, input_bounds=input_bounds,
                           input_types=input_types, options=metadata)
    return decorate


@dataclass(frozen=True, eq=False)
class _HostValue:
    owner: object
    index: int
    kind: str

    def __bool__(self):
        raise TypeError('a symbolic host value cannot control Python execution')

    def _compare(self, other):
        raise TypeError('symbolic host values cannot be compared')

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _compare


class _HostTrace:
    def __init__(self, n, context, stat_index, store):
        self.context, self.stat_index, self.store = context, stat_index, store
        self.ops, self.count, self.arities = [], n, {}
        self.args = tuple(_HostValue(self, i, 'input') for i in range(n))

    def operand(self, x):
        if isinstance(x, _HostValue):
            if x.owner is not self:
                raise TypeError('captured foreign host value')
            return {'value': x.index}
        if not logical_data(x):
            raise TypeError('expected a logical host literal or pipeline value')
        # Snapshot mutable inputs and normalize tuple literals to JSON arrays.
        return {'literal': json.loads(json.dumps(x, allow_nan=False))}

    def emit(self, op, callee, args, count, **attrs):
        if not logical_id(callee):
            raise ValueError('invalid logical host callee')
        operands = list(map(self.operand, args))
        ids = list(range(self.count, self.count + count))
        self.ops.append(dict(op=op, callee=callee, operands=operands, results=ids, **attrs))
        self.count += count
        return _pack(_HostValue(self, i, 'fhe' if op == 'fhe_call' else 'host') for i in ids)


class _Host:
    @staticmethod
    def ext_call(callee, *args, side_effect='none', result_count=1):
        trace = _host_current.get()
        if trace is None or _current.get() is not None:
            raise TypeError('host.ext_call is legal only in a host_pipeline')
        if side_effect not in ('none', 'io') or type(result_count) is not int or not 0 <= result_count <= 1024:
            raise ValueError('invalid host.ext_call contract')
        if any(isinstance(x, _HostValue) and x.kind == 'fhe' for x in args):
            raise TypeError('host.ext_call accepts only ordinary host scalars or tensors')
        return trace.emit('ext_call', callee, args, result_count, side_effect=side_effect)


host = _Host()


class HostPipeline:
    def __init__(self, fn):
        update_wrapper(self, fn, updated=())
        self.fn, self.signature = fn, _signature(fn)

    def trace(self, context=None, *, stat_index=None, store=None):
        if _current.get() is not None or _host_current.get() is not None:
            raise TypeError('host pipelines are top-level orchestration')
        names = list(self.signature.parameters)
        if not logical_id(self.__name__) or not all(map(logical_id, names)):
            raise ValueError('host pipeline names must be logical identifiers')
        trace = _HostTrace(len(names), context, stat_index, store)
        token = _host_current.set(trace)
        try:
            result = _invoke(self.fn, self.signature, trace.args)
            results = result if isinstance(result, (tuple, list)) else (result,)
            return dict(name=self.__name__, inputs=names, ops=trace.ops, returns=list(map(trace.operand, results)))
        finally:
            _host_current.reset(token)


def host_pipeline(fn):
    return HostPipeline(fn)
