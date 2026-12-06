"""Symbolic Python front end for the hardware-independent FHE source IR.

A trace runs ordinary Python with symbolic inputs. Public control flow is
unrolled by Python; ciphertexts cannot be tested for truth or compared. The
front end emits source math only, leaving level/scale management to Stage 1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import update_wrapper
from inspect import Parameter, iscoroutinefunction, isgeneratorfunction, signature
from operator import index
from os import fspath
from typing import get_type_hints

import numpy as np

from ..stage1.ir import Builder, FheCT, FhePT, Program, Tensor, Value

__all__ = ["fhe", "fhe_func", "FheFunction", "Ciphertext", "Plaintext", "host", "host_pipeline", "HostPipeline"]


@dataclass
class _Trace:
    builder: Builder
    logN: int
    raw_count: int = 0

    @property
    def slot_shape(self):
        return (1 << (self.logN - 1),)


_current: ContextVar[_Trace | None] = ContextVar("hefra_fhe_trace", default=None)


def _trace() -> _Trace:
    trace = _current.get(None)
    if trace is None:
        raise RuntimeError("FHE operations are only available while tracing an @fhe_func")
    return trace


class _Symbolic:
    __slots__ = ("_value",)
    __array_priority__ = 1000  # Let ndarray operators defer to the reflected operators.

    def __init__(self, value: Value):
        self._value = value

    def __bool__(self):
        raise TypeError("a symbolic FHE value cannot be used as a Python condition")

    def _compare(self, other):
        raise TypeError("symbolic FHE values cannot be compared")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _compare


class Ciphertext(_Symbolic):
    """Annotation and symbolic wrapper for an input ciphertext."""

    __slots__ = ()

    def __add__(self, other):
        return _binary("add", self, other)

    def __radd__(self, other):
        return _binary("add", self, other)

    def __sub__(self, other):
        return _binary("sub", self, other)

    def __rsub__(self, other):
        return _binary("sub", fhe.neg(self), other)

    def __mul__(self, other):
        return _binary("mul", self, other)

    def __rmul__(self, other):
        return _binary("mul", self, other)

    def __neg__(self):
        return fhe.neg(self)

    def __pow__(self, exponent):
        exponent = index(exponent)
        if exponent < 1:
            raise ValueError("ciphertext powers require a positive public integer exponent")
        result, factor = None, self
        while exponent:
            if exponent & 1:
                result = factor if result is None else result * factor
            exponent >>= 1
            if exponent:
                factor = fhe.square(factor)
        return result


class Plaintext(_Symbolic):
    """A raw dynamic slot tensor at the signature; may also wrap encoded IR."""

    __slots__ = ()


def _ct_type(x):
    if not isinstance(x, Ciphertext) or not isinstance(x._value.type, FheCT):
        raise TypeError("expected a symbolic fhe.Ciphertext")
    return x._value.type


def _ct_op(name, operands, *, attrs=None, ncomp=2):
    ty = _ct_type(operands[0])
    out = FheCT(ctx=ty.ctx, keyset=ty.keyset, ncomp=ncomp)
    return Ciphertext(_trace().builder.emit("fhe." + name, (x._value for x in operands), (out,), attrs)[0])


def _as_raw(value) -> Plaintext:
    if isinstance(value, Plaintext):
        if isinstance(value._value.type, Tensor):
            return value
        raise TypeError("cannot encode an already encoded plaintext")
    if not isinstance(value, (int, float, np.integer, np.floating, list, tuple, np.ndarray)):
        raise TypeError("expected a raw plaintext or real scalar/slot array")
    trace = _trace()
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError("raw slots must be real numbers")
    array = np.asarray(array, dtype="<f8")
    if array.ndim == 0:
        array = np.broadcast_to(array, trace.slot_shape)
    if array.ndim != 1 or not 0 < array.size <= trace.slot_shape[0]:
        raise ValueError("a slot array must be one-dimensional and fit the selected logN")
    raw = fhe.const_raw(f"literal_{trace.raw_count}", data=array.tobytes(), shape=array.shape)
    trace.raw_count += 1
    return raw


def _as_encoded(value, ctx):
    if isinstance(value, Plaintext) and isinstance(value._value.type, FhePT):
        return value
    return fhe.encode(value, ctx=ctx)


def _binary(name, lhs, rhs):
    ty = _ct_type(lhs)
    if isinstance(rhs, Ciphertext):
        if name == "mul" and lhs._value is rhs._value:
            return fhe.square(lhs)
        return _ct_op(name, (lhs, rhs), ncomp=3 if name == "mul" else 2)
    return _ct_op(name + "_plain", (lhs, _as_encoded(rhs, ty.ctx)))


def _domain_attrs(domain):
    if domain is None:
        return {}
    lo, hi = domain
    return {"domain": (float(lo), float(hi))}


class _Fhe:
    Ciphertext = Ciphertext
    Plaintext = Plaintext

    @staticmethod
    def const_raw(name: str, *, path=None, data=None, shape=None, dtype="f64") -> Plaintext:
        """Describe raw slots without reading a path or encoding the weight."""
        trace = _trace()
        if not isinstance(name, str) or not name:
            raise ValueError("raw constants need a nonempty string name")
        if (path is None) == (data is None):
            raise ValueError("provide exactly one of path= or data=")
        if path is not None:
            path = fspath(path)
            if not isinstance(path, str):
                raise TypeError("a constant path must be text")
            attrs = {"raw_id": name, "path": path}
        else:
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError("data must be a bytes-like object")
            attrs = {"raw_id": name, "data": bytes(data)}
        shape = trace.slot_shape if shape is None else tuple(map(index, shape))
        return Plaintext(trace.builder.emit("fhe.const_raw", types=(Tensor(shape, dtype),), attrs=attrs)[0])

    @staticmethod
    def encode(raw, *, level=None, scale=None, ctx="ctx0") -> Plaintext:
        raw = _as_raw(raw)
        attrs = {}
        if level is not None:
            attrs["level"] = level = index(level)
        if scale is not None:
            attrs["scale"] = scale = float(scale)
        ty = FhePT(ctx, level, scale)
        return Plaintext(_trace().builder.emit("fhe.encode", (raw._value,), (ty,), attrs)[0])

    @staticmethod
    def add(lhs, rhs):
        return _binary("add", lhs, rhs)

    @staticmethod
    def sub(lhs, rhs):
        return _binary("sub", lhs, rhs)

    @staticmethod
    def mul(lhs, rhs):
        return _binary("mul", lhs, rhs)

    @staticmethod
    def add_plain(ct, pt):
        return _ct_op("add_plain", (ct, _as_encoded(pt, _ct_type(ct).ctx)))

    @staticmethod
    def sub_plain(ct, pt):
        return _ct_op("sub_plain", (ct, _as_encoded(pt, _ct_type(ct).ctx)))

    @staticmethod
    def mul_plain(ct, pt):
        return _ct_op("mul_plain", (ct, _as_encoded(pt, _ct_type(ct).ctx)))

    @staticmethod
    def square(x):
        return _ct_op("square", (x,), ncomp=3)

    @staticmethod
    def neg(x):
        return _ct_op("neg", (x,))

    @staticmethod
    def rotate(x, step):
        return _ct_op("rotate", (x,), attrs={"step": index(step)})

    @staticmethod
    def conjugate(x):
        return _ct_op("conjugate", (x,))

    @staticmethod
    def relin(x):
        return _ct_op('relin', (x,))

    @staticmethod
    def rescale_next(x):
        return _ct_op('rescale_next', (x,), ncomp=_ct_type(x).ncomp)

    @staticmethod
    def mod_drop(x, target_level):
        return _ct_op('mod_drop', (x,), attrs={'target_level': index(target_level)}, ncomp=_ct_type(x).ncomp)

    @staticmethod
    def bootstrap(x, target_level):
        """Reserved source op; Stage 1 rejects it without a verified decomposition."""
        return _ct_op('bootstrap', (x,), attrs={'target_level': index(target_level)})

    @staticmethod
    def region(fn, *operands, depth_cost=0):
        """Trace an isolated pure body; its positional parameters are its only SSA imports."""
        outer = _trace()
        if not all(isinstance(x, _Symbolic) for x in operands):
            raise TypeError('fhe.region operands must be symbolic values')
        builder = Builder('region_body', tuple(x._value.type for x in operands))
        token = _current.set(_Trace(builder, outer.logN))
        try:
            result = fn(*(type(x)(v) for x, v in zip(operands, builder.args, strict=True)))
            results = result if isinstance(result, (tuple, list)) else (result,)
            if not results or not all(isinstance(x, _Symbolic) for x in results):
                raise TypeError('fhe.region must yield symbolic values')
            body = builder.finish(x._value for x in results)
        finally:
            _current.reset(token)
        values = outer.builder.emit('fhe.region', (x._value for x in operands), (v.type for v in body.returns),
                                    {'body': body, 'contract': {'depth_cost': index(depth_cost), 'scale_mode': 'preserve'}})
        wrapped = tuple(type(x)(v) for x, v in zip(results, values, strict=True))
        return wrapped[0] if len(wrapped) == 1 else wrapped

    @staticmethod
    def poly_eval(x, coeffs, *, basis="monomial", domain=None):
        attrs = {"coeffs": tuple(map(float, coeffs)), "basis": basis, **_domain_attrs(domain)}
        return _ct_op("poly_eval", (x,), attrs=attrs)

    @staticmethod
    def nonlinear(x, *, fn, profile, params=None, domain=None):
        attrs = {"fn": fn, "profile": profile, **_domain_attrs(domain)}
        if params is not None:
            attrs["params"] = dict(params)
        return _ct_op("nonlinear", (x,), attrs=attrs)

    @staticmethod
    def relu(x, *, profile='hefra.relu.composite@1', **kwargs):
        return fhe.nonlinear(x, fn="hefra.relu@1", profile=profile, **kwargs)

    @staticmethod
    def gelu(x, *, profile='hefra.gelu.quadratic@1', **kwargs):
        return fhe.nonlinear(x, fn="hefra.gelu@1", profile=profile, **kwargs)

    @staticmethod
    def silu(x, *, profile='hefra.silu.quadratic@1', **kwargs):
        return fhe.nonlinear(x, fn="hefra.silu@1", profile=profile, **kwargs)

    @staticmethod
    def exp(x, *, profile, **kwargs):
        return fhe.nonlinear(x, fn="hefra.exp@1", profile=profile, **kwargs)

    @staticmethod
    def inv_sqrt(x, *, profile, **kwargs):
        return fhe.nonlinear(x, fn="hefra.inv_sqrt@1", profile=profile, **kwargs)

    @staticmethod
    def custom_call(callee, *args, params=None, result_types=None):
        """Emit a Stage 1 custom call; its contract is resolved by the compiler."""
        if any(not isinstance(arg, _Symbolic) or not isinstance(arg._value.type, (FheCT, FhePT))
               for arg in args):
            raise TypeError("custom_call operands must be ciphertexts or encoded plaintexts")
        if result_types is None:
            first = next((arg for arg in args if isinstance(arg, Ciphertext)), None)
            ty = FheCT() if first is None else _ct_type(first)
            result_types = (FheCT(ty.ctx, ty.keyset),)
        else:
            result_types = tuple(result_types)
        if not result_types or not all(isinstance(ty, FheCT) for ty in result_types):
            raise TypeError("custom_call results must be ciphertexts")
        attrs = {"callee": callee}
        if params is not None:
            attrs["params"] = dict(params)
        values = _trace().builder.emit("fhe.custom_call", (arg._value for arg in args), result_types, attrs)
        results = tuple(map(Ciphertext, values))
        return results[0] if len(results) == 1 else results


fhe = _Fhe()


class FheFunction:
    """A traced callable with compiler metadata kept outside the SSA program."""

    def __init__(self, fn, *, scheme, logN, input_bounds, input_types, options):
        if not isinstance(scheme, str) or scheme.lower() != "ckks":
            raise ValueError("only CKKS is supported")
        if isinstance(logN, bool) or index(logN) < 1:
            raise ValueError("logN must be a positive integer")
        if iscoroutinefunction(fn) or isgeneratorfunction(fn):
            raise TypeError("@fhe_func requires a synchronous non-generator function")
        update_wrapper(self, fn, updated=())
        self.fn = fn
        self.signature = signature(fn)
        self.input_names = tuple(self.signature.parameters)
        if any(p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
               for p in self.signature.parameters.values()):
            raise TypeError("@fhe_func does not accept variadic signatures")
        self.scheme = scheme.lower()
        self.logN = index(logN)
        self.input_bounds = dict(input_bounds or {})
        self.input_types = self._input_type_map(input_types)
        self.metadata = {**options, "scheme": self.scheme, "logN": self.logN,
                         "input_bounds": self.input_bounds}

    def _input_type_map(self, input_types):
        if input_types is None:
            return {}
        if isinstance(input_types, Mapping):
            if unknown := input_types.keys() - self.signature.parameters.keys():
                raise ValueError(f"input_types names unknown inputs: {sorted(unknown)!r}")
            return dict(input_types)
        if not isinstance(input_types, Sequence) or len(input_types) != len(self.input_names):
            raise TypeError("input_types must map names to types or contain a type per input")
        return dict(zip(self.input_names, input_types))

    def _arg_types(self):
        hints = None
        for name, param in self.signature.parameters.items():
            ty = self.input_types.get(name, param.annotation)
            if isinstance(ty, str):
                spelling = ty.strip("'\"")
                if spelling in ("Ciphertext", "fhe.Ciphertext", "Plaintext", "fhe.Plaintext"):
                    ty = Ciphertext if spelling.endswith("Ciphertext") else Plaintext
                else:
                    if hints is None:
                        hints = get_type_hints(self.fn)
                    ty = hints.get(name, ty)
            if ty is Ciphertext:
                ty = FheCT()
            elif ty is Plaintext:
                ty = Tensor((1 << (self.logN - 1),))
            if not isinstance(ty, (FheCT, FhePT, Tensor)):
                raise TypeError(f"input {name!r} needs a fhe.Ciphertext or fhe.Plaintext annotation (or input_types)")
            yield ty

    def trace(self) -> Program:
        """Trace afresh using a new builder; never evaluate an encrypted input."""
        builder = Builder(self.__name__, self._arg_types())
        positional, keywords = [], {}
        for param, value in zip(self.signature.parameters.values(), builder.args):
            wrapped = (Ciphertext if isinstance(value.type, FheCT) else Plaintext)(value)
            if param.kind is Parameter.KEYWORD_ONLY:
                keywords[param.name] = wrapped
            else:
                positional.append(wrapped)
        token = _current.set(_Trace(builder, self.logN))
        try:
            result = self.fn(*positional, **keywords)
            results = result if isinstance(result, (tuple, list)) else (result,)
            if not all(isinstance(x, _Symbolic) for x in results):
                raise TypeError("an FHE function must return symbolic FHE values")
            return builder.finish(x._value for x in results)
        finally:
            _current.reset(token)

    def __call__(self, *args, **kwargs):
        if _current.get() is None and (pipeline := _host_current.get()) is not None:
            arguments = self.signature.bind(*args, **kwargs)
            return pipeline.emit('fhe_call', self.__name__, tuple(arguments.arguments.values()),
                                 len(self.trace().returns))
        if _trace().logN != self.logN:
            raise ValueError("cannot inline an FHE function with a different logN")
        return self.fn(*args, **kwargs)


def fhe_func(*, scheme="ckks", logN, input_bounds=None, input_types=None, **metadata):
    """Decorate a static FHE graph with compiler-facing input metadata."""
    def decorate(fn):
        return FheFunction(fn, scheme=scheme, logN=logN, input_bounds=input_bounds,
                           input_types=input_types, options=metadata)
    return decorate


_host_current = ContextVar('hefra_host_pipeline', default=None)


@dataclass(frozen=True)
class _HostValue:
    owner: object
    index: int
    kind: str = 'host'

    def __bool__(self):
        raise TypeError('a symbolic host value cannot control Python execution')


class _HostTrace:
    def __init__(self, args):
        self.args = tuple(_HostValue(self, i, 'input') for i in range(args))
        self.count = args
        self.ops = []

    def operand(self, x):
        if isinstance(x, _HostValue):
            if x.owner is not self:
                raise TypeError('host pipeline captured a foreign value')
            return {'value': x.index}
        from ..stage1.custom_call import logical_data
        if not logical_data(x):
            raise TypeError('expected a host literal or pipeline value')
        return {'literal': x}

    def emit(self, op, callee, args, result_count, **attrs):
        from ..stage1.custom_call import logical_id
        if not logical_id(callee):
            raise ValueError('invalid logical host callee')
        operands = tuple(self.operand(x) for x in args)
        ids = tuple(range(self.count, self.count + result_count))
        self.count += result_count
        self.ops.append(dict(op=op, callee=callee, operands=operands, results=ids, **attrs))
        values = tuple(_HostValue(self, i, 'fhe' if op == 'fhe_call' else 'host') for i in ids)
        return values[0] if result_count == 1 else values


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
        if iscoroutinefunction(fn) or isgeneratorfunction(fn):
            raise TypeError('@host_pipeline requires a synchronous non-generator function')
        update_wrapper(self, fn, updated=())
        self.fn, self.signature = fn, signature(fn)
        if any(p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD) for p in self.signature.parameters.values()):
            raise TypeError('@host_pipeline does not accept variadic signatures')

    def trace(self):
        if _current.get() is not None or _host_current.get() is not None:
            raise TypeError('host pipelines are top-level orchestration')
        params = tuple(self.signature.parameters.values())
        trace = _HostTrace(len(params))
        pos, kw = [], {}
        for p, value in zip(params, trace.args, strict=True):
            if p.kind is Parameter.KEYWORD_ONLY:
                kw[p.name] = value
            else:
                pos.append(value)
        token = _host_current.set(trace)
        try:
            result = self.fn(*pos, **kw)
            results = result if isinstance(result, (tuple, list)) else (result,)
            return dict(name=self.__name__, inputs=tuple(p.name for p in params), ops=trace.ops,
                        returns=tuple(trace.operand(x) for x in results))
        finally:
            _host_current.reset(token)


def host_pipeline(fn):
    """Declare a synchronous, device-independent top-level orchestration graph."""
    return HostPipeline(fn)
