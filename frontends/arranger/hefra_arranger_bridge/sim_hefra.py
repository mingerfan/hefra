"""Pure-Python faithful mirror of hefra.dsl.native for Tier-0 validation without LLVM/MLIR build."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import importlib.util
import inspect
import json
import linecache
from operator import index
from pathlib import Path
import re
import sys
import types

import numpy as np

from .input_contract import validate_slots

# Exact regexes from hefra/python-core/dsl/native.py
LOGICAL_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.@-]*\Z")
PHYSICAL_KEY_RE = re.compile(
    r"(^|[_.-])(device|gpu[0-9]*|cuda|cpu|sm[0-9]*|path|file|binding_format|residue_format|binary|kernel|layout)([_.-]|$)"
)

_ACTIVE_SLOTS: ContextVar[int | None] = ContextVar("sim_hefra_slots", default=None)
_ACTIVE_TRACE: ContextVar[dict | None] = ContextVar("sim_hefra_trace", default=None)


class Ciphertext:
    """Simulated hefra Ciphertext carrying exact slot vector and component count."""

    __slots__ = ("slots", "ncomp")

    def __init__(self, slots: np.ndarray, *, ncomp: int = 2):
        arr = np.asarray(slots, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Ciphertext slots must be 1D, got shape {arr.shape}")
        self.slots = arr
        self.ncomp = ncomp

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


class Plaintext:
    """Simulated hefra Plaintext (raw slot tensor or encoded plaintext)."""

    __slots__ = ("slots", "encoded")

    def __init__(self, slots: np.ndarray, *, encoded: bool = False):
        arr = np.asarray(slots, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Plaintext slots must be 1D, got shape {arr.shape}")
        self.slots = arr
        self.encoded = encoded


def _require_ct(x) -> Ciphertext:
    if not isinstance(x, Ciphertext):
        raise TypeError(f"expected Ciphertext, got {type(x).__name__}")
    return x


def _as_pt(x) -> Plaintext:
    if isinstance(x, Plaintext):
        return x
    slots = _ACTIVE_SLOTS.get()
    if slots is None:
        raise RuntimeError("expected an active @fhe_func evaluation")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(slots, float(arr), dtype=np.float64)
    if arr.ndim != 1 or arr.size != slots:
        raise ValueError(f"plaintext shape {arr.shape} does not match slots={slots}")
    return Plaintext(arr, encoded=True)


def _record(op: str, step: int | None = None):
    trace = _ACTIVE_TRACE.get()
    if trace is not None:
        trace["ops"][op] = trace["ops"].get(op, 0) + 1
        if step is not None:
            trace["rot_steps"].add(step)


class _SimFhe:
    Ciphertext = Ciphertext
    Plaintext = Plaintext

    @staticmethod
    def const_raw(name, *, path=None, data=None, shape=None, dtype="f64", sha256=None):
        slots = _ACTIVE_SLOTS.get()
        if slots is None:
            raise RuntimeError("expected an active @fhe_func evaluation")
        if not isinstance(name, str) or LOGICAL_ID_RE.fullmatch(name) is None:
            raise ValueError(f"invalid logical raw_id: {name!r}")
        if (path is None) == (data is None):
            raise ValueError("const_raw requires exactly one of path= or data=")
        if dtype != "f64":
            raise ValueError("only f64 dtype is supported")
        shape = (slots,) if shape is None else tuple(map(index, shape))
        if len(shape) != 1 or not 0 < shape[0] <= slots:
            raise ValueError(f"invalid raw shape {shape} for slots={slots}")
        expected_bytes = shape[0] * 8
        if path is not None:
            raw = Path(path).read_bytes()
        else:
            raw = bytes(data)
        if len(raw) != expected_bytes:
            raise ValueError(f"raw byte length {len(raw)} != expected {expected_bytes}")
        digest = hashlib.sha256(raw).hexdigest()
        if sha256 is not None and digest != sha256:
            raise ValueError(f"const_raw {name!r} digest mismatch")
        arr = np.frombuffer(raw, dtype="<f8").copy()
        if not np.isfinite(arr).all():
            raise ValueError(f"const_raw {name!r} contains non-finite values")
        trace = _ACTIVE_TRACE.get()
        if trace is not None:
            trace["consts"].add(name)
        return Plaintext(arr, encoded=False)

    @staticmethod
    def encode(raw, *, level=None, scale=None, ctx="ctx0"):
        pt = _as_pt(raw)
        return Plaintext(pt.slots.copy(), encoded=True)

    @staticmethod
    def add(lhs, rhs):
        lhs = _require_ct(lhs)
        if not isinstance(rhs, Ciphertext):
            return fhe.add_plain(lhs, rhs)
        _record("add")
        return Ciphertext(lhs.slots + rhs.slots)

    @staticmethod
    def sub(lhs, rhs):
        lhs = _require_ct(lhs)
        if not isinstance(rhs, Ciphertext):
            return fhe.sub_plain(lhs, rhs)
        _record("sub")
        return Ciphertext(lhs.slots - rhs.slots)

    @staticmethod
    def neg(x):
        x = _require_ct(x)
        _record("neg")
        return Ciphertext(-x.slots)

    @staticmethod
    def mul(lhs, rhs):
        lhs = _require_ct(lhs)
        if not isinstance(rhs, Ciphertext):
            return fhe.mul_plain(lhs, rhs)
        _record("mul")
        return Ciphertext(lhs.slots * rhs.slots, ncomp=2)

    @staticmethod
    def square(x):
        x = _require_ct(x)
        _record("square")
        return Ciphertext(x.slots * x.slots, ncomp=2)

    @staticmethod
    def add_plain(ct, pt):
        ct = _require_ct(ct)
        pt = _as_pt(pt)
        _record("add_plain")
        return Ciphertext(ct.slots + pt.slots)

    @staticmethod
    def sub_plain(ct, pt):
        ct = _require_ct(ct)
        pt = _as_pt(pt)
        _record("sub_plain")
        return Ciphertext(ct.slots - pt.slots)

    @staticmethod
    def mul_plain(ct, pt):
        ct = _require_ct(ct)
        pt = _as_pt(pt)
        _record("mul_plain")
        return Ciphertext(ct.slots * pt.slots)

    @staticmethod
    def rotate(x, step):
        x = _require_ct(x)
        slots = _ACTIVE_SLOTS.get()
        step = index(step)
        if step == 0:
            raise ValueError("identity rotation (step=0) does not require an EVK")
        if not -(slots // 2) <= step < slots // 2:
            raise ValueError(f"rotation step {step} outside signed hefra range [{-(slots//2)}, {slots//2})")
        _record("rotate", step)
        return Ciphertext(np.roll(x.slots, -step))

    @staticmethod
    def relin(x):
        x = _require_ct(x)
        _record("relin")
        return Ciphertext(x.slots, ncomp=2)

    @staticmethod
    def rescale_next(x):
        x = _require_ct(x)
        _record("rescale_next")
        return Ciphertext(x.slots)

    @staticmethod
    def mod_drop(x, target_level):
        x = _require_ct(x)
        _record("mod_drop")
        return Ciphertext(x.slots)

    @staticmethod
    def bootstrap(x, target_level=None, *, real_projection=False):
        x = _require_ct(x)
        _record("bootstrap")
        return Ciphertext(x.slots.copy())


fhe = _SimFhe()


class SimFheFunction:
    def __init__(self, fn, *, scheme="ckks", logN, input_bounds=None, input_types=None, **metadata):
        if scheme.lower() != "ckks":
            raise ValueError("only CKKS is supported")
        self.fn = fn
        self.__name__ = fn.__name__
        self.scheme = scheme.lower()
        self.logN = index(logN)
        self.slots = 1 << (self.logN - 1)
        self.input_bounds = dict(input_bounds or {})
        self.input_names = tuple(inspect.signature(fn).parameters)
        self.metadata = metadata

    def eval_slots(self, *input_arrays: np.ndarray) -> tuple[list[np.ndarray], dict]:
        if len(input_arrays) != len(self.input_names):
            raise ValueError(f"{self.__name__} expects {len(self.input_names)} inputs, got {len(input_arrays)}")
        for name, vec in zip(self.input_names, input_arrays, strict=True):
            bound = self.input_bounds.get(name)
            if isinstance(bound, (list, tuple, dict)):
                validate_slots(name, np.asarray(vec), bound)
        cts = [Ciphertext(np.asarray(a, dtype=np.float64)) for a in input_arrays]
        for c in cts:
            if c.slots.shape != (self.slots,):
                raise ValueError(f"expected input shape ({self.slots},), got {c.slots.shape}")
        trace = {"ops": {}, "consts": set(), "rot_steps": set()}
        t_slots = _ACTIVE_SLOTS.set(self.slots)
        t_trace = _ACTIVE_TRACE.set(trace)
        try:
            out = self.fn(*cts)
        finally:
            _ACTIVE_TRACE.reset(t_trace)
            _ACTIVE_SLOTS.reset(t_slots)
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        return [o.slots for o in outs], {
            "ops": trace["ops"],
            "const_count": len(trace["consts"]),
            "rot_steps": sorted(trace["rot_steps"]),
        }


def fhe_func(*, scheme="ckks", logN, input_bounds=None, input_types=None, **metadata):
    def decorate(fn):
        return SimFheFunction(
            fn,
            scheme=scheme,
            logN=logN,
            input_bounds=input_bounds,
            input_types=input_types,
            **metadata,
        )
    return decorate


class SimFheModule:
    """Namespace returned when loading an exported .py module under simulated hefra.dsl.native."""

    def __init__(self, module, manifest: dict):
        self.module = module
        self.manifest = manifest

    def evaluate(self, input_arrays: list[np.ndarray]) -> tuple[list[np.ndarray], dict]:
        total_out = self.manifest["total_outputs"]
        outputs: list[np.ndarray | None] = [None] * total_out
        traces = {}
        for fn_rec in self.manifest["functions"]:
            fn_obj: SimFheFunction = getattr(self.module, fn_rec["name"])
            args = [input_arrays[i] for i in fn_rec["input_indices"]]
            fn_outs, tr = fn_obj.eval_slots(*args)
            for out_idx, arr in zip(fn_rec["output_indices"], fn_outs, strict=True):
                outputs[out_idx] = arr
            traces[fn_rec["name"]] = tr
        assert all(o is not None for o in outputs)
        return [o for o in outputs if o is not None], traces


@contextmanager
def _patched_hefra_native():
    saved = {k: sys.modules.get(k) for k in ("hefra", "hefra.dsl", "hefra.dsl.native")}
    pkg_hefra = types.ModuleType("hefra")
    pkg_dsl = types.ModuleType("hefra.dsl")
    mod_native = types.ModuleType("hefra.dsl.native")
    mod_native.fhe = fhe
    mod_native.fhe_func = fhe_func
    mod_native.Ciphertext = Ciphertext
    mod_native.Plaintext = Plaintext
    pkg_hefra.dsl = pkg_dsl
    pkg_dsl.native = mod_native
    sys.modules["hefra"] = pkg_hefra
    sys.modules["hefra.dsl"] = pkg_dsl
    sys.modules["hefra.dsl.native"] = mod_native
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def load_source_module(module_name: str, module_path: str | Path) -> types.ModuleType:
    """Compile and execute an exported .py file directly from its current source text.

    Avoids Python's timestamp/size-based .pyc cache and stale linecache entries when
    an export directory is overwritten with same-size source within the same second.
    """
    path = Path(module_path).resolve()
    source_text = path.read_text(encoding="utf-8")
    file_path = str(path)
    linecache.cache.pop(str(module_path), None)
    linecache.cache[file_path] = (
        len(source_text),
        None,
        source_text.splitlines(keepends=True),
        file_path,
    )
    mod = types.ModuleType(module_name)
    mod.__file__ = file_path
    mod.__package__ = ""
    mod.__loader__ = None
    code = compile(source_text, file_path, "exec")
    exec(code, mod.__dict__)
    return mod


def evaluate_exported_module(
    export_dir: str | Path,
    input_arrays: list[np.ndarray],
) -> tuple[list[np.ndarray], dict]:
    """Import an exported .py file against simulated hefra.dsl.native and execute it."""
    root = Path(export_dir)
    manifest = json.loads((root / "layout_manifest.json").read_text(encoding="utf-8"))
    module_path = root / manifest["module_file"]
    with _patched_hefra_native():
        mod = load_source_module("_hefra_arranger_bridge_exported", module_path)
        return SimFheModule(mod, manifest).evaluate(input_arrays)
