"""arranger Backend implementation targeting hefra.dsl.native slot-level primitives."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np

from arranger.backends.base import Backend, BackendError, _Cipher, _Counters, _Plain


def normalize_rotation_step(step: int, slots: int) -> int:
    """Convert arranger [0, slots) left-rotation step to hefra signed [-slots/2, slots/2)."""
    if type(step) is not int:
        raise BackendError("Rotation step must be an int, excluding bool")
    half = slots // 2
    return (step + half) % slots - half


class HefraCipher(_Cipher):
    """SSA ciphertext handle produced by HefraBackend."""

    __slots__ = ("vid", "depth", "mul_cc_depth")

    def __init__(self, backend: HefraBackend, vid: str, *, is_input: bool = False,
                 depth: int = 0, mul_cc_depth: int = 0):
        super().__init__(backend, is_input=is_input)
        self.vid = vid
        self.depth = depth
        self.mul_cc_depth = mul_cc_depth


@dataclass(frozen=True)
class HefraOp:
    """Single SSA instruction in hefra.dsl.native vocabulary."""

    result: str
    op: str  # add, sub, neg, mul, square, add_plain, sub_plain, mul_plain, rotate, mod_drop, bootstrap
    args: tuple[str, ...]
    step: int | None = None
    target_level: int | None = None
    real_projection: bool = False
    pt_scale: float | None = None


@dataclass(frozen=True)
class HefraConst:
    """Deduplicated little-endian float64 slot vector for fhe.const_raw."""

    name: str
    data: np.ndarray
    raw_bytes: bytes
    digest: str


class HefraBackend(Backend):
    """Records a lowered arranger program directly in hefra.dsl.native SSA form."""

    def __init__(
        self,
        slots: int,
        *,
        allow_bootstrap: bool = False,
        bootstrap_target_level: int | None = None,
        bootstrap_real_projection: bool = False,
        bootstrap_input_level: int | None = None,
    ):
        super().__init__(slots)
        self.logN = int(math.log2(2 * slots))
        self.allow_bootstrap = bool(allow_bootstrap)
        self.bootstrap_target_level = bootstrap_target_level
        self.bootstrap_real_projection = bool(bootstrap_real_projection)
        if bootstrap_input_level is not None and (type(bootstrap_input_level) is not int or bootstrap_input_level < 0):
            raise BackendError("bootstrap_input_level must be a nonnegative integer")
        self.bootstrap_input_level = bootstrap_input_level
        self.ops: list[HefraOp] = []
        self.consts: dict[str, HefraConst] = {}
        self._const_by_digest: dict[str, str] = {}
        self.statement_starts = {}
        self._next_vid = 0
        self._counters = _Counters()
        self._signed_rot_steps: set[int] = set()
        self._max_depth = 0
        self._max_mul_cc_depth = 0

    def _new_vid(self) -> str:
        vid = f"v{self._next_vid}"
        self._next_vid += 1
        return vid

    def _register_const(self, plain: _Plain) -> str:
        arr = np.ascontiguousarray(plain.data, dtype="<f8")
        if arr.shape != (self.slots,):
            raise BackendError(f"Expected constant vector of shape ({self.slots},), got {arr.shape}")
        raw = arr.tobytes(order="C")
        digest = hashlib.sha256(raw).hexdigest()
        existing = self._const_by_digest.get(digest)
        if existing is not None:
            return existing
        name = f"k{len(self.consts)}"
        self._const_by_digest[digest] = name
        self.consts[name] = HefraConst(name=name, data=arr, raw_bytes=raw, digest=digest)
        return name

    def _make_input(self, index: int) -> HefraCipher:
        return HefraCipher(self, f"x{index}", is_input=True, depth=0, mul_cc_depth=0)

    def _emit(self, op: str, args: tuple[str, ...], *, depth: int, mul_cc_depth: int,
              step: int | None = None, target_level: int | None = None,
              real_projection: bool = False) -> HefraCipher:
        if self.op_context is not None:
            self.statement_starts.setdefault(self.op_context, self._next_vid)
        vid = self._new_vid()
        self.ops.append(HefraOp(
            result=vid, op=op, args=args, step=step,
            target_level=target_level, real_projection=bool(real_projection),
        ))
        self._max_depth = max(self._max_depth, depth)
        self._max_mul_cc_depth = max(self._max_mul_cc_depth, mul_cc_depth)
        return HefraCipher(self, vid, depth=depth, mul_cc_depth=mul_cc_depth)

    def _apply(self, kind: str, left, right=None, *, step: int | None = None) -> HefraCipher:
        if kind == "neg":
            self._counters.record("neg")
            return self._emit("neg", (left.vid,), depth=left.depth, mul_cc_depth=left.mul_cc_depth)

        if kind == "rot":
            signed = normalize_rotation_step(step, self.slots)
            if signed == 0:
                return left
            self._counters.record("rot", signed)
            self._signed_rot_steps.add(signed)
            return self._emit("rotate", (left.vid,), depth=left.depth, mul_cc_depth=left.mul_cc_depth, step=signed)

        if kind == "boot":
            if not self.allow_bootstrap:
                raise BackendError(
                    "fhe.bootstrap is rejected by hefra main Gate 1A; "
                    "pass allow_bootstrap=True only when targeting a bootstrap-enabled hefra build"
                )
            if self.bootstrap_target_level is None and not self.bootstrap_real_projection:
                raise BackendError("bootstrap_target_level must be set when allow_bootstrap=True")
            if self.bootstrap_input_level is not None:
                left = self._emit("mod_drop", (left.vid,), depth=left.depth, mul_cc_depth=left.mul_cc_depth,
                                  target_level=self.bootstrap_input_level)
            self._counters.record("boot")
            return self._emit(
                "bootstrap",
                (left.vid,),
                depth=0,
                mul_cc_depth=0,
                target_level=None if self.bootstrap_target_level is None else int(self.bootstrap_target_level),
                real_projection=self.bootstrap_real_projection,
            )

        if kind == "add":
            self._counters.record("add")
            if isinstance(right, _Plain):
                cname = self._register_const(right)
                return self._emit("add_plain", (left.vid, cname), depth=left.depth, mul_cc_depth=left.mul_cc_depth)
            return self._emit(
                "add",
                (left.vid, right.vid),
                depth=max(left.depth, right.depth),
                mul_cc_depth=max(left.mul_cc_depth, right.mul_cc_depth),
            )

        if kind == "sub":
            self._counters.record("sub")
            if isinstance(left, _Plain):
                # hefra.sub_plain is (ct, pt) -> ct - pt; left - right = (-right) + left
                cname = self._register_const(left)
                neg_right = self._emit("neg", (right.vid,), depth=right.depth, mul_cc_depth=right.mul_cc_depth)
                return self._emit(
                    "add_plain",
                    (neg_right.vid, cname),
                    depth=right.depth,
                    mul_cc_depth=right.mul_cc_depth,
                )
            if isinstance(right, _Plain):
                cname = self._register_const(right)
                return self._emit("sub_plain", (left.vid, cname), depth=left.depth, mul_cc_depth=left.mul_cc_depth)
            return self._emit(
                "sub",
                (left.vid, right.vid),
                depth=max(left.depth, right.depth),
                mul_cc_depth=max(left.mul_cc_depth, right.mul_cc_depth),
            )

        if kind == "mul_cc":
            self._counters.record("mul_cc")
            depth = max(left.depth, right.depth) + 1
            mul_cc_depth = max(left.mul_cc_depth, right.mul_cc_depth) + 1
            if left is right or left.vid == right.vid:
                return self._emit("square", (left.vid,), depth=depth, mul_cc_depth=mul_cc_depth)
            return self._emit("mul", (left.vid, right.vid), depth=depth, mul_cc_depth=mul_cc_depth)

        if kind == "mul_cp":
            self._counters.record("mul_cp")
            cname = self._register_const(right)
            return self._emit(
                "mul_plain",
                (left.vid, cname),
                depth=left.depth + 1,
                mul_cc_depth=left.mul_cc_depth,
            )

        raise BackendError(f"Unsupported operation kind: {kind!r}")

    def stats(self) -> dict:
        out = self._counters.stats(len(self.consts))
        out["rot_steps"] = sorted(self._signed_rot_steps)
        out["hefra_ops"] = len(self.ops)
        out["max_depth"] = self._max_depth
        out["max_mul_cc_depth"] = self._max_mul_cc_depth
        out["inputs"] = len(self._inputs)
        out["outputs"] = 0 if self._outputs is None else len(self._outputs)
        return out
