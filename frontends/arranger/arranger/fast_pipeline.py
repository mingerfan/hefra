"""P0-2 offline generation accelerator: vectorized batch Mock, two-stage screening,
warm-start template cache, and concurrent deepseek-flash candidate evaluation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Callable, Mapping, Sequence

import numpy as np

from .backends.base import BackendError, _Cipher, _Plain
from .backends.mock import MockBackend
from .lower import decode_outputs, lower, pack_inputs


class _FastMockCipher(_Cipher):
    __slots__ = ("value",)

    def __init__(self, backend, value: np.ndarray, *, is_input: bool = False):
        super().__init__(backend, is_input=is_input)
        self.value = value


class FastBatchedMockBackend(MockBackend):
    """Zero-redundant-copy vectorized (batch, slots) MockBackend with exact float64 parity.

    Eliminates per-op array copies and per-op full-tensor isfinite scans during lowering,
    validating finiteness once at bind() and output() while producing bit-identical results
    to MockBackend(slots, batch=B).
    """

    def _make_input(self, index):
        if self._bound is None or index >= len(self._bound):
            raise BackendError("Bind an input vector before requesting its index")
        return self._record_node(_FastMockCipher(self, self._bound[index], is_input=True))

    def _record_node(self, value):
        nid = self._nid
        self._nid += 1
        if nid in self.watch:
            self.watch_max[nid] = float(np.max(np.abs(value.value)))
            if self.noise is not None:
                sigma, seed = self.noise
                noise = np.random.default_rng(seed + nid).normal(0, sigma, value.value.shape)
                return _FastMockCipher(self, value.value + noise, is_input=value.is_input)
        return value

    def _apply(self, kind, left, right=None, *, step=None):
        x = left.data if isinstance(left, _Plain) else left.value
        if kind == "add":
            y = right.data if isinstance(right, _Plain) else right.value
            out = x + y
        elif kind == "sub":
            y = right.data if isinstance(right, _Plain) else right.value
            out = x - y
        elif kind in ("mul_cc", "mul_cp"):
            y = right.data if isinstance(right, _Plain) else right.value
            out = x * y
        elif kind == "neg":
            out = -x
        elif kind == "rot":
            out = np.roll(x, -step, axis=-1)
        elif kind == "boot":
            out = x.copy()
        else:
            raise BackendError(f"Unknown operation {kind}")
        return self._record_node(_FastMockCipher(self, out))

    def output(self, values):
        super().output(values)
        for v in self._outputs:
            if not np.isfinite(v.value).all():
                raise BackendError("FastBatchedMockBackend produced a nonfinite output")


def evaluate_program_batched(
    program,
    weights: Mapping[str, np.ndarray],
    inputs_batch: np.ndarray,
    *,
    approximations: dict | None = None,
    chunk_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Evaluate a PT-DSL program over a batch of samples using FastBatchedMockBackend."""
    t0 = perf_counter()
    n = len(inputs_batch)
    if n == 0:
        raise ValueError("inputs_batch must be nonempty")
    chunks: list[np.ndarray] = []
    for start in range(0, n, chunk_size):
        sub = inputs_batch[start : start + chunk_size]
        packed = pack_inputs(program, [sub])
        backend = FastBatchedMockBackend(program.header.slots, batch=len(sub))
        backend.bind(packed)
        _, out_layouts = lower(program, weights, backend, frozen_approximations=approximations)
        decoded = decode_outputs(backend.outputs, out_layouts)[0]
        chunks.append(decoded)
        backend.release_batch()
    return np.concatenate(chunks, axis=0), round(perf_counter() - t0, 4)


def select_extremal_indices(samples: np.ndarray, k: int = 6) -> list[int]:
    """Deterministically select up to k extremal samples (max L2, max abs, min L2, spread)."""
    n = len(samples)
    if n <= k:
        return list(range(n))
    flat = samples.reshape(n, -1)
    l2 = np.linalg.norm(flat, axis=1)
    linf = np.max(np.abs(flat), axis=1)
    chosen: list[int] = []
    for idx in (
        list(np.argsort(-linf)[: max(2, k // 2)])
        + list(np.argsort(-l2)[: max(2, k // 3)])
        + [int(np.argmin(l2)), 0, n - 1]
    ):
        i = int(idx)
        if i not in chosen:
            chosen.append(i)
        if len(chosen) >= k:
            break
    return chosen[:k]


@dataclass(frozen=True)
class ScreeningResult:
    candidate_id: str
    passed_screen: bool
    passed_full: bool
    screen_rel_l2: float
    full_rel_l2: float | None
    screen_s: float
    full_s: float
    outputs: np.ndarray | None


def two_stage_screen_and_verify(
    candidates: Sequence[tuple[str, object, dict | None]],
    weights: Mapping[str, np.ndarray],
    holdout_inputs: np.ndarray,
    holdout_exact_outputs: np.ndarray,
    *,
    screen_k: int = 6,
    max_rel_l2: float = 0.08,
    max_screen_rel_l2: float | None = None,
    chunk_size: int = 32,
) -> list[ScreeningResult]:
    """Two-stage vectorized holdout evaluation: fast extremal screen, then full verify on survivors."""
    screen_limit = max_rel_l2 * 1.25 if max_screen_rel_l2 is None else max_screen_rel_l2
    ext_idx = select_extremal_indices(holdout_inputs, k=screen_k)
    sub_x = holdout_inputs[ext_idx]
    sub_ref = holdout_exact_outputs[ext_idx]
    sub_norm = max(float(np.linalg.norm(sub_ref)), 1e-12)
    full_norm = max(float(np.linalg.norm(holdout_exact_outputs)), 1e-12)

    results: list[ScreeningResult] = []
    for cid, prog, approx in candidates:
        sub_out, s_s = evaluate_program_batched(prog, weights, sub_x, approximations=approx, chunk_size=len(sub_x))
        s_err = float(np.linalg.norm(sub_out - sub_ref) / sub_norm)
        if s_err > screen_limit or not np.isfinite(s_err):
            results.append(ScreeningResult(cid, False, False, s_err, None, s_s, 0.0, None))
            continue
        full_out, f_s = evaluate_program_batched(
            prog, weights, holdout_inputs, approximations=approx, chunk_size=chunk_size,
        )
        f_err = float(np.linalg.norm(full_out - holdout_exact_outputs) / full_norm)
        results.append(
            ScreeningResult(cid, True, bool(f_err <= max_rel_l2), s_err, f_err, s_s, f_s, full_out)
        )
    return results


def structural_cache_key(op_kinds: Sequence[str], shapes: Sequence[tuple[int, ...]], slots: int, crypto_profile: str) -> str:
    payload = json.dumps(
        {"ops": list(op_kinds), "shapes": [list(s) for s in shapes], "slots": int(slots), "crypto": crypto_profile},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


class TemplateWarmStartCache:
    """Disk-backed warm-start cache mapping structural signatures to validated PT-DSL templates."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        if self.path.is_file():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, entry: dict) -> None:
        self._data[key] = dict(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")


def parallel_flash_candidates(
    client_factory: Callable[[], object],
    prompts: Sequence[tuple[str, str, str]],
    *,
    max_workers: int = 3,
) -> list[dict]:
    """Dispatch multiple independent deepseek-flash candidate synthesis calls concurrently.

    Each item in ``prompts`` is ``(candidate_id, system_prompt, user_prompt)``.
    The client's file-locked ledger ensures strict budget accounting across worker threads.
    """
    if not prompts:
        return []
    workers = max(1, min(int(max_workers), len(prompts)))

    def _run_one(item: tuple[str, str, str]) -> dict:
        cid, sys_p, usr_p = item
        t0 = perf_counter()
        client = client_factory()
        reply = client.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            purpose=f"p02_parallel:{cid}",
        )
        return {
            "candidate_id": cid,
            "content": reply.get("content", ""),
            "model": reply.get("model"),
            "elapsed_s": round(perf_counter() - t0, 3),
            "usage": reply.get("usage") or {},
        }

    if workers == 1:
        return [_run_one(p) for p in prompts]

    out_by_id: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, p): p[0] for p in prompts}
        for fut in as_completed(futs):
            res = fut.result()
            out_by_id[res["candidate_id"]] = res
    return [out_by_id[p[0]] for p in prompts]
