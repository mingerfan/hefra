"""The custom-call workload that exercises external-kernel slots end to end.

``custom_double``: y = rescale(x * w1); z = arthas.double@1(y); out = rescale(z * w2),
so the reference is ``2 * x * w1 * w2``. The call ``arthas.double@1`` is a Route B
logical import (research): Stage 1 records only its contract; the kernel comes
from a slot workspace at Stage 2. Its contract declares the exact numerical
transfer (one canonical self-add), and the kernel is checked against it bit for
bit on random canonical residues (``unit_stage1``) before any model uses it.
"""
from __future__ import annotations

import warnings

SEMANTIC_ID = "arthas.double@1"
DEPTH = 2


def contract():
    from hefra.stage1.native import CustomContract, NumericalTransfer
    return CustomContract(SEMANTIC_ID, numerical_transfer=NumericalTransfer(1))


def registry():
    from hefra.stage1.native import CustomCall, CustomRegistry
    return CustomRegistry([CustomCall(contract(), "B")])


def fixture(slots: int, seed: int = 0):
    import numpy as np
    rng = np.random.default_rng(seed + 7919)
    x, w1, w2 = (rng.uniform(-1.0, 1.0, slots) for _ in range(3))
    return x, w1, w2, 2.0 * x * w1 * w2


def _compile(fn, out, ctx, profile):
    from hefra.stage1.native import compile_stage1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Unknown.*")
        return compile_stage1(fn, out, context=ctx, profile=profile, custom_calls=registry(), allow_research=True)


def model_stage1(out, slots: int, catalog: str, w1, w2):
    """Stage 1 of the network; returns (artifact, ctx)."""
    from benchmarks._native_dsl_engine import NativeDslEngine, make_benchmark_context
    from hefra.dsl.native import fhe, fhe_func

    ctx, profile = make_benchmark_context(2 * slots, DEPTH, catalog)

    @fhe_func(scheme="ckks", logN=slots.bit_length(), input_bounds={"x": (-1.0, 1.0)})
    def custom_double(x: fhe.Ciphertext):
        engine = NativeDslEngine(slots)
        y = engine.rescale(engine.mul_plain(x, w1))
        y = fhe.custom_call(SEMANTIC_ID, y)
        return engine.rescale(engine.mul_plain(y, w2))

    return _compile(custom_double, out, ctx, profile), ctx


def unit_stage1(out, slots: int, catalog: str):
    """Stage 1 of the kernel unit test: one call on a fresh top-level ciphertext."""
    from benchmarks._native_dsl_engine import make_benchmark_context
    from hefra.dsl.native import fhe, fhe_func

    ctx, profile = make_benchmark_context(2 * slots, DEPTH, catalog)

    @fhe_func(scheme="ckks", logN=slots.bit_length(), input_bounds={"x": (-1.0, 1.0)})
    def custom_double_unit(x: fhe.Ciphertext):
        return fhe.custom_call(SEMANTIC_ID, x)

    return _compile(custom_double_unit, out, ctx, profile), ctx


def context_record(ctx) -> dict:
    """What a slot build needs to know about the prime catalogue (for arthas_primes.cuh)."""
    def ints(items):
        return [int(q) if not isinstance(q, dict) else int(q["value"]) for q in items]
    return {"context_id": ctx.context_id, "ring_degree": ctx.N, "working_primes": ints(ctx.working_prime_universe),
            "special_primes": ints(ctx.ordered_P)}
