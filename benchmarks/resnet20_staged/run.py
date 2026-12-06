#!/usr/bin/env python3
"""B3 test driver. Refresh is a host fixture, never an FHE/IR operation."""

import argparse
from time import perf_counter
from typing import Protocol

import numpy as np

if __package__:
    from .bsgs_ops import Ct, FheEngine, PlaintextFheEngine
    from .poly_act import recipe
    from .resnet20_arch import required_rotations, seeded_resnet20, synthetic_input
else:
    from bsgs_ops import Ct, FheEngine, PlaintextFheEngine
    from poly_act import recipe
    from resnet20_arch import required_rotations, seeded_resnet20, synthetic_input


class StageEngine(FheEngine[Ct], Protocol[Ct]):
    def refresh_stage(self, ct: Ct, stage_name: str) -> Ct:
        """Host decrypt -> encode -> encrypt for the next segment (stage_name)."""
        ...


class PlainStageEngine(PlaintextFheEngine):
    def refresh_stage(self, ct, stage_name):
        return ct.copy()


def execute_staged(engine: StageEngine, segments, ct, *, trace=None, stage_timing=None):
    """Invoke independent leveled segments; refresh only between them.

    A real driver can substitute precompiled Stage 1 executors for the
    callable segments. Keep decryption/re-encryption in refresh_stage.
    """
    for i, segment in enumerate(segments):
        if i:
            ct = engine.refresh_stage(ct, segment.name)
        start = perf_counter()
        ct = segment(engine, ct, trace) if trace is not None else segment(engine, ct)
        if stage_timing is not None:
            stage_timing(segment.name, perf_counter() - start)
    return ct


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("plain",), default="plain")
    parser.add_argument("--slots", type=int, choices=(16384, 32768), default=16384)
    parser.add_argument("--degree", type=int, choices=(3, 7), default=3)
    parser.add_argument("--samples", type=int, default=1, help="number of seeded inputs")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")

    act = recipe(degree=args.degree)
    model = seeded_resnet20()
    segments = model.compile(args.slots, act)
    engine = PlainStageEngine(args.slots)
    expected_steps = required_rotations(segments)
    times = dict.fromkeys((s.name for s in segments), 0.0)
    agreement = 0
    error = 0.0
    for seed in range(args.samples):
        x = synthetic_input(seed)
        reference = {}
        model.direct(x, act, reference.__setitem__)
        trace_errors = {}

        def check(name, layout, vec):
            trace_errors[name] = float(np.max(np.abs(layout.unpack(vec) - reference[name])))

        def timing(name, elapsed):
            times[name] += elapsed

        ct = execute_staged(engine, segments, segments[0].input.pack(x), trace=check, stage_timing=timing)
        if trace_errors.keys() != reference.keys():
            raise RuntimeError("packed and direct traces cover different layers")
        error = max(error, *trace_errors.values())
        exact_relu = model.direct(x, lambda a: np.maximum(a, 0.0))
        agreement += int(np.argmax(segments[-1].output.unpack(ct)) == np.argmax(exact_relu))

    print(f"B3 ResNet-20 backend={args.backend} S={args.slots} N={args.slots * 2} "
          f"degree={args.degree} samples={args.samples} (test-driver refresh; interactive)")
    for s in segments:
        print(f"  {s.name}: depth={s.depth} rotation_keys={len(s.required_rotations())} "
              f"verified_execution_ms={1e3 * times[s.name] / args.samples:.2f}/sample")
    print(f"rotations={engine.rotation_count} rotation_keys={len(expected_steps)} "
          f"plaintexts={engine.plaintext_count} max_abs_error={error:.3e} "
          f"top1_agreement={agreement}/{args.samples} activation_eps={act.eps:.4g}")
    return int(not (error < 1e-10 and engine.rotation_steps == expected_steps and
                    all(s.depth <= 16 for s in segments)))


if __name__ == "__main__":
    raise SystemExit(main())
