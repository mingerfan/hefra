#!/usr/bin/env python3
"""B3 test driver. Refresh is a host fixture, never an FHE/IR operation."""

import argparse
from math import isqrt
from time import perf_counter
from typing import Protocol

import numpy as np

if not __package__:  # direct python benchmarks/.../run.py
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._single_track_driver import add_benchmark_arguments, benchmark_mode, run_compiled

if __package__:
    from .bsgs_ops import Ct, FheEngine, Layout, PlaintextFheEngine, packed_avgpool, packed_fc
    from .poly_act import recipe
    from .resnet20_arch import (PackedHead, PackedStem, Segment, required_rotations,
                                seeded_resnet20, synthetic_input)
else:
    from bsgs_ops import Ct, FheEngine, Layout, PlaintextFheEngine, packed_avgpool, packed_fc
    from poly_act import recipe
    from resnet20_arch import (PackedHead, PackedStem, Segment, required_rotations,
                               seeded_resnet20, synthetic_input)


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


def _compile(model, slots, act, width):
    if width == 32:
        return model.compile(slots, act)
    # Same layers and P02 boundaries; only the input lattice shrinks.
    stem = PackedStem(model.stem.compile(Layout((3, width, width), slots)), act)
    layout = stem.output
    segments = []
    for i, stage in enumerate(model.stages, 1):
        blocks = []
        for block in stage:
            blocks.append(block.compile(layout, act))
            layout = blocks[-1].output
        name, first = ("stem-stage1a", (stem, blocks[0])) if i == 1 else (f"stage{i}a", (blocks[0],))
        segments.extend((Segment(name, first), Segment(f"stage{i}b", tuple(blocks[1:]))))
    pool = packed_avgpool(layout)
    head = PackedHead(pool, packed_fc(pool.output, model.fc_weights, model.fc_bias))
    return (*segments, Segment("head", (head,)))


def main(argv=None, *, publish=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_arguments(parser)
    parser.add_argument("--small", action="store_true", help="default to N=512 instead of N=32768")
    parser.add_argument("--slots", type=int, help="override S (N/2); shrink spatial width if needed")
    parser.add_argument("--degree", type=int, choices=(3, 7), default=3)
    parser.add_argument("--samples", type=int, default=1, help="number of seeded inputs")
    args = parser.parse_args(argv)
    status = benchmark_mode(parser, args)
    if status is not None:
        return status
    if args.samples < 1:
        parser.error("--samples must be positive")
    slots = (256 if args.small else 16384) if args.slots is None else args.slots
    if not 64 <= slots <= 32768 or slots & (slots - 1):
        parser.error("--slots must be a power of two in [64, 32768]")
    # A power-of-two image width keeps both stride-2 transitions in bounds.
    width = min(32, 1 << (isqrt(slots // 16).bit_length() - 1))
    act = recipe(degree=args.degree)
    model = seeded_resnet20()
    segments = _compile(model, slots, act, width)
    expected_steps = required_rotations(segments)
    if args.backend != 'plain':
        # The last activation of each BasicBlock is its segment's boundary;
        # the head instead returns the ten FC logits in the leading slots.
        boundaries = ['head.fc' if s.name == 'head' else s.layers[-1].name + '.act2' for s in segments]
        samples = []
        for seed in range(args.samples):
            x = synthetic_input(seed)[:, :width, :width]
            reference = {}
            model.direct(x, act, reference.__setitem__)
            expected = [s.output.pack(reference[k]) for s, k in zip(segments, boundaries, strict=True)]
            exact = model.direct(x, lambda a: np.maximum(a, 0.0))
            samples.append((segments[0].input.pack(x), expected, int(np.argmax(exact))))
        return run_compiled(args, 'b3', slots, [(s.name, s) for s in segments], samples, publish)

    engine = PlainStageEngine(slots)
    times = dict.fromkeys((s.name for s in segments), 0.0)
    agreement = 0
    error = 0.0
    for seed in range(args.samples):
        x = synthetic_input(seed)[:, :width, :width]
        reference = {}
        model.direct(x, act, reference.__setitem__)
        trace_errors = {}

        def check(name, layout, ct):
            trace_errors[name] = float(np.max(np.abs(layout.unpack(ct) - reference[name])))
            return ct

        def timing(name, elapsed):
            times[name] += elapsed

        ct = execute_staged(engine, segments, segments[0].input.pack(x), trace=check, stage_timing=timing)
        if trace_errors.keys() != reference.keys():
            raise RuntimeError('packed and direct traces cover different layers')
        error = max(error, *trace_errors.values())
        logits = segments[-1].output.unpack(ct)
        exact_relu = model.direct(x, lambda a: np.maximum(a, 0.0))
        agreement += int(np.argmax(logits) == np.argmax(exact_relu))

    print(f"B3 ResNet-20 backend={args.backend} S={slots} N={slots * 2} "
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
