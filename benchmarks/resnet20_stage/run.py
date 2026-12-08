#!/usr/bin/env python3
"""B2: a pure leveled slice of the first CIFAR-10 ResNet-20 stage."""

import argparse
from math import isqrt
from time import perf_counter

import numpy as np

if not __package__:  # direct python benchmarks/.../run.py
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._single_track_driver import add_benchmark_arguments, benchmark_mode, run_compiled

if __package__:
    from .model import PlaintextFheEngine, seeded_fixture
else:
    from model import PlaintextFheEngine, seeded_fixture


def main(argv=None, *, publish=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_arguments(parser)
    parser.add_argument("--blocks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--small", action="store_true", help="default to N=512 instead of N=32768")
    parser.add_argument("--slots", type=int, help="override S (N/2); shrink spatial width if needed")
    parser.add_argument("--degree", type=int, choices=(3, 7), default=3)
    args = parser.parse_args(argv)
    status = benchmark_mode(parser, args)
    if status is not None:
        return status

    slots = (256 if args.small else 16384) if args.slots is None else args.slots
    if not 16 <= slots <= 32768 or slots & (slots - 1):
        parser.error("--slots must be a power of two in [16, 32768]")
    width = min(32, isqrt(slots // 16))
    stage, x = seeded_fixture(args.blocks, slots, width=width, degree=args.degree)
    rotations = stage.required_rotations()
    packed = stage.layout.pack(x)

    expected = stage.direct(x)
    if args.backend != 'plain':
        samples = [(packed, [stage.layout.pack(expected)], None)]
        return run_compiled(args, 'b2', slots, [('b2', stage)], samples, publish)

    engine = PlaintextFheEngine(slots)
    start = perf_counter()
    out = stage(engine, packed)
    ms = 1e3 * (perf_counter() - start)
    error = float(np.max(np.abs(stage.layout.unpack(out) - expected)))
    print(f"B2 blocks={args.blocks} shape={stage.layout.shape} N={2 * slots} S={slots} "
          f"backend={args.backend} depth={stage.depth} rotations={engine.rotation_count} "
          f"rotation_keys={len(rotations)} plaintexts={engine.plaintext_count} "
          f"max_abs_error={error:.3e} execution_ms={ms:.2f}")
    return int(not (error < 1e-10 and stage.depth <= 16 and engine.rotation_steps == rotations))


if __name__ == "__main__":
    raise SystemExit(main())
