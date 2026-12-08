#!/usr/bin/env python3
"""B1: one packed convolution, polynomial activation and a leveled skip."""

import argparse
from time import perf_counter

import numpy as np

if not __package__:  # direct python benchmarks/.../run.py
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._single_track_driver import add_benchmark_arguments, benchmark_mode, run_compiled

if __package__:
    from .model import PlaintextFheEngine, conv2d, seeded_fixture
else:
    from model import PlaintextFheEngine, conv2d, seeded_fixture


def main(argv=None, *, publish=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_arguments(parser)
    parser.add_argument("--shape", choices=("small", "full"))
    parser.add_argument("--small", action="store_true", help="use the N=512 fixture")
    parser.add_argument("--slots", type=int, help="override S (N/2)")
    parser.add_argument("--degree", type=int, choices=(3, 7), default=7)
    args = parser.parse_args(argv)
    status = benchmark_mode(parser, args)
    if status is not None:
        return status
    small = args.small or args.shape == "small" or (args.shape is None and args.slots is not None and args.slots < 16384)
    shape, default_slots = ((4, 8, 8), 256) if small else ((16, 32, 32), 16384)
    slots = default_slots if args.slots is None else args.slots
    if slots < np.prod(shape):
        parser.error("input does not fit in --slots")
    if args.backend != "plain" and (slots > 32768 or slots & (slots - 1)):
        parser.error("real CKKS requires a power-of-two --slots <= 32768")

    block, x, weights, bias = seeded_fixture(shape, slots, degree=args.degree)
    layout = block.conv.layout
    rotations = block.required_rotations()
    packed = layout.pack(x)
    expected = conv2d(x, weights, bias, pad=1)
    if args.backend != 'plain':
        samples = [(packed, [layout.pack(x + block.act(expected))], None)]
        return run_compiled(args, 'b1', slots, [('b1', block)], samples, publish)

    observed = []
    engine = PlaintextFheEngine(slots)
    start = perf_counter()
    out = block(engine, packed, observed.append)
    ms = 1e3 * (perf_counter() - start)
    conv_error = float(np.max(np.abs(layout.unpack(observed[0]) - expected)))
    error = float(np.max(np.abs(layout.unpack(out) - (x + block.act(expected)))))
    print(f"B1 shape={shape} N={2 * slots} S={slots} backend={args.backend} depth={block.depth} "
          f"rotations={engine.rotation_count} rotation_keys={len(rotations)} "
          f"plaintexts={engine.plaintext_count} conv_max_abs_error={conv_error:.3e} "
          f"max_abs_error={error:.3e} execution_ms={ms:.2f}")
    return int(not (max(error, conv_error) < 1e-11 and engine.rotation_steps == rotations))


if __name__ == "__main__":
    raise SystemExit(main())
