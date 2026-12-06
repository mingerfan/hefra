#!/usr/bin/env python3
"""B1: one packed convolution, polynomial activation and a leveled skip."""

import argparse
from time import perf_counter

import numpy as np

if __package__:
    from .model import PlaintextFheEngine, conv2d, seeded_fixture
else:
    from model import PlaintextFheEngine, conv2d, seeded_fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("plain",), default="plain")
    parser.add_argument("--shape", choices=("small", "full"), default="full")
    parser.add_argument("--slots", type=int, help="override S (N/2)")
    parser.add_argument("--degree", type=int, choices=(3, 7), default=7)
    args = parser.parse_args(argv)
    shape, default_slots = ((4, 8, 8), 256) if args.shape == "small" else ((16, 32, 32), 16384)
    slots = default_slots if args.slots is None else args.slots
    if slots < np.prod(shape):
        parser.error("input does not fit in --slots")

    block, x, weights, bias = seeded_fixture(shape, slots, degree=args.degree)
    layout = block.conv.layout
    engine = PlaintextFheEngine(slots)
    observed = []
    ct = layout.pack(x)
    start = perf_counter()
    out = block(engine, ct, observed.append)
    ms = 1e3 * (perf_counter() - start)
    expected = conv2d(x, weights, bias, pad=1)
    conv_error = float(np.max(np.abs(layout.unpack(observed[0]) - expected)))
    error = float(np.max(np.abs(layout.unpack(out) - (x + block.act(expected)))))
    rotations = block.required_rotations()
    print(f"B1 shape={shape} N={2 * slots} backend={args.backend} depth={block.depth} "
          f"rotations={engine.rotation_count} rotation_keys={len(rotations)} "
          f"plaintexts={engine.plaintext_count} conv_max_abs_error={conv_error:.3e} "
          f"max_abs_error={error:.3e} execution_ms={ms:.2f}")
    return int(not (max(error, conv_error) < 1e-11 and engine.rotation_steps == rotations))


if __name__ == "__main__":
    raise SystemExit(main())
