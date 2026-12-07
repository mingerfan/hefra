#!/usr/bin/env python3
"""B1: one packed convolution, polynomial activation and a leveled skip."""

import argparse
from time import perf_counter

import numpy as np

from hefra.runtime_bridge import RuntimeFheEngine, add_runtime_arguments, runtime_metric_fields

if __package__:
    from .model import PlaintextFheEngine, conv2d, seeded_fixture
else:
    from model import PlaintextFheEngine, conv2d, seeded_fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser)
    parser.add_argument("--shape", choices=("small", "full"))
    parser.add_argument("--small", action="store_true", help="use the N=512 fixture")
    parser.add_argument("--slots", type=int, help="override S (N/2)")
    parser.add_argument("--degree", type=int, choices=(3, 7), default=7)
    args = parser.parse_args(argv)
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
    observed = []

    def execute(engine, ct):
        start = perf_counter()
        out = block(engine, ct, observed.append)
        return out, 1e3 * (perf_counter() - start)

    if args.backend == "plain":
        engine = PlaintextFheEngine(slots)
        out, ms = execute(engine, packed)
        conv, metrics, tol = observed[0], "", 1e-11
    else:
        with RuntimeFheEngine(slots, block.depth, backend=args.backend, catalog=args.catalog,
                              num_gpus=args.num_gpus, lib_path=args.lib_path, rotations=rotations) as engine:
            ct, ms = execute(engine, engine.encrypt(packed))
            engine.steady_exec_ms = ms
            out, conv = engine.decrypt(ct), engine.decrypt(observed[0])
            metrics, tol = " " + runtime_metric_fields(engine), 1e-7

    expected = conv2d(x, weights, bias, pad=1)
    conv_error = float(np.max(np.abs(layout.unpack(conv) - expected)))
    error = float(np.max(np.abs(layout.unpack(out) - (x + block.act(expected)))))
    print(f"B1 shape={shape} N={2 * slots} S={slots} backend={args.backend} depth={block.depth} "
          f"rotations={engine.rotation_count} rotation_keys={len(rotations)} "
          f"plaintexts={engine.plaintext_count} conv_max_abs_error={conv_error:.3e} "
          f"max_abs_error={error:.3e} execution_ms={ms:.2f}{metrics}")
    return int(not (max(error, conv_error) < tol and engine.rotation_steps == rotations))


if __name__ == "__main__":
    raise SystemExit(main())
