#!/usr/bin/env python3
"""B2: a pure leveled slice of the first CIFAR-10 ResNet-20 stage."""

import argparse
from math import isqrt
from time import perf_counter

import numpy as np

from hefra.runtime_bridge import RuntimeFheEngine, add_runtime_arguments, runtime_metric_fields

if __package__:
    from .model import PlaintextFheEngine, seeded_fixture
else:
    from model import PlaintextFheEngine, seeded_fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser)
    parser.add_argument("--blocks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--small", action="store_true", help="default to N=512 instead of N=32768")
    parser.add_argument("--slots", type=int, help="override S (N/2); shrink spatial width if needed")
    parser.add_argument("--degree", type=int, choices=(3, 7), default=3)
    args = parser.parse_args(argv)

    slots = (256 if args.small else 16384) if args.slots is None else args.slots
    if not 16 <= slots <= 32768 or slots & (slots - 1):
        parser.error("--slots must be a power of two in [16, 32768]")
    width = min(32, isqrt(slots // 16))
    stage, x = seeded_fixture(args.blocks, slots, width=width, degree=args.degree)
    rotations = stage.required_rotations()
    packed = stage.layout.pack(x)

    def execute(engine, ct):
        start = perf_counter()
        out = stage(engine, ct)
        return out, 1e3 * (perf_counter() - start)

    if args.backend == "plain":
        engine = PlaintextFheEngine(slots)
        out, ms = execute(engine, packed)
        metrics, tol = "", 1e-10
    else:
        with RuntimeFheEngine(slots, stage.depth, backend=args.backend, catalog=args.catalog,
                              num_gpus=args.num_gpus, lib_path=args.lib_path, rotations=rotations) as engine:
            ct, ms = execute(engine, engine.encrypt(packed))
            engine.steady_exec_ms = ms
            out = engine.decrypt(ct)
            metrics, tol = " " + runtime_metric_fields(engine), 1e-7
    error = float(np.max(np.abs(stage.layout.unpack(out) - stage.direct(x))))
    print(f"B2 blocks={args.blocks} shape={stage.layout.shape} N={2 * slots} S={slots} "
          f"backend={args.backend} depth={stage.depth} rotations={engine.rotation_count} "
          f"rotation_keys={len(rotations)} plaintexts={engine.plaintext_count} "
          f"max_abs_error={error:.3e} execution_ms={ms:.2f}{metrics}")
    return int(not (error < tol and stage.depth <= 16 and engine.rotation_steps == rotations))


if __name__ == "__main__":
    raise SystemExit(main())
