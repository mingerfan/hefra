#!/usr/bin/env python3
"""B2: a pure leveled slice of the first CIFAR-10 ResNet-20 stage."""

import argparse
from time import perf_counter

import numpy as np

if __package__:
    from .model import PlaintextFheEngine, seeded_fixture
else:
    from model import PlaintextFheEngine, seeded_fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("plain",), default="plain")
    parser.add_argument("--blocks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--slots", type=int, choices=(16384, 32768), default=16384)
    parser.add_argument("--degree", type=int, choices=(3, 7), default=3)
    args = parser.parse_args(argv)

    stage, x = seeded_fixture(args.blocks, args.slots, degree=args.degree)
    engine = PlaintextFheEngine(args.slots)
    ct = stage.layout.pack(x)
    start = perf_counter()
    out = stage(engine, ct)
    ms = 1e3 * (perf_counter() - start)
    error = float(np.max(np.abs(stage.layout.unpack(out) - stage.direct(x))))
    rotations = stage.required_rotations()
    print(f"B2 blocks={args.blocks} shape={stage.layout.shape} N={2 * args.slots} "
          f"backend={args.backend} depth={stage.depth} rotations={engine.rotation_count} "
          f"rotation_keys={len(rotations)} plaintexts={engine.plaintext_count} "
          f"max_abs_error={error:.3e} execution_ms={ms:.2f}")
    return int(not (error < 1e-10 and stage.depth <= 16 and engine.rotation_steps == rotations))


if __name__ == "__main__":
    raise SystemExit(main())
