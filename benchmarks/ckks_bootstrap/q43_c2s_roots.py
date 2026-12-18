"""Offline reproduction of L0 roots, not a source of trust at load time.

Run --q43 only on a large-memory build server. The default uses SIGNED512.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import math

import numpy as np

from benchmarks.ckks_bootstrap.wide import context
from hefra.stage1 import scale_bits
from hefra.stage1._native_s2c_first import _angle_scale, _diagonals, REAL_DROPS, REAL_EXIT
from hefra.stage1._native_wide_encoding import WideEncoder
from hefra.stage1.nonlinear import digest


def derive(ctx):
    slots = ctx.N//2
    bottom = math.prod(ctx.basis_at_level[0])
    s = 2.**40
    for level, desired in zip((3, 2, 1), (2.**49, 2.**60, bottom/32), strict=True):
        d = ctx.divisor(level)
        s = s * (d*desired/s) / d
    gain = s/(bottom*2*17*slots)
    strides = (8, 2, 1) if slots == 256 else (1024, 32, 1)
    targets = (2.**67, 2.**80, _angle_scale(ctx, REAL_DROPS, REAL_EXIT))
    with WideEncoder(ctx) as encoder:
        for level, stride, desired, factor in zip((39, 38, 37), strides, targets, (1., 2.**-6, gain*64), strict=True):
            d = ctx.divisor(level)
            scale = d*desired/s
            raw, encoded = [], []
            for k, diag in sorted(_diagonals(stride, True, slots).items()):
                shift = k - k % (8*stride)
                if level < 39 and shift >= slots//2:
                    shift -= slots
                row = (np.roll(diag, shift)*factor).astype('<c16', copy=False)
                raw.append(sha256(row.tobytes()).hexdigest())
                encoded.append(sha256(encoder._encode_qp(scale, row, level)).hexdigest())
            print(ctx.context_id, level, len(raw), scale_bits(s), scale_bits(scale), scale_bits(s*scale),
                  digest(raw), digest(encoded), flush=True)
            s = s*scale/d


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q43', action='store_true')
    args = parser.parse_args()
    catalog = context('q43p11')
    derive(catalog if args.q43 else replace(catalog, N=512, security_profile='test-only-ternary'))
