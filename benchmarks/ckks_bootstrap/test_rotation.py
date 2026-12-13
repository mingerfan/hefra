"""Run with python -m unittest benchmarks.ckks_bootstrap.test_rotation."""
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import evalmod, fft, parameters, run


class RotationTests(unittest.TestCase):
    def test_steps_and_grouping(self):
        for n, count, terms, calls in ((65536, 29, 158, 38), (32768, 27, 142, 34)):
            bank = run.steps(n, 'bank')
            self.assertEqual(len(bank), count)
            self.assertEqual(len({pow(5, k, 2*n) for k in bank}), count)
            self.assertEqual({k % (n//2) for k in bank}, {-k % (n//2) for k in bank})
            self.assertLess(set(run.steps(n, 'grouped')), set(bank))
            result = fft.check(n, 5)
            self.assertEqual((result['depth'], result['diagonal_terms'], result['bsgs_rotations'],
                              result['chained_keys']), (3, terms, calls, 8))

    def test_embedding_and_tail_groups(self):
        for n in (8, 16, 128, 512):
            for width in range(1, 6):
                with self.subTest(n=n, width=width):
                    self.assertEqual(fft.check(n, width)['depth'], math.ceil(math.log2(n//2)/width))

    def test_balanced_chebyshev(self):
        t = np.linspace(-1., 1., 301)
        c = evalmod.coefficients(8*math.pi)
        np.testing.assert_allclose(evalmod.balanced_exp(t, c), np.polynomial.chebyshev.chebval(t, c),
                                   atol=1e-13, rtol=0)
        for n, margin in ((65536, 3), (32768, -827)):
            report = evalmod.study(n)
            self.assertEqual(report['headroom'], margin)
            self.assertLess(report['stress_slot_error'], 1e-5)

    @unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'native MLIR')
    def test_real_evalmod_depth(self):
        from hefra.stage1 import NumericWarning
        from .encrypted_evalmod import compile_probe
        ctx = parameters.context(65536, 'candidate')
        with tempfile.TemporaryDirectory() as tmp, self.assertWarnsRegex(NumericWarning, 'Unknown'):
            a = compile_probe(Path(tmp)/'probe.s1', ctx)
        self.assertEqual(a.manifest['numerical_status'], 'Unknown')
        self.assertEqual([len(v['basis']) for v in a.manifest['interface']['outputs']], [6, 6])

    @unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'native MLIR')
    def test_audited_contexts_and_projections(self):
        from hefra.stage1 import BootstrapProfile, Stage1Error
        with self.assertRaisesRegex(Stage1Error, '128-bit security'):
            parameters.context(32768, 'candidate')
        for n, profile, bits, size in ((65536, 'rotation', 1705, 96), (32768, 'rotation', 857, 24),
                                       (65536, 'candidate', 1767, 310)):
            with self.subTest(n=n, profile=profile), tempfile.TemporaryDirectory() as tmp:
                ctx = parameters.context(n, profile)
                primes = ctx.working_prime_universe + ctx.ordered_P
                self.assertEqual(math.prod(primes).bit_length(), bits)
                self.assertEqual(16*n*len(primes)*len(ctx.digit_partition), size << 20)
                with self.assertRaises(Stage1Error):
                    BootstrapProfile(slots=n//2, transform='radix2')
                for level in (0, len(ctx.basis_at_level)-1):
                    a, count = run.compile_graph(Path(tmp)/str(level), ctx, 'grouped', level, profile)
                    self.assertEqual(count, 8)
                    self.assertEqual(len(a.manifest['interface']['outputs']), count)
                    self.assertTrue(all(e['active_digits'] == list(ctx.active_digits(ctx.basis_at_level[level]))
                                        for e in a.manifest['evks']))
