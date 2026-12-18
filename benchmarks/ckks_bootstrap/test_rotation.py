"""Run with python -m unittest benchmarks.ckks_bootstrap.test_rotation."""
from contextlib import redirect_stderr
from io import StringIO
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import evalmod, fft, parameters, run, verify


class RotationTests(unittest.TestCase):
    def test_refresh_requires_the_candidate_and_fixed_levels(self):
        for argv in (['--cases', 'refresh'], ['--cases', 'twice', '--profile', 'candidate', '--level', '0'],
                     ['--cases', 'refresh', '--n', '32768', '--profile', 'candidate']):
            with self.subTest(args=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
                run.main(argv)
            self.assertEqual(err.exception.code, 2)

    def test_reject_bad_repeat_metadata_before_runtime(self):
        class API:
            U64 = 'canonical_u64_le'

        row = dict(case='twice', suite='b45_fft', N=65536, profile='candidate', security_profile='128-bit-ternary',
                   qp_bits=1767, level=0, level_out=2, switches=356, keys=10, pt_bytes=5000134656,
                   residue_format=API.U64, input_limbs=[1], output_limbs=[3, 1, 3], numerical_status='Unknown',
                   max_abs_error=.003, max_slot_error=.003, output_errors=[.002, .002, .003])
        for change in (dict(numerical_status='Verified'), dict(qp_bits=1771), dict(output_limbs=[3]),
                       dict(switches=177), dict(output_errors=[.002, .002, .03]), dict(level=1)):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                verify.verify(API, None, row | change, None, 1, False)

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
    def test_composed_depth_and_real_drift(self):
        from hefra.mlir import create_context, inspect_type
        from hefra.stage1 import NumericWarning, Profile
        from . import encrypted_fft as enc
        ctx = parameters.context(enc.N, 'candidate')
        profile = Profile(bottom_scale=enc.WORK, drift_band=9.1)
        with create_context(), self.assertWarnsRegex(NumericWarning, 'Unknown'):
            module, weights, analysis = enc.lower_graph(ctx, 'twice', profile)
            self.assertTrue(module.operation.verify())
            self.assertEqual(analysis.conclusion, 'Unknown')
            block = module.body.operations[0].regions[0].blocks[0]
            args = [inspect_type(v.type) for v in block.arguments]
            self.assertEqual([a['kind'] for a in args], ['rns.ct']*2 + ['rns.pt']*len(weights))
            self.assertEqual([a['scale'] for a in args[:2]], [enc.WORK, enc.fourth_scale(ctx)])
            self.assertNotEqual(args[0]['scale'], args[1]['scale'])
            result = [inspect_type(y.type) for y in block.operations[-1].operands]
            self.assertEqual([len(t['basis']) for t in result], [3, 1, 3])
            self.assertEqual([t['scale'] for t in result], [enc.WORK, args[1]['scale'], enc.WORK])
            ops = [o.operation.name for o in block.operations]
            self.assertEqual(ops.count('rns.key_switch_inner'), 356)
            self.assertNotIn('rns.drop_limbs', ops)
            self.assertNotIn('rns.opaque_call', ops)

    @unittest.skipUnless(os.environ.get('HEFRA_TEST_BOOTSTRAP_LARGE') == '1', 'multi-GiB CPU acceptance')
    def test_composed_cpu(self):
        from . import encrypted_fft as enc
        with tempfile.TemporaryDirectory() as tmp:
            enc.run(Path(tmp), Path(tmp), 'twice')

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
