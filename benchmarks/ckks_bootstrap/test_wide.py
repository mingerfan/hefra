"""B4.6.1R.4 checks; the full CPU matrix is opt-in (multi-GiB, no GPU)."""
from array import array
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from . import wide


class WideTests(unittest.TestCase):
    def test_publication_guardrails(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args in (['--target', 'unused.toml'], ['--cases', 'rotate', 'rotate'],
                         ['--schemes', 'q43p13'], ['--export-dir', tmp, '--cache-dir', tmp]):
                with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
                    wide.main(args)
                self.assertEqual(err.exception.code, 2)

    def test_unsigned_widening_checks_the_whole_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp)/'u32', Path(tmp)/'u64'
            values = array('I', [2**32-1]) * ((1 << 18)+1)
            left.write_bytes(values)
            right.write_bytes(array('Q', values))
            wide._check_files(left, right)
            # Corrupt only the upper half of the very last widened word.
            with right.open('r+b') as f:
                f.seek(-8, 2)
                f.write(array('Q', [2**33-1]))
            with self.assertRaisesRegex(ValueError, 'residues differ'):
                wide._check_files(left, right)
            right.write_bytes(array('Q', [2**32-1]))
            with self.assertRaisesRegex(ValueError, 'sizes'):
                wide._check_files(left, right)

    def test_mesh_reorders_only_plaintext_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            for fmt, code in wide.WORDS.items():
                rows = [array(code, [i])*wide.N for i in range(5)]
                path = Path(tmp)/'logical.bin'
                path.write_bytes(b''.join(rows))
                files = {('pt', 2): path, ('evk', 0): Path('key.bin')}
                grouped = sha256(b''.join(rows[::2]+rows[1::2])).hexdigest()
                self.assertEqual(list(wide._cuda_sources(files, 2, fmt)), [('raw', grouped), ('evk', 'key')])
                self.assertEqual(list(wide._cuda_sources(files, 1, fmt)), [('pt', 'logical'), ('evk', 'key')])

    def test_slot_references(self):
        x = [complex(.1, .4), complex(-.25, -.2)]
        for case, expected in [('rotate', x[::-1]), ('conjugate', [z.conjugate() for z in x]),
                               ('relin', [z*z for z in x]), ('rescale_high', [z/512 for z in x[::-1]])]:
            with self.subTest(case=case):
                self.assertEqual(wide._check_slots(case, x, expected), 0.)
                with self.assertRaises(ValueError):
                    wide._check_slots(case, x, [float('nan'), expected[1]])


@unittest.skipUnless(os.getenv('HEFRA_TEST_NATIVE') == '1', 'requires native MLIR')
class WideNativeTests(unittest.TestCase):
    def test_context_identity_and_exact_budgets(self):
        expected = {
            'q34p9': (34, 9, 9, 1356, 'fc6eb33eaaa09595a1542295053a706414084d97546af615af547d805c61ed48'),
            'q43p11': (43, 11, 11, 1709, 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7'),
            'q43p12': (43, 12, 11, 1741, 'faa2db962c57e36912500df5bcef68767aefc8c33678d6a5ee14cd1a03c4b9ca'),
        }
        self.assertEqual(set(wide.SCHEMES), expected.keys())
        for scheme, (top, aux, width, bits, digest) in expected.items():
            with self.subTest(scheme=scheme):
                ctx = wide.context(scheme)
                self.assertEqual(ctx.context_id, digest)
                self.assertEqual((ctx.catalog, ctx.security_profile), ('rational', '128-bit-ternary'))
                self.assertEqual((len(ctx.ordered_P), len(ctx.digit_partition)), (aux, 4))
                self.assertEqual(tuple(map(len, ctx.digit_partition)), (width, width, width, top-3*width))
                primes = ctx.working_prime_universe + ctx.ordered_P
                self.assertTrue(2**31 < max(primes) < 2**32)
                self.assertEqual(math.prod(primes).bit_length(), bits)
                self.assertGreater(math.prod(ctx.ordered_P), max(map(math.prod, ctx.digit_partition)))
                levels = ctx.basis_at_level
                self.assertEqual(list(map(len, levels[:4])), [2, 4, 5, 6])
                self.assertEqual(list(map(len, levels[-4:])), [top-4, top-2, top-1, top])
                for i in range(1, len(levels)):
                    removed = levels[i][len(levels[i-1]):]
                    self.assertIn(len(removed), (1, 2))
                    self.assertEqual(ctx.divisor(i), float(math.prod(removed)))

    def test_reject_over_budget_and_small_auxiliary_basis(self):
        from hefra.stage1 import Stage1Error
        for count in (13, 22):
            with self.subTest(p=count), self.assertRaisesRegex(Stage1Error, '128-bit security'):
                wide._context(wide.Q43, wide.P22[:count], 11)
        with self.assertRaisesRegex(ValueError, 'every key-switch digit'):
            wide._context(wide.Q43, wide.P22[:10], 11)
        with self.assertRaisesRegex(ValueError, 'u32'):
            wide._context(wide.Q43, (2**32+1,), 11)

    def test_one_graph_per_primitive(self):
        from hefra.stage1 import scale_bits
        ctx = wide.context('q43p11')
        paths = {'mod_raise': (2, 43), 'rescale_low': (6, 2), 'rescale_high': (43, 39)}
        with tempfile.TemporaryDirectory() as tmp:
            for case in wide.CASES:
                with self.subTest(case=case):
                    m = wide.compile_case(Path(tmp)/case, ctx, case).manifest
                    src, = m['interface']['inputs']
                    dst, = m['interface']['outputs']
                    self.assertEqual((len(src['basis']), len(dst['basis'])), paths.get(case, (43, 43)))
                    self.assertEqual(dst['scale_bits'], scale_bits(wide.SCALE**(2 if case == 'relin' else 1)))
                    self.assertEqual(m['numerical_status'], 'Unknown' if case == 'mod_raise' else 'Verified')

    @unittest.skipUnless(os.getenv('HEFRA_TEST_BOOTSTRAP_LARGE') == '1', 'full CPU matrix')
    def test_cpu_pairs(self):
        with redirect_stdout(StringIO()) as out:
            wide.main([])
        pairs = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([(p['scheme'], p['case']) for p in pairs],
                         [(s, c) for s in wide.SCHEMES for c in wide.CASES])
        self.assertTrue(all(p['cpu_equal'] and not p['cuda_offline_verified'] for p in pairs))
