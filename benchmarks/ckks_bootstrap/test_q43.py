"""CPU-only assertions about the Q43 experiment's actual reference and wire contract."""
import unittest

import numpy as np

from benchmarks.ckks_bootstrap import q34, verify, wide


class ProjectionTests(unittest.TestCase):
    def test_complex_input_and_imaginary_leakage(self):
        x = q34.samples(41)
        real, imag = q34.samples(41, 'real'), q34.samples(41, 'imaginary')
        np.testing.assert_array_equal(x, real+imag)
        stats = q34.errors(x, real, 32, real_projection=True)
        self.assertEqual(stats['max_abs_error'], 0.)
        self.assertAlmostEqual(stats['sine_curvature'], .00080280348219, places=12)
        self.assertEqual(q34.errors(imag, np.zeros_like(x), 32, real_projection=True)['max_abs_error'], 0.)
        for wrong in (x, real+1e-3j, real+8e-4+8e-4j):
            with self.assertRaisesRegex(ValueError, 'full-slot error'):
                q34.errors(x, wrong, 32, real_projection=True)
        with self.assertRaisesRegex(ValueError, 'full-slot error'):
            q34.errors(x, real, 512)

    def test_wire_projection_contract(self):
        for p in (11, 12):
            scheme = f'q43p{p}'
            ctx = wide.context(scheme)
            for width in (4, 8):
                unit = 2*65536*width
                row = dict(profile=scheme, case='s2c_real', real_projection=True, context_id=ctx.context_id,
                           qp_bits=1709 if p == 11 else 1741, level=3, level_out=21, input_limbs=[6], output_limbs=[24],
                           output_scale_bits=['4270000000000000'], double_angles=3, recovery=32, k=12, degree=22,
                           switches=98, evk_bytes=(2312 if p == 11 else 2356)*unit, pt_bytes=8619*unit//2,
                           max_abs_error=.00081, max_imag=8e-8)
                self.assertEqual(verify._real(row, unit), (43, p))
                for field, bad in [('real_projection', False), ('k', 17), ('output_scale_bits', ['4270000000000001']),
                                   ('level_out', 24), ('max_imag', .1), ('max_abs_error', .001), ('pt_bytes', 0)]:
                    with self.subTest(field=field), self.assertRaises(AssertionError):
                        verify._real(row | {field: bad}, unit)


if __name__ == '__main__':
    unittest.main()
