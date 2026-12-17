"""Full-slot sample checks independent of MLIR, the runtime and CUDA."""
import unittest

import numpy as np

from benchmarks.ckks_bootstrap import q34


class Q34Samples(unittest.TestCase):
    def test_real_and_imaginary_extremes(self):
        x = q34.samples(41)
        self.assertEqual(x.shape, (32768,))
        self.assertEqual(set(x[:4]), {complex(a, b) for a in (-.5, .5) for b in (-.5, .5)})
        np.testing.assert_array_equal(x[4:8], 0.)
        np.testing.assert_array_equal(q34.samples(23, 'corners'), np.tile(x[:4], 8192))
        with self.assertRaises(ValueError):
            q34.samples(41, 'unknown')

    def test_curvature_and_complex_threshold(self):
        for pattern in ('mixed', 'zeros', 'corners'):
            x = q34.samples(41, pattern)
            stats = q34.errors(x, x, 512)
            self.assertEqual(stats['max_abs_error'], 0.)
            self.assertEqual(stats['corners'] is None, pattern == 'zeros')
            self.assertEqual(stats['zeros'] is None, pattern == 'corners')
            self.assertEqual(stats['sine_curvature'], stats['residual'])
            self.assertAlmostEqual(stats['sine_curvature'], 0. if pattern == 'zeros' else 4.437034e-6, places=12)
        y = x.copy()
        y[-1] += 8e-6 + 8e-6j  # Each component passes in isolation, but the complex error does not.
        self.assertLess(q34.errors(x, y, 128)['max_abs_error'], 1e-4)
        with self.assertRaisesRegex(ValueError, 'full-slot error'):
            q34.errors(x, y, 512)
        y[-1] = complex(0., np.nan)
        with self.assertRaises(AssertionError):
            q34.errors(x, y, 512)


if __name__ == '__main__':
    unittest.main()
