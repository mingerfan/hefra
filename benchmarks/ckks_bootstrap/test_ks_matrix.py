"""No GPU or extension needed: expected values and the standalone deployment contract."""
import unittest

from . import ks_matrix as matrix, verify


class MatrixTests(unittest.TestCase):
    def test_reference_ports(self):
        x = [1j, 2., 3., 4., 5.]
        first, second, chain, conj, sq = matrix.reference('mixed', x)
        self.assertEqual((first[0], second[0], chain[0]), (2, 3, 5))
        self.assertEqual((conj[0], sq[0]), (-1j, -1))
        self.assertEqual(matrix.reference('low', x), [first])
        self.assertEqual(matrix.reference('radix2', x), [x, [z**4 for z in x], [z**4 for z in x]])

    def test_deployment_budget_and_status_checks(self):
        k = dict(policy='adaptive', fixed=False, live_mod_up=1, live_digits=1, planned_digits=1, schemes=1,
                 digit_histogram=[1], coverage={'ks0.rot.5.p6.w6': dict(q=6, p=6, digits=[0], references=1)})
        row = dict(case='low', profile='keyswitch', N=65536, keyswitch=k, keys=1, switches=1, pt_bytes=0,
                   security_profile='128-bit-ternary', qp_bits=1709, input_limbs=[6], output_limbs=[6],
                   numerical_status='Unknown', output_errors=[1e-8], max_abs_error=1e-8, evk_bytes=12 << 20,
                   output_scale_bits=['42c0000000000000'])
        self.assertEqual(verify._matrix(row), 1)
        for patch in (dict(evk_bytes=17 << 20), dict(numerical_status='Verified'), dict(input_limbs=[4]),
                      dict(keyswitch=k | dict(digit_histogram=[1, 1])), dict(output_errors=[1e-6], max_abs_error=1e-6)):
            with self.subTest(patch=patch), self.assertRaises(AssertionError):
                verify._matrix(row | patch)
