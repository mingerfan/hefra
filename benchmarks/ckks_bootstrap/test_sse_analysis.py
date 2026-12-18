"""Plaintext: python -m unittest benchmarks.ckks_bootstrap.test_sse_analysis."""
from fractions import Fraction
import json
import math
import unittest

from . import sse_analysis as sse


class CarryTailTests(unittest.TestCase):
    def test_exact_uniform_tail(self):
        self.assertEqual(sse.uniform_tail(1, Fraction(1, 4)), Fraction(1, 2))
        self.assertEqual(sse.uniform_tail(2, Fraction(1, 4)), Fraction(9, 16))
        self.assertEqual(sse.uniform_tail(33, 0), 1)
        self.assertEqual(sse.uniform_tail(33, 15.5), Fraction(2, math.factorial(33)))
        self.assertEqual(sse.uniform_tail(33, 16), Fraction(2, 2**33 * math.factorial(33)))
        self.assertEqual(sse.uniform_tail(33, 16.5), 0)

    def test_integer_events_and_phase_guard(self):
        rows = {(v['H'], v['K']): v for v in sse.tail_study()}
        self.assertEqual(len(rows), 9)
        for (h, _), row in rows.items():
            self.assertEqual(row['deterministic_max_abs_carry'], h//2)
            events = [row[k] for k in ('abs_carry_gt_k', 'abs_phase_gt_k', 'abs_phase_gt_k_minus_guard',
                                       'abs_carry_ge_k')]
            tails = [event['per_coefficient'] for event in events]
            self.assertEqual(tails, sorted(tails))
            for event in events:
                self.assertEqual(event['ring_union'], 65536*event['per_coefficient'])
                self.assertAlmostEqual(event['calls_18_union'], 18*event['ring_union'])
        edge = rows[32, 16]
        self.assertEqual(edge['abs_carry_gt_k']['ring_union'], 0)
        self.assertGreater(edge['abs_carry_ge_k']['ring_union'], edge['abs_phase_gt_k']['ring_union'])
        self.assertAlmostEqual(edge['abs_phase_gt_k_minus_guard']['log2_calls_18_union'], -131.6515, places=4)
        self.assertAlmostEqual(rows[32, 12]['abs_phase_gt_k']['log2_ring_union'], -34.1121, places=4)
        self.assertIsNone(rows[32, 17]['abs_phase_gt_k']['log2_ring_union'])


class ScalarEvalModTests(unittest.TestCase):
    def test_sine_and_cubic_target_the_fraction_in_cycles(self):
        f = 1/128
        result = sse.evaluate_samples([-16, 0, 16], [-f, f, f])['D30_DA4_K17']
        self.assertEqual(result['out_of_domain_count'], 0)
        y = math.sin(math.tau*f)
        for mode, value in (('sine', y), ('cubic', y+y**3/6)):
            expected = abs(value/math.tau - f)
            self.assertAlmostEqual(result[mode]['max_abs_error_cycles'], expected, delta=1e-14)
            self.assertAlmostEqual(result[mode]['in_domain_rms_error_cycles'], expected, delta=1e-14)
            self.assertIsNone(result[mode]['out_of_domain_max_abs_error_cycles'])

    def test_closed_domain_does_not_round_away_signed_offsets(self):
        f = 1/18108846910416224257
        results = sse.evaluate_samples([16, 16, 16, -16, -16, -16, 17, 0], [0, f, -f, 0, f, -f, -f, 0])
        edge = results['D30_DA3_K16']
        self.assertEqual(edge['abs_carry_ge_k_count'], 7)
        self.assertEqual(edge['abs_carry_gt_k_count'], 1)
        self.assertEqual(edge['out_of_domain_count'], 3)
        self.assertEqual(edge['in_domain_count'], 5)
        self.assertEqual(results['D30_DA3_K17']['out_of_domain_count'], 0)
        failure = results['D22_DA3_K12']['cubic']
        self.assertEqual(failure['in_domain_max_abs_error_cycles'], 0)
        self.assertGreater(failure['max_abs_error_cycles'], 1e20)
        self.assertEqual(failure['max_abs_error_cycles'], failure['out_of_domain_max_abs_error_cycles'])

    def test_distant_extrapolation_is_not_silently_discarded(self):
        results = sse.evaluate_samples([0, 258], [0, 0])
        json.dumps(results, allow_nan=False)
        failure = results['D30_DA4_K17']['sine']
        self.assertEqual(failure['nonfinite_count'], 1)
        self.assertIsNone(failure['max_abs_error_cycles'])
        self.assertEqual(failure['in_domain_max_abs_error_cycles'], 0)
        outside = sse.evaluate_samples([-16], [0])['D22_DA3_K12']
        self.assertEqual(outside['in_domain_count'], 0)
        self.assertIsNone(outside['sine']['in_domain_max_abs_error_cycles'])
        self.assertIsNone(outside['cubic']['in_domain_rms_error_cycles'])

    def test_grid_includes_failures(self):
        report = sse.study()
        json.dumps(report, allow_nan=False)
        broad, heavier, heaviest, narrow = report['plaintext_grids']
        self.assertEqual([grid['H'] for grid in (broad, heavier, heaviest, narrow)], [32, 48, 64, 32])
        rows = broad['candidates']
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows['D30_DA3_K16']['out_of_domain_count'], 1024)
        low = rows['D22_DA3_K12']
        self.assertEqual((low['count'], low['out_of_domain_count']), (33825, 9224))
        self.assertLess(low['cubic']['in_domain_max_abs_error_cycles'], 1.3e-7)
        self.assertGreater(low['cubic']['max_abs_error_cycles'], 2e11)
        self.assertGreater(heaviest['candidates']['D30_DA4_K17']['cubic']['max_abs_error_cycles'], .1)
        self.assertLess(narrow['candidates']['D30_DA4_K17']['sine']['max_abs_error_cycles'], 1e-14)

    def test_reject_bad_samples(self):
        for carries, fractions in (([], []), ([1], []), ([1], [.5]), ([1], [-.5]), ([1], [math.inf]), ([1], [math.nan])):
            with self.subTest(carries=carries, fractions=fractions), self.assertRaises(ValueError):
                sse.evaluate_samples(carries, fractions)
        for carries, fractions in (([1.], [0]), ([True], [0]), ([1], [1j]), ([1], ['0'])):
            with self.subTest(carries=carries, fractions=fractions), self.assertRaises(TypeError):
                sse.evaluate_samples(carries, fractions)
