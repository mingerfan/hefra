"""CPU only: python -m unittest benchmarks.ckks_bootstrap.test_q34_trace

Optionally set HEFRA_Q34_TEST_BUNDLE to the resident full-refresh model.hefra
for the actual HDS graph + synthetic CUPTI end-to-end checks. No keys needed.
"""
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import unittest

from benchmarks.ckks_bootstrap import q34_trace as qt
from benchmarks.ckks_bootstrap import test_sse_trace as fixture


def _trace(plan):
    data = fixture._trace((plan.plan_id, 14, 9, plan.width, plan.sites))
    lanes = data['lanes']
    end = 100+10*max(plan.sites)
    lanes[0]['events'][0]['d'] = end
    upload, download = lanes[4]['events']
    upload['args'].update(bytes=str(plan.source[2]), correlation='H2D')
    download['args'].update(bytes=str(plan.output[2]), correlation='D2H')
    download['t'] = end-10
    return data


def _small():
    # Seven launches for testing the join independently of any graph pattern.
    sites = {100+j: qt.st.Site(7, 'poly_add', 15, (), ()) for j in range(7)}
    plan = qt.Plan('2', 8, sites, {}, (0, 0, 12*qt.N*8), (0, 0, 28*qt.N*8))
    return plan, dict(zip(sites, qt.PHASES, strict=True))


class Q34TraceTests(unittest.TestCase):
    def test_overlap_and_coverage(self):
        plan, labels = _small()
        data = _trace(plan)
        lanes = data['lanes']
        # Three different phases share 8 ns. This contributes 16 ns to
        # sum-minus-union, but just 8 ns of wall time with concurrent phases.
        lanes[3]['events'][0]['t'] = lanes[2]['events'][1]['t'] = 1000
        lanes[4]['events'][0]['t'] = 998
        result = qt._account(data, plan, labels, launches=True)
        self.assertEqual((result['kernels'], result['unassigned_kernels'], result['copies']), (7, 0, 2))
        self.assertEqual((result['kernel_sum_ns'], result['kernel_ns'], result['phase_overlap_ns']), (56, 40, 8))
        self.assertEqual((result['copy_ns'], result['copy_kernel_overlap_ns']), (10, 3))
        self.assertEqual(result['invoke_without_gpu_activity_ns'], result['invocation_ns']-47)
        self.assertEqual([e['phase'] for e in result['launches']], list(qt.PHASES))
        self.assertEqual([e['bytes'] for e in result['non_kernel_gpu_events']], [12*qt.N*8, 28*qt.N*8])

    def test_reject_mismatched_capture(self):
        plan, labels = _small()
        for change in (lambda lanes: lanes[0]['events'][0]['args'].update(gpu_unattributed='1'),
                       lambda lanes: lanes[0]['events'][0]['args'].update(invocation='1'),
                       lambda lanes: lanes[1]['events'].pop(),
                       lambda lanes: lanes[2]['events'].pop(),
                       lambda lanes: lanes[2]['events'][0]['args'].update(ordinal='5'),
                       lambda lanes: lanes[2]['events'][0]['args'].update(site='102'),
                       lambda lanes: lanes[3]['events'][0]['args'].update(origin='100'),
                       lambda lanes: lanes[3]['events'][0]['args'].update(context='2'),
                       lambda lanes: lanes[4]['events'][0]['args'].update(purpose='EVK'),
                       lambda lanes: lanes[4]['events'][1]['args'].update(bytes=str(30*qt.N*8))):
            data = _trace(plan)
            change(data['lanes'])
            with self.assertRaises(ValueError):
                qt._account(data, plan, labels)
        labels.pop(100)
        with self.assertRaisesRegex(ValueError, 'unassigned'):
            qt._account(_trace(plan), plan, labels)

    def test_digit_versions_and_partial_clobber(self):
        for folded in (True, False):
            _, _, _, width, sites = fixture._plan(34, 9, folded=folded)
            slots = {r: dict(scope='evk', evk_direction='cross', ordered_prime_ids=list(range(q)),
                             digit_ids=list(range(d)), slot_bytes=2*width*qt.N*q*d)
                     for r, q, d in ((2, 4, 1), (3, 43, 4))}
            plan = qt.Plan('2', width, sites, slots, sites[min(sites)].ports[0], sites[max(sites)].ports[-1])
            edges, out = qt._ssa(plan)
            self.assertEqual(out, (max(sites), 0))
            ids = [i for i, s in sites.items() if s.op == qt.INNER and s.gy == 43]
            self.assertEqual(edges[ids[3]][1:], ((ids[2], 0), (ids[2], 1)))
            # A small, overlapping write kills the entire earlier component.
            i = ids[2]
            _, offset, _ = sites[i].ports[-1]
            damaged = {2*k: v for k, v in sites.items()}
            digit = sites[i].ports[0]
            damaged[2*i+1] = qt.st.Site(7, 'poly_add', 43, (),
                                        (digit, digit, (0, offset+qt.N*width, 43*qt.N*width)))
            with self.assertRaisesRegex(ValueError, 'clobbered'):
                qt._ssa(replace(plan, sites=damaged))

    @unittest.skipUnless(os.getenv('HEFRA_Q34_TEST_BUNDLE'), 'optional full resident HVM1 bundle')
    def test_full_graph_and_rejections(self):
        plan = qt._plan(Path(os.environ['HEFRA_Q34_TEST_BUNDLE']))
        result = qt.report(_trace(plan), plan, launches=True)
        self.assertEqual(result['kernels'], len(plan.sites))
        counts = Counter(e['phase'] for e in result['launches'])
        self.assertEqual(set(counts), set(qt.PHASES))
        self.assertEqual(counts['merge'], 21)
        self.assertEqual(counts, {k: v['kernels'] for k, v in result['phases'].items()})
        parts = result['phases']['evalmod']['parts']
        self.assertEqual(set(parts), {'shared', 'real', 'imag'})
        self.assertEqual(sum(p['kernels'] for p in parts.values()), counts['evalmod'])
        # A missing CUPTI launch cannot be reinterpreted as a compiler fold.
        data = _trace(plan)
        data['lanes'][2]['events'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete coverage'):
            qt.report(data, plan)
        for op, q in (('rescale_basis', 2), ('mod_up', 34), (qt.AUTO, 30), (qt.INNER, 43), ('rescale_last', 14)):
            sites = dict(plan.sites)
            i = next(i for i, s in sites.items() if (s.op, s.gy) == (op, q))
            sites[i] = replace(sites[i], constants=(1+sites[i].constants[0], *sites[i].constants[1:]))
            with self.subTest(op=op), self.assertRaises(ValueError):
                qt.classify(replace(plan, sites=sites))


if __name__ == '__main__':
    unittest.main()
