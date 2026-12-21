"""CPU only: python -m unittest benchmarks.ckks_bootstrap.test_q43_trace

HEFRA_Q43_TEST_BUNDLE optionally tests an actual single-GPU resident
model.hefra with synthetic CUPTI activities. No parameter files required.
"""
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import unittest

from . import q34_trace as qt
from . import q43_trace as q43
from . import test_sse_trace as lift
from .test_q34_trace import _trace


def _plan(p=11, degree=22, width=4, folded=True):
    """A shape fixture, not an arithmetic oracle. No actual limb data.

    Splice the interleavable SSE test DAG between transforms. Use serial
    rotations and fan out/reduce each EvalMod layer instead of constructing
    real diagonals or a polynomial. All switch digits and drops are live.
    """
    _, _, _, _, middle = lift._plan(43, p, width, folded)
    sites, slots, rotations = {}, {}, {}
    row = qt.N*width
    offset = max(b[1]+b[2] for s in middle.values() for b in s.ports)

    def key(slot, direction, identity='ks0', *, max_q=43):
        primes, digits = [*range(max_q), *range(43, 43+p)], list(range(4))
        if slot == 2:
            primes, digits = [0, 1, 43, 44], [0]
        size = 2*row*len(primes)*len(digits)
        slots[slot] = dict(scope='evk', context_id=q43.CONTEXTS[p], content_id=f'{slot:064x}', keyset_id=identity,
                           evk_direction=direction, ordered_prime_ids=primes, digit_ids=digits,
                           residue_format=f'canonical_u{8*width}_le', slot_bytes=size, byte_length=size)

    key(2, 'cross', qt._cross_id('ks0', 'boot_sparse_h32'))
    key(3, 'cross', qt._cross_id('boot_sparse_h32', 'ks0'))
    key(4, q43.GALOIS, max_q=39)
    key(5, q43.RELIN, max_q=39)
    slots[14] = dict(scope='raw', slot_bytes=43*row)

    def alloc(n):
        nonlocal offset
        offset += n*row
        return 0, offset-n*row, n*row

    def emit(op, q, *inputs, constants=(), out=None):
        if out is None:
            if op in ('ntt_cols', 'intt_rows', 'garner'):
                rows = constants[0]+1 if op == 'garner' else q
                out = ((1, 0, rows*row),)
            else:
                out = (alloc(q*2 if op == 'ct_pack' else q),)
        sites[100+len(sites)] = qt.st.Site(7, op, q, constants, (*inputs, *out))
        return out[0]

    def unpack(ct, q):
        pair = alloc(q), alloc(q)
        emit('ct_unpack', q, ct, out=pair)
        return pair

    def boundary(pair, q):
        return pair if folded else unpack(emit('ct_pack', q, *pair), q)

    def ntt(v, q):
        return emit('ntt_rows', q, emit('ntt_cols', q, v))

    def inv(v, q):
        return emit('intt_cols', q, emit('intt_rows', q, v))

    def crt(v, op, q, d):
        g = emit('garner', 1, v, constants=(d,))
        return emit(op, q, *((g,) if op == 'mod_up' else (v, g)), constants=(d,))

    def drop(pair, q, d=1):
        op = 'rescale_last' if d == 1 else 'rescale_basis'
        return tuple(ntt(crt(inv(v, q), op, q-d, d), q-d) for v in pair)

    def switch(pair, q, slot):
        a, b = pair
        ext = q+p
        src = inv(b, q)
        acc = alloc(ext), alloc(ext)
        for j, start in enumerate(range(0, q, 11)):
            digit = ntt(crt(src, 'mod_up', ext, min(11, q-start)), ext)
            emit(qt.INNER, ext, digit, (slot, 0, slots[slot]['slot_bytes']),
                 constants=(len(slots[slot]['ordered_prime_ids']), j, int(j != 0)), out=acc)
        x, y = (ntt(crt(inv(v, ext), 'mod_down', q, p), q) for v in acc)
        return emit('poly_add', q, a, x), y

    def auto(pair, q, g, slot):
        return tuple(emit(qt.AUTO, q, v, constants=(g,)) for v in switch(pair, q, slot))

    def transform(pair, widths):
        for q, stride, d in widths:
            for step in [stride]*7+[8*stride]*3+[-8*stride]*(0 if stride == 1024 else 4):
                g = pow(5, step, 2*qt.N)
                slot = rotations.setdefault(g, 6+len(rotations))
                key(slot, q43.GALOIS, max_q={1: 41, 32: 42, 1024: 43}[stride])
                pair = auto(pair, q, g, slot)
            pair = drop(pair, q, d)
        return pair

    def combine(op, a, b, q):
        return tuple(emit(op, q, x, y) for x, y in zip(a, b, strict=True))

    def multiply(pair, q):
        pt = emit('pt_unpack', q, (14, 0, q*row))
        return tuple(emit('poly_mul', q, x, pt) for x in pair)

    source = alloc(12)
    pair = transform(unpack(source, 6), [(6, 1, 1), (5, 32, 1), (4, 1024, 2)])
    emit('ct_pack', 2, *pair, out=(middle[min(middle)].ports[0],))
    for site in middle.values():
        sites[100+len(sites)] = site
    pair = unpack(middle[max(middle)].ports[-1], 43)
    pair = boundary(transform(pair, [(43, 1024, 1), (42, 32, 1), (41, 1, 2)]), 39)
    pair = combine('poly_add', pair, boundary(auto(pair, 39, 2*qt.N-1, 4), 39), 39)
    # (input Q, output Q, products with relin, total two-component reductions)
    stages = ([(39, 36, 1, 13), (36, 34, 7, 7), (34, 33, 4, 4), (33, 31, 2, 3)] if degree == 22 else
              [(39, 36, 1, 17), (36, 34, 9, 9), (34, 33, 5, 5), (33, 31, 3, 3)])
    for q, target, n, total in stages+[(31, 30, 1, 1), (30, 28, 1, 1), (28, 27, 1, 1), (27, 25, 1, 1)]:
        result = None
        for k in range(total):
            branch = switch(pair, q, 5) if k < n else multiply(pair, q)
            for level in range(q, target, -1):
                branch = drop(branch, level)
            result = branch if result is None else combine('poly_add', result, branch, target)
        pair = result
    pair = boundary(pair, 25)
    pair = combine('poly_sub', pair, boundary(auto(pair, 25, 2*qt.N-1, 4), 25), 25)
    pair = boundary(multiply(boundary(pair, 25), 25), 25)
    output = emit('ct_pack', 24, *drop(pair, 25))
    return qt.Plan('2', width, sites, slots, source, output)


class Q43TraceTests(unittest.TestCase):
    def test_shapes_and_coverage(self):
        for p, degree, width, folded in ((11, 22, 4, True), (12, 30, 8, False)):
            with self.subTest(p=p, degree=degree):
                plan = _plan(p, degree, width, folded)
                data = _trace(plan)
                # Reverse the host launches; activity lane order is not SSA.
                data['lanes'][1]['events'].reverse()
                result = q43.report(data, plan, launches=True)
                self.assertEqual(result['scheme'], f's2c_first_q43p{p}_h32_real')
                self.assertEqual((result['evalmod_degree'], result['word_bits']), (degree, 8*width))
                self.assertEqual(result['kernels'], len(plan.sites))
                self.assertEqual(result['kernel_ns'], 8*len(plan.sites))
                phases = result['phases']
                self.assertEqual(tuple(phases), q43.PHASES)
                self.assertEqual(Counter(s['phase'] for s in result['launches']),
                                 {k: g['kernels'] for k, g in phases.items()})
                self.assertEqual([s['bytes'] for s in result['non_kernel_gpu_events']], [12*qt.N*width, 48*qt.N*width])
                self.assertEqual(phases['final']['kernels'], 16 if folded else 19)
                self.assertNotIn('parts', phases['evalmod'])
                if folded:
                    roles = [s['phase'] for s in result['launches']]
                    self.assertIn('enter', roles[roles.index('mod_raise'):])

    def test_reject_wrong_key_contract(self):
        plan = _plan()
        for slot, change in [(2, dict(keyset_id=plan.slots[3]['keyset_id'])), (2, dict(ordered_prime_ids=[0, 1, 2, 3])),
                             (3, dict(digit_ids=[0, 1, 2])), (4, dict(context_id=q43.CONTEXTS[12])),
                             (5, dict(content_id=plan.slots[4]['content_id'])), (6, dict(evk_direction=q43.RELIN))]:
            slots = {**plan.slots, slot: {**plan.slots[slot], **change}}
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                q43.classify(replace(plan, slots=slots))

    def test_reject_wrong_graph(self):
        plan = _plan()
        for op, q, changes in ((qt.AUTO, 42, dict(constants=(5,))), ('mod_up', 43, dict(constants=(3,))),
                               ('poly_sub', 25, dict(op='poly_add')), ('poly_mul', 25, dict(op='poly_add')),
                               ('rescale_last', 24, dict(constants=(2,)))):
            i = next(i for i, s in plan.sites.items() if (s.op, s.gy) == (op, q))
            sites = {**plan.sites, i: replace(plan.sites[i], **changes)}
            with self.subTest(op=op), self.assertRaises(ValueError):
                q43.classify(replace(plan, sites=sites))
        # Same width and op histogram, but the terminal conjugation no longer
        # subtracts the conjugate of the two direct operands.
        i, j = (i for i, s in plan.sites.items() if s.op == 'poly_sub' and s.gy == 25)
        s = plan.sites[i]
        sites = {**plan.sites, i: replace(s, ports=(plan.sites[j].ports[0], *s.ports[1:]))}
        with self.assertRaisesRegex(ValueError, 'conjugation operand'):
            q43.classify(replace(plan, sites=sites))
        # Swapping the Q39 conjugation and relinearization EVKs leaves all
        # per-phase direction, width and launch counts unchanged.
        sites = dict(plan.sites)
        for i, s in plan.sites.items():
            if s.op == qt.INNER and s.gy == 50:
                slot, off, size = s.ports[1]
                other = {4: 5, 5: 4}[slot]
                sites[i] = replace(s, ports=(s.ports[0], (other, off, size), *s.ports[2:]))
        with self.assertRaisesRegex(ValueError, 'Galois EVK'):
            q43.classify(replace(plan, sites=sites))

    def test_reject_incomplete_capture(self):
        plan = _plan()
        data = _trace(plan)
        data['lanes'][2]['events'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete coverage'):
            q43.report(data, plan)

    @unittest.skipUnless(os.getenv('HEFRA_Q43_TEST_BUNDLE'), 'optional full resident HVM1 bundle')
    def test_full_graph(self):
        plan = q43._plan(Path(os.environ['HEFRA_Q43_TEST_BUNDLE']))
        result = q43.report(_trace(plan), plan, launches=True)
        self.assertEqual(result['kernels'], len(plan.sites))
        self.assertEqual(result['unassigned_kernels'], 0)
        self.assertEqual(set(result['phases']), set(q43.PHASES))
        self.assertIn(result['evalmod_degree'], (22, 30))


if __name__ == '__main__':
    unittest.main()
