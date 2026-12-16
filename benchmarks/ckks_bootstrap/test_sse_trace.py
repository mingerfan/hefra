"""CPU only: python -m unittest benchmarks.ckks_bootstrap.test_sse_trace."""
from dataclasses import replace
import struct
import unittest

from . import sse_trace as st


def _plan(q=43, p=11, width=4, folded=False):
    """Build a forward SSA fixture, with distinctly sized keys and scratch reuse."""
    row = st.N*width
    sites, ordinals = {}, {}
    offset = 0

    def alloc(rows):
        nonlocal offset
        offset += rows*row
        return 0, offset-rows*row, rows*row

    def emit(op, inputs, y, *constants, out=None):
        if out is None:
            out = (alloc(y),)
        sites[100+len(sites)] = st.Site(ordinals.setdefault(op, len(ordinals)), op, y, constants, (*inputs, *out))
        return out[0]

    def unpack(ct, n):
        pair = alloc(n), alloc(n)
        emit('ct_unpack', [ct], n, out=pair)
        return pair

    def transform(src, n, inverse=False):
        first, last = ('intt_rows', 'intt_cols') if inverse else ('ntt_cols', 'ntt_rows')
        tmp = emit(first, [src], n, out=((1, 0, n*row),))
        return emit(last, [tmp], n)

    def crt(src, n, d, down=False):
        tmp = emit('garner', [src], 1, d, out=((1, 0, (d+1)*row),))
        if down:
            return emit('mod_down', [src, tmp], n, d)
        return emit('mod_up', [tmp], n, d)

    def switch(c0, c1, base, aux, digits):
        ext = base+aux
        x = c1 if folded and base == q else transform(c1, base, True)
        rows = [transform(crt(x, ext, d), ext) for d in digits]
        acc = alloc(ext), alloc(ext)
        key = (2 if base == 2 else 3, 0, 2*ext*len(digits)*row)
        for j, digit in enumerate(rows):
            emit('key_switch_inner', [digit, key], ext, ext, j, int(j > 0), out=acc)
        # c1 first, unlike the source RNS program.
        b = crt(transform(acc[1], ext, True), base, aux, True)
        if not (folded and base == 2):
            b = transform(b, base)
        else:
            # Move the c1 lift into the middle of the entrance (no CT barrier).
            b = crt(b, q, 2)
        a = transform(crt(transform(acc[0], ext, True), base, aux, True), base)
        return emit('poly_add', [c0, a], base), b

    pair = switch(*unpack(alloc(4), 2), 2, 2, [2])
    if not folded:
        pair = unpack(emit('ct_pack', pair, 2, out=(alloc(4),)), 2)
    a, b = pair
    a = transform(crt(transform(a, 2, True), q, 2), q)
    if not folded:
        b = transform(crt(transform(b, 2, True), q, 2), q)
        a, b = unpack(emit('ct_pack', [a, b], q, out=(alloc(2*q),)), q)
    result = switch(a, b, q, p, [9, 9, 9, 7] if q == 34 else [11, 11, 11, 10])
    emit('ct_pack', result, q, out=(alloc(2*q),))
    return '2', q, p, width, sites


def _trace(plan):
    _, q, _, width, sites = plan
    session = dict(invocation='2', plan='2', status='0', runtime_dropped='0', gpu_dropped='0',
                   gpu_unattributed='0', cupti='1', rank_0_ordinal='0')
    invoke = dict(name='Invoke', args=session, t=0, d=5000)
    launches, kernels, copies = [], [], []
    for i, s in sites.items():
        args = dict(site=str(i), ordinal=str(s.ordinal), rank='0', job='1', call='1', origin=str(i), purpose='Dispatch')
        launches.append(dict(name='Kernel launch', args=args))
        gpu = dict(args, kind='kernel', device='0', context='1', stream=str(i % 2), correlation=str(i))
        kernels.append(dict(name=f'hefra_{s.op}_u{8*width}', t=i*10, d=8, args=gpu))
    for name, purpose, rows, t in [('H2D', 'Input', 4, 1), ('D2H', 'Output', 2*q, 4990)]:
        args = dict(kind='copy', device='0', rank='0', context='1', stream='2', correlation=str(t),
                    purpose=purpose, bytes=str(rows*st.N*width))
        copies.append(dict(name=name, args=args, t=t, d=5))
    return dict(file='synthetic', incomplete=0, lanes=[dict(name='00 Session', events=[invoke]),
                dict(name='25 Launch R0', events=launches), dict(name='30 GPU 0 / S0', events=kernels[::2]),
                dict(name='30 GPU 0 / S1', events=kernels[1::2]), dict(name='30 GPU 0 / S2', events=copies)])


class TraceTests(unittest.TestCase):
    def test_probe_shapes_and_unions(self):
        for q, p, width in [(34, 9, 4), (43, 11, 8), (43, 12, 4)]:
            plan = _plan(q, p, width)
            data = _trace(plan)
            # Overlap the last c0 transform with the start of the c1 transform.
            data['lanes'][2]['events'][14]['d'] += 6
            result = st.report(data, plan)
            phases = result['phases']
            self.assertEqual([phases[k]['kernels'] for k in ('enter', 'mod_raise', 'exit')], [22, 14, 37])
            self.assertEqual(phases['mod_raise']['steps']['mod_raise']['kernels'], 4)
            self.assertEqual(phases['exit']['steps']['inner']['kernels'], 4)
            self.assertEqual(phases['enter']['steps']['inner']['kernels'], 1)
            self.assertEqual(result['eliminated_transforms'], [])
            self.assertEqual((result['invocation_ns'], result['copy_ns'], result['overlap_ns']), (5000, 10, 0))
            self.assertEqual((result['kernel_sum_ns'], result['kernel_ns']), (73*8+6, 73*8+2))
            self.assertEqual(phases['mod_raise']['kernel_ns'], 14*8+2)

    def test_folded_and_interleaved(self):
        plan = _plan(folded=True)
        data = _trace(plan)
        # Overlap part of the c1 lift with the independent c0 ModDown chain.
        data['lanes'][3]['events'][6]['d'] += 6
        result = st.report(data, plan)
        self.assertEqual(result['kernels'], 61)
        self.assertEqual(sum(p['kernel_ns'] for p in result['phases'].values()) - result['kernel_ns'], 4)
        roles = [r['role'] for r in result['launches']]
        self.assertLess(roles.index('mod_raise.c1.mod_raise'), roles.index('enter.c0.inner_intt'))
        self.assertCountEqual(result['eliminated_transforms'], [
            'enter.c1.result_ntt', 'mod_raise.c1.component_intt', 'mod_raise.c1.component_ntt', 'exit.c1.input_intt',
            'enter.ct_pack', 'mod_raise.ct_unpack', 'mod_raise.ct_pack', 'exit.ct_unpack'])

    def test_reject_bad_graph(self):
        for name in ('intt_rows', 'mod_up', 'key_switch_inner', 'poly_add'):
            plan = _plan()
            sites = plan[-1]
            i = next(k for k, s in sites.items() if s.op == name)
            s = sites[i]
            if name == 'intt_rows':  # c0 instead of c1, same shape
                sites[i] = replace(s, ports=(sites[100].ports[1], s.ports[1]))
            elif name == 'poly_add':
                sites[i] = replace(s, op='automorphism_ntt')
            else:
                sites[i] = replace(s, constants=(9, *s.constants[1:]))
            with self.subTest(name=name), self.assertRaises(ValueError):
                st.report(_trace(plan), plan)

    def test_reject_bad_capture(self):
        plan = _plan()
        for change in (lambda lanes: lanes[0]['events'][0]['args'].update(gpu_dropped='1'),
                       lambda lanes: lanes[0]['events'][0]['args'].update(invocation='1'),
                       lambda lanes: lanes[1]['events'].pop(),
                       lambda lanes: lanes[2]['events'].pop(),
                       lambda lanes: lanes[2]['events'][0]['args'].update(site='101'),
                       lambda lanes: lanes[2]['events'][0].update(name='hefra_poly_add_u32'),
                       lambda lanes: lanes[3]['events'][0]['args'].update(origin='100'),
                       lambda lanes: lanes[3]['events'][0]['args'].update(context='2'),
                       lambda lanes: lanes[4]['events'][0]['args'].update(purpose='EVK')):
            data = _trace(plan)
            change(data['lanes'])
            with self.assertRaises(ValueError):
                st.report(data, plan)

    def test_hds_schedule_not_descriptor_index(self):
        def record(flags):
            name = b'hefra_ct_unpack_u32'
            header = struct.pack('<14I', 6, 5, 0, 0, 256, 2, 1, 256, 1, 1, 0, 1, 1, flags)
            binding = struct.pack('<IIQQQQII', 0, 1, 0, 123, 123, 0, 0, 0)
            return header+binding+bytes([len(name)])+name+struct.pack('<Q', st.N)

        for repeats in (1, 3):
            table = st._hds.encode_static([record(3)] + [record(2)]*repeats, repeats+1)
            self.assertEqual(st._hds.layout(table)[0], 3 if repeats == 1 else 4)
            sites = st._sites(table, 4)
            self.assertEqual(list(sites), list(range(1, repeats+1)))
            self.assertEqual(sites[1], st.Site(5, 'ct_unpack', 2, (), ((0, 0, 123),)))


if __name__ == '__main__':
    unittest.main()
