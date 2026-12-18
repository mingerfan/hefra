"""Isolated native tests; run with hefra as described in ks-pass.md."""
import unittest

PREFIX = 'bench-ckks-bootstrap-ks-'
PROBLEM = 'hefra.keyswitch_problem'
CHOICE = 'hefra.keyswitch_choice'
POLICIES = ('digits', 'bytes', 'moddown', 'reuse', 'hoist', 'adaptive')


def option(p, width, *ids):
    return dict(p_count=p, digit_width=width, digits=len(ids), active_digit_ids=ids,
                margin_millibits=100 if width else -1)


def site(i, q, *opts, source=None, key='ks0.rot.5', kind='rot'):
    return dict(site_id=i, source_value_id=i if source is None else source,
                key=key, kind=kind, q_count=q, options=opts)


TOP = site(0, 43, option(11, 0, 0, 1, 2, 3))
Q24 = (option(11, 0, 0, 1, 2), option(8, 8, 0, 1, 2), option(6, 6, 0, 1, 2, 3))
Q6 = (option(11, 0, 0), option(6, 6, 0), option(8, 8, 0))


def attr(value):
    if isinstance(value, dict):
        return ir.DictAttr.get({key: attr(v) for key, v in value.items()})
    if isinstance(value, (list, tuple)):
        return ir.ArrayAttr.get([attr(v) for v in value])
    if isinstance(value, str):
        return ir.StringAttr.get(value)
    if isinstance(value, int):
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
    if isinstance(value, float):
        return ir.FloatAttr.get_f64(value)
    return value


@unittest.skipUnless(__name__ == '__main__', 'requires the ckks_bootstrap extension profile')
class KeySwitchPassTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(create_context())
        self.enterContext(ir.Location.unknown())

    def choose(self, policy, *sites, N=65536):
        module = ir.Module.create()
        attrs = module.operation.attributes
        problem = attr(dict(version=1, N=N, sites=sites))
        attrs[PROBLEM] = problem
        self.assertTrue(module.operation.verify())
        passmanager.PassManager.parse(f'builtin.module({PREFIX}{policy})').run(module.operation)
        self.assertTrue(module.operation.verify())
        self.assertEqual(list(module.body.operations), [])
        self.assertEqual(set(attrs), {PROBLEM, CHOICE})
        self.assertEqual(attrs[PROBLEM], problem)
        indices = [a.value for a in attrs[CHOICE]['indices']]
        self.assertEqual(attrs[CHOICE], attr(dict(version=1, indices=indices)))
        if indices:
            for i, s in zip(indices, sites, strict=True):
                self.assertIn(i, range(len(s['options'])))
        return indices

    def test_local_objectives_and_fixed_compatibility(self):
        for policy in POLICIES:
            with self.subTest(policy=policy):
                self.assertEqual(self.choose(policy, TOP), [0])  # negative margin is legal
                self.assertEqual(self.choose(policy), [])
        request = site(9, 24, *Q24)  # 105, 96, 120 MiB
        for i, policy in enumerate(('digits', 'bytes', 'moddown')):
            self.assertEqual(self.choose(policy, request), [i])
        more = site(0, 24, option(11, 0, 0, 1, 2, 3, 4), *Q24[1:])
        self.assertEqual(self.choose('digits', more), [1])

    def test_real_mixed_graph_budget_and_replay(self):
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from benchmarks.ckks_bootstrap import ks_matrix
        from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1, verify_rns_artifact

        ctx, graph, opts, _ = ks_matrix.circuit('mixed')
        with TemporaryDirectory() as folder:
            for budget, expected in ((0, 228), (216, 216), (215, 244)):
                strategy = ks_matrix.strategy_name('adaptive', 2, budget)
                root = Path(folder)/str(budget)
                warning = self.assertWarns(NumericWarning) if budget != 215 else nullcontext()
                with self.subTest(budget=budget), warning:
                    a = compile_stage1(graph, root, context=ctx, keyswitch_passes=[strategy, 'hefra-ks-fixed'],
                                       allow_research=True, **opts)
                plan = a.manifest['keyswitch']
                if budget == 215:
                    # Explicit fallback has no policy budget. Never confuse this
                    # estimate with a successful Stage 2 resident allocation.
                    self.assertEqual(plan['strategy'], 'hefra-ks-fixed')
                else:
                    self.assertEqual(plan['strategy'], strategy)
                    with self.assertRaises(Stage1Error):
                        verify_rns_artifact(root)
                data = ks_matrix.describe(a, 'adaptive')
                self.assertEqual((data['live_mod_up'], data['live_digits']), (9 if budget == 216 else 8, 12))
                self.assertEqual(sum((k['q']+k['p'])*len(k['digits']) for k in data['coverage'].values()), expected)
                self.assertTrue(all(k['minimum_margin_bits'] > 0 for k in data['coverage'].values()))
                self.assertEqual(verify_rns_artifact(root, allow_research=True).manifest['keyswitch'], plan)

    def test_key_reuse_is_not_source_reuse(self):
        # Same key, different levels, site IDs and option ordinals out of order.
        rows = [site(9, 6, *Q6), site(3, 24, *Q24)]
        self.assertEqual(self.choose('reuse', *rows), [2, 1])  # one P8/w8 key
        self.assertEqual(self.choose('hoist', *rows), [1, 1])
        self.assertEqual(self.choose('reuse', *rows, TOP), [0, 0, 0])
        self.assertEqual(self.choose('bytes', *rows, TOP), [1, 1, 0])

    def test_fanout_and_serial(self):
        # Fixed and P8 have the same digit count, not the same ModUp.
        first = site(0, 24, Q24[0])
        other = site(1, 24, *Q24, key='ks0.conj.131071', kind='conj')
        for policy in ('hoist', 'adaptive'):
            self.assertEqual(self.choose(policy, first, other), [0, 1])
            self.assertEqual(self.choose(policy, first, other | {'source_value_id': 0}), [0, 0])
        self.assertEqual(self.choose('reuse', first, other | {'source_value_id': 0}), [0, 1])

    def test_frequency_and_joint_budget(self):
        rows = [TOP, *(site(i, 24, *Q24) for i in range(1, 5))]
        self.assertEqual(self.choose('adaptive', *rows[:2]), [0, 0])
        self.assertEqual(self.choose('adaptive', *rows), [0, 1, 1, 1, 1])
        for budget in (216, 311):
            self.assertEqual(self.choose(f'adaptive{{budget-mib={budget}}}', *rows), [0]*5)
        self.assertEqual(self.choose('adaptive{budget-mib=215}', *rows), [])
        self.assertEqual(self.choose('adaptive{budget-mib=156}', *rows, N=32768), [0, 1, 1, 1, 1])
        # One Q6 use can borrow P8/w8 for free; two amortize another 12 MiB.
        low = [site(6, 6, *Q6), site(7, 6, *Q6)]
        self.assertEqual(self.choose('adaptive{ranks=1 budget-mib=324}', *rows, low[0]),
                         [0, 1, 1, 1, 1, 2])
        self.assertEqual(self.choose('adaptive{ranks=1 budget-mib=324}', *rows, *low),
                         [0, 1, 1, 1, 1, 1, 1])  # unique keys: 216 + 96 + 12

    def test_original_owners_and_union(self):
        rows = [site(0, 6, option(11, 0, 0, 2)), site(1, 6, option(11, 0, 1, 2))]
        self.assertEqual(self.choose('adaptive{budget-mib=50}', *rows), [])
        self.assertEqual(self.choose('adaptive{budget-mib=51}', *rows), [0, 0])
        same_bytes = site(0, 4, option(3, 0, 0, 2), option(3, 2, 0, 1))
        for ranks, index in ((1, 0), (2, 1), (3, 0), (2, 1)):
            self.assertEqual(self.choose(f'adaptive{{ranks={ranks}}}', same_bytes), [index])

    def test_cross_schemes_are_pinned_and_shared(self):
        enter = site(0, 2, option(2, 2, 0), key='ks0.cross.boot_sparse_h32', kind='cross')
        leave = site(1, 43, *TOP['options'], key='boot_sparse_h32.cross.ks0', kind='cross')
        twice = [enter, leave, enter | dict(site_id=2, source_value_id=4), leave | dict(site_id=3, source_value_id=6)]
        for policy in POLICIES:
            self.assertEqual(self.choose(policy, *twice), [0]*4)
        self.assertEqual(self.choose('adaptive{budget-mib=220}', *twice), [0]*4)
        self.assertEqual(self.choose('adaptive{budget-mib=219}', *twice), [])
        for s, opts in ((enter, [option(3, 2, 0)]), (enter, [option(2, 0, 0)]), (enter, [option(2, 2, 1)]),
                        (enter, [option(2, 2, 0, 1)]), (leave, [option(11, 11, 0, 1, 2, 3)]),
                        (leave, [option(2, 0, 0)]), (leave, Q24)):
            with self.subTest(opts=opts), self.assertRaisesRegex(ir.MLIRError, PROBLEM):
                self.choose('bytes', s | dict(options=opts))

    def test_sse_template_and_replay(self):
        from tempfile import TemporaryDirectory
        from benchmarks.ckks_bootstrap import ks_matrix, verify
        from hefra.stage1 import NumericWarning, verify_rns_artifact
        with TemporaryDirectory() as folder, self.assertWarns(NumericWarning):
            root = Path(folder)
            a, row, _, _, ids, _ = ks_matrix.execute(root/'compiled', root/'cache', 'sse_dense', 'adaptive', 1, 0, {})
            row['input_scale_bits'] = a.manifest['interface']['inputs'][0]['scale_bits']
            row['output_scale_bits'] = [p['scale_bits'] for p in a.manifest['interface']['outputs']]
            self.assertEqual(verify._matrix(row), 3)
            self.assertEqual(len([k for k in ids if '.cross.' in k]), 2)
            m = verify_rns_artifact(a.root, allow_research=True).manifest
            self.assertEqual([p['proposal']['template'] for p in m['bootstrap']['plans']], ['sse_dense']*2)
            cross = [s for s in m['keyswitch']['sites'] if s['requirement']['kind'] == 'cross']
            self.assertEqual([s['evk_id'] for s in cross], [cross[0]['evk_id'], cross[1]['evk_id']]*2)
            row['keyswitch']['coverage'][cross[0]['evk_id']]['references'] = 1
            with self.assertRaises(AssertionError):
                verify._matrix(row)

    def test_small_sse_witness(self):
        from contextlib import closing
        from tempfile import TemporaryDirectory
        from benchmarks.ckks_bootstrap import sse, wide
        from benchmarks._ckks_client import CkksClient
        from hefra.stage1 import CryptoContext
        from hefra.stage1._native_sse import compile_sse_lift
        from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
        from hashlib import sha256
        from array import array

        q, p = wide.Q43[:6], wide.P22[:3]
        ctx = CryptoContext(64, q, p, (q[:2], q[:4], q), (q[:3], q[3:]), catalog='rational',
                            security_profile='test-only-ternary')
        reports = []
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a = compile_sse_lift(root/'lift', context=ctx, scale=wide.SCALE, allow_research=True)
            for fmt in wide.WORDS:
                with closing(CkksClient(ctx, fmt, seed=17)) as c:
                    x = c.encrypt([.25-.125j]*32, q[:2], wide.SCALE, nonce=43)
                    ids, mounts = c.provision_evks(a.manifest['evks'], root/'keys', workers=1)
                    key = Path(mounts['evk', ids['ks0.cross.boot_sparse_h32.p2.w2']])
                    bundle = compile_stage2_cpu(a.root, root/(fmt+'.hefra'), residue_format=fmt,
                                                evk_content_ids=ids, allow_research=True)
                    words, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                                     residue_format=fmt, mounts=mounts, allowlist=sse.CPU_BUILTINS,
                                                     output_words=2*ctx.N*len(q))
                    self.assertFalse(stats.live_allocations)
                    y = array(x.typecode, words)
                    report = sse.witness(c, ctx, 32, x, y, key)
                    self.assertGreater(report['total']['max_abs'], 0)
                    self.assertLessEqual(report['carry']['max_abs'], 16)
                    reports.append(report)
                    y[0] ^= 1
                    with self.assertRaises(AssertionError):
                        sse.witness(c, ctx, 32, x, y, key)
        self.assertEqual(reports[0], reports[1])

    def test_s2c_proposals(self):
        for option, template in (('', 's2c_q34'), ('{recovery=512}', 's2c_q34'),
                                 ('{recovery=128}', 's2c_q34_r128'), ('{recovery=32}', None),
                                 ('-real', 's2c_q43_real_k17'), ('-real{k=17}', 's2c_q43_real_k17'),
                                 ('-real{k=12}', 's2c_q43_real_k12'), ('-real{k=13}', None)):
            module = ir.Module.create()
            attrs = module.operation.attributes
            attrs['hefra.bootstrap_phase'] = attr('propose')
            pm = passmanager.PassManager.parse('builtin.module(bench-ckks-bootstrap-s2c'+option+')')
            if template is None:
                with self.assertRaisesRegex(ir.MLIRError, 'k=12' if '-real' in option else 'recovery'):
                    pm.run(module.operation)
                self.assertNotIn('hefra.bootstrap_proposal', attrs)
                continue
            pm.run(module.operation)
            self.assertTrue(module.operation.verify())
            self.assertEqual(attrs['hefra.bootstrap_proposal'], attr(dict(version=1, template=template,
                                                                          input_level=3, max_abs_input=1.)))
            self.assertFalse(list(module.body.operations))

    def test_projection_cannot_replace_identity(self):
        import tempfile
        from benchmarks.ckks_bootstrap import wide
        from hefra.dsl import fhe, fhe_func
        from hefra.stage1 import PlanningUnsat, Stage1Error, compile_stage1

        @fhe_func(logN=16, input_bounds={'x': .5})
        def identity(x: fhe.Ciphertext):
            return fhe.bootstrap(x)

        options = dict(context=wide.context('q43p11'), bootstrap_passes=['bench-ckks-bootstrap-s2c-real'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'wrong.s1'
            with self.assertRaisesRegex(Stage1Error, 'research'):
                compile_stage1(identity, root, **options)
            with self.assertRaisesRegex(PlanningUnsat, 'real_projection'):
                compile_stage1(identity, root, allow_research=True, **options)
            self.assertFalse(root.exists())

    def test_invalid_options_fail_not_abstain(self):
        for bad in ('ranks=0', 'ranks=-2', 'budget-mib=-1'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ir.MLIRError, 'ranks > 0'):
                self.choose(f'adaptive{{{bad}}}', TOP)
        for bad in ('adaptive{bogus=1}', 'digits{ranks=2}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.choose(bad, TOP)

    def test_malformed_problem_cannot_write_a_choice(self):
        problem = dict(version=1, N=65536, sites=[TOP])
        bad = [problem | dict(version=2), problem | dict(N=0), problem | dict(N=2**62),
               problem | dict(sites=[TOP, TOP]), problem | dict(extra=1)]
        for patch in (dict(q_count=-1), dict(key='ks0.rot.5.p6.w6'), dict(options=[]), dict(options=[Q24[1]]),
                      dict(options=[*Q24, Q24[1]]), dict(options=[option(11, 0, 2, 2)])):
            bad.append(problem | dict(sites=[TOP | patch]))
        for patch in (dict(digits=1), dict(extra=1), dict(margin_millibits='0'),
                      dict(p_count=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 11))):
            bad.append(problem | dict(sites=[site(0, 24, Q24[0] | patch)]))
        for data in bad + [problem, None]:
            module = ir.Module.create() if data else ir.Module.parse('module { module {} }')
            module.operation.attributes[PROBLEM] = attr(data or problem)
            if data is problem:
                module.operation.attributes[CHOICE] = attr(dict(version=1, indices=[]))
            before = str(module)
            with self.subTest(data=data), self.assertRaisesRegex(ir.MLIRError, PROBLEM):
                passmanager.PassManager.parse(f'builtin.module({PREFIX}bytes)').run(module.operation)
            self.assertEqual(str(module), before)


if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hefra.bench import ckks_bootstrap
    from hefra.mlir import create_context, ir, passmanager

    ckks_bootstrap.register_passes()
    unittest.main()
