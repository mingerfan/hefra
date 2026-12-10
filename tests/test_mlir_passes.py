"""Native L0 passes: HEFRA_TEST_NATIVE=1 python -m unittest discover -s tests -p test_mlir_passes.py"""

import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


GATE_A = "hefra-verify-fhe-crypto-contract"
LOWER = "convert-fhe-to-rns"
LOWER_PIPELINE = "hefra-convert-fhe-to-rns"
GATE_B = "hefra-verify-rns-artifact"
FUSE = "hefra-flow-fuse-pointwise"
CT = "!fhe.ct<ctx=@ctx, keyset=@ks, level=1, ncomp=2, scale=1.0:f64>"
POLY = "!rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,17]>, domain=ntt>"
CONTEXT = '''#fhe.crypto_context<{
  scheme="CKKS", ring={N=8}, working_prime_universe=[17,97,113], ordered_P=[193],
  basis_at_level=[[113],[97,17],[97,17,113]], digit_partition=[[17,97],[113]],
  ntt_convention="bit-reversed", arith_convention="canonical", slot_map="pow5",
  rotation_order="switch-first", encoder_convention="RN64", ks_gadget="hybrid",
  security_profile="test-only", default_input_bound=1}>'''


@unittest.skipUnless(os.environ.get("HEFRA_TEST_NATIVE") == "1", "Requires native MLIR")
class MlirPassesTest(unittest.TestCase):
    def setUp(self):
        from hefra import mlir

        self.mlir = mlir
        self.enterContext(mlir.create_context())

    def pipeline(self, module, *names, verify=True):
        pm = self.mlir.passmanager.PassManager.parse(f"builtin.module({','.join(names)})")
        pm.enable_verifier(verify)
        pm.run(module.operation)
        if verify:
            self.assertTrue(module.operation.verify())

    def parse(self, text):
        return self.mlir.ir.Module.parse(text)

    def rejects(self, module, name, diagnostic):
        # Disable the pass manager's verifier: it must be the pass that rejects.
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, diagnostic):
            self.pipeline(module, name, verify=False)

    def test_gate_a_residuals(self):
        for op, diag in [
            ('fhe.poly_eval %x {coeffs=dense<[1.0,2.0]>:tensor<2xf64>, basis="monomial", '
             'domain=[-1.0:f64,1.0:f64]}', 'expanded'),
            ('fhe.nonlinear %x {fn="sin", profile="p"}', 'expanded'),
            ('fhe.bootstrap %x {target_level=1:i32, verified=true}', 'unverified bootstrap'),
            ('fhe.region(%x) attributes {contract=#fhe.region_contract<depth_cost=0, '
             'scale_mode="preserve">} { ^entry(%v: !c): fhe.yield %v : !c }', 'inlined'),
        ]:
            with self.subTest(op=op):
                module = self.parse(f'!c = {CT}\nmodule {{ func.func @f(%x: !c) {{'
                                    f' %a = {op} : (!c) -> !c\n return }} }}')
                self.rejects(module, GATE_A, diag)

    def test_gate_a_sum_one_ulp(self):
        # Construct valid IR, then change the RHS (the parser itself checks sums).
        module = self.parse(f'!c = {CT}\n!d = {CT.replace("1.0", "0x3ff0000000000001")}\n'
                            'module { func.func @f(%x: !c, %y: !d) { '
                            '%a = fhe.add %x, %x : (!c,!c) -> !c\n return } }')
        self.pipeline(module, GATE_A)
        block = module.body.operations[0].regions[0].blocks[0]
        block.operations[0].operands[1] = block.arguments[1]
        self.rejects(module, GATE_A, 'scale bits')

    def test_gate_a_non_nested_mod_drop(self):
        module = self.parse(f'!c = {CT}\n!d = {CT.replace("level=1", "level=0")}\n'
                            'module { func.func @f(%x: !c) { %y = fhe.mod_drop %x '
                            '{target_level=0:i32} : (!c) -> !d\n return } }')
        module.operation.attributes['fhe.crypto_context'] = self.mlir.ir.Attribute.parse(CONTEXT)
        self.rejects(module, GATE_A, 'proper subset')

    def test_gate_a_requires_planned_ports(self):
        # Declarations have no SSA values. Their type attrs (and other nested
        # type attrs) must be checked, not just the ops that compute ciphertexts.
        for source in [CT.replace('level=1, ', ''), CT.replace(', scale=1.0:f64', ''),
                       '!fhe.pt<ctx=@ctx>', '!fhe.pt<ctx=@ctx,scale=1.0:f64>', '!fhe.pt<ctx=@ctx,level=0>']:
            for body in [f'module {{ func.func private @f() -> {source} }}',
                         f'module {{ func.func @f(%unused: {source}) {{ return }} }}',
                         f'module attributes {{hefra.extra={{nested=[{source}]}}}} {{}}']:
                with self.subTest(body=body):
                    self.rejects(self.parse(body), GATE_A, 'level and scale')
            with self.subTest(lower=source):
                self.rejects(self.parse(f'module attributes {{fhe.crypto_context={CONTEXT}}} '
                                        f'{{ func.func private @f({source}) }}'), LOWER, 'legalize')

    def test_basic_lowering(self):
        module = self.parse(f'''!c = {CT}
        module attributes {{fhe.crypto_context={CONTEXT}}} {{
          func.func @sum(%x: !c, %y: !c) -> !c {{
            %a = fhe.add %x, %y : (!c,!c) -> !c
            %b = fhe.neg %a : (!c) -> !c
            return %b : !c
          }} }}''')
        self.pipeline(module, GATE_A, LOWER, GATE_B)
        text = str(module)
        self.assertNotIn('fhe.', text)
        self.assertIn('ids = [97, 17]', text)
        for name in ('ct_unpack', 'poly_add', 'poly_neg', 'ct_pack'):
            self.assertEqual(text.count('rns.' + name), 2)
        self.assertIn('!rns.ct<', text)

    def test_sum_with_a_wider_rhs(self):
        for name in ('add', 'sub'):
            with self.subTest(op=name):
                module = self.parse(f'''!narrow = {CT}
                  !wide = {CT.replace('ncomp=2', 'ncomp=3')}
                  module attributes {{fhe.crypto_context={CONTEXT}}} {{
                    func.func @sum(%x: !narrow, %y: !wide) -> !wide {{
                      %z = fhe.{name} %x, %y : (!narrow,!wide) -> !wide
                      return %z : !wide
                    }} }}''')
                loaded = self.lower_and_reload(module)
                lhs, rhs, low, mid, *tail, pack, ret = self.body_ops(loaded)
                self.assertEqual([op.operation.name for op in (low, mid)], ['rns.poly_' + name] * 2)
                for i, part in enumerate((low, mid)):
                    self.assertEqual(list(part.operands), [lhs.results[i], rhs.results[i]])
                if name == 'sub':
                    neg, = tail
                    self.assertEqual(neg.operation.name, 'rns.poly_neg')
                    self.assertEqual(list(neg.operands), [rhs.results[2]])
                    high = neg.results[0]
                else:
                    self.assertEqual(tail, [])
                    high = rhs.results[2]
                self.assertEqual(list(pack.operands), [low.results[0], mid.results[0], high])
                self.assertEqual(list(ret.operands), list(pack.results))

    def test_plain_lowering_preserves_scale_bits(self):
        scale = '0x3FF0000000000001'
        ct = CT.replace('1.0', scale)
        pt = f'!fhe.pt<ctx=@ctx, level=1, scale={scale}:f64>'
        module = self.parse(f'''!c = {ct}
          !p = {pt}
          module attributes {{fhe.crypto_context={CONTEXT}}} {{ func.func @f(%x: !c) -> !c {{
            %r = fhe.const_raw {{raw_id="w",sha256="{'a' * 64}",shape=array<i64:4>}} : tensor<4xf64>
            %p = fhe.encode %r : (tensor<4xf64>) -> !p
            %y = fhe.sub_plain %x, %p : (!c,!p) -> !c
            return %y : !c }} }}''')
        self.pipeline(module, GATE_A, LOWER, GATE_B)
        ops = {op.operation.name: op for op in module.body.operations[0].regions[0].blocks[0].operations}
        self.assertEqual(int(ops['rns.raw_ref'].attributes['byte_len']), 32)
        expected = self.mlir.ir.Type.parse(f'!rns.pt<ctx=@ctx,basis=#rns.basis<ids=[97,17]>,'
                                           f'domain=ntt, scale={scale}:f64>')
        self.assertEqual(ops['rns.encode_ckks'].results[0].type, expected)
        # Plain subtraction changes component zero only.
        pack = ops['rns.ct_pack']
        self.assertEqual(pack.operands[0], ops['rns.poly_sub'].results[0])
        self.assertEqual(pack.operands[1], ops['rns.ct_unpack'].results[1])

    def unary_module(self, op, source=CT, dest=CT, ctx=CONTEXT):
        return self.parse(f'''!a = {source}
          !b = {dest}
          module attributes {{fhe.crypto_context={ctx}}} {{ func.func @f(%x: !a) -> !b {{
            %y = fhe.{op} : (!a) -> !b
            return %y : !b }} }}''')

    def lower_and_reload(self, module, lower=LOWER):
        self.pipeline(module, GATE_A, lower, GATE_B)
        with io.BytesIO() as stream:
            module.operation.write_bytecode(stream)
            data = stream.getvalue()
        self.assertTrue(data.startswith(b'ML\xefR'))
        loaded = self.parse(data)
        self.pipeline(loaded, GATE_B)
        self.assertEqual(str(loaded), str(module))
        return loaded

    @staticmethod
    def body_ops(module):
        return list(module.body.operations[0].regions[0].blocks[0].operations)

    def test_key_switch_lowerings(self):
        # At L1 digit 1 disappears. EVK rows 0 and 2 both survive: the
        # sparse indices must be used at every mod_up and on the inner op.
        ctx = CONTEXT.replace('[[17,97],[113]]', '[[97],[113],[17]]').replace('[193]', '[{id=9,value=193}]')
        for kind, step, g in [('relin', None, None), ('rot', 1, 5), ('rot', -1, 13), ('conj', None, 15)]:
            with self.subTest(kind=kind, step=step):
                source = CT.replace('ncomp=2', 'ncomp=3') if kind == 'relin' else CT
                op = {'rot': f'rotate %x {{step={step}:i32}}', 'conj': 'conjugate %x', 'relin': 'relin %x'}[kind]
                module = self.lower_and_reload(self.unary_module(op, source, ctx=ctx))
                ops = self.body_ops(module)

                def named(name):
                    return [v for v in ops if v.operation.name == 'rns.' + name]

                unpack, = named('ct_unpack')
                ref, = named('evk_ref')
                sw, = named('key_switch_inner')
                pack, = named('ct_pack')
                ups = named('mod_up')
                key = self.mlir.inspect_type(ref.results[0].type)
                src, dst = ('s^2', 's') if g is None else ('s', 'inv_sigma_s')
                self.assertEqual(key, dict(kind='rns.evk', ctx='ctx', keyset='ks', evk_kind=kind,
                                           src=src, dst=dst, active_digits=[0, 2], basis=[97, 17, 9], galois_elt=g))
                self.assertEqual(ref.attributes['key_name'].value, f'ks.{kind}' + ('' if g is None else f'.{g}'))
                self.assertEqual(ref.attributes['dir'].value, src + '->' + dst)
                self.assertEqual(list(ref.attributes['active_digits']), [0, 2])
                self.assertEqual(list(self.mlir.ir.DenseIntElementsAttr(sw.attributes['active_digit_ids'])), [0, 2])
                self.assertEqual([int(u.attributes['digit_idx']) for u in ups], [0, 2])
                coeff = named('intt')[0]
                self.assertEqual(coeff.operands[0], unpack.results[-1])
                for i, up in enumerate(ups):
                    self.assertEqual(up.operands[0], coeff.results[0])
                    self.assertEqual(sw.operands[i].owner.operation.name, 'rns.ntt')
                    self.assertEqual(sw.operands[i].owner.operands[0], up.results[0])
                self.assertEqual(sw.operands[-1], ref.results[0])

                down = named('mod_down')
                self.assertEqual(len(down), 2)
                switched = []
                for i, d in enumerate(down):
                    self.assertEqual(d.operands[0].owner.operation.name, 'rns.intt')
                    self.assertEqual(d.operands[0].owner.operands[0], sw.results[i])
                    ntt, = [n for n in named('ntt') if n.operands[0] == d.results[0]]
                    switched.append(ntt.results[0])
                sums = named('poly_add')
                self.assertEqual(list(sums[0].operands), [unpack.results[0], switched[0]])
                if g is None:
                    self.assertEqual(list(sums[1].operands), [unpack.results[1], switched[1]])
                    self.assertEqual(list(pack.operands), [s.results[0] for s in sums])
                else:
                    autos = named('automorphism')
                    self.assertEqual([int(a.attributes['galois_elt']) for a in autos], [g, g])
                    self.assertEqual([a.operands[0] for a in autos], [sums[0].results[0], switched[1]])
                    self.assertEqual(list(pack.operands), [a.results[0] for a in autos])

    def test_rotation_identity_and_degree(self):
        for step in [0, 4, -8]:
            module = self.lower_and_reload(self.unary_module(f'rotate %x {{step={step}:i32}}'))
            ops = self.body_ops(module)
            self.assertEqual([op.operation.name for op in ops], ['rns.ct_unpack', 'rns.ct_pack', 'func.return'])
            self.assertEqual(list(ops[0].results), list(ops[1].operands))
        self.rejects(self.unary_module('rotate %x {step=0:i32}', ctx=CONTEXT.replace('N=8', 'N=2')),
                     LOWER, 'N >= 4')

    def rescale_cases(self):
        # Compact IDs are intentionally not the prime values. Actual u64 and
        # u32 tail primes from test_oracle; the dual product exceeds 53 bits.
        for primes, dst, src in [([17, 97, 1125899906842273], [0, 1], [0, 1, 2]),
                                 ([17, 97, 536870849, 536870657], [0, 1], [0, 1, 2, 3]),
                                 ([17, 97, 113], [2], [0, 1])]:  # non-nested (logical IR)
            records = ','.join(f'{{id={i},value={p}}}' for i, p in enumerate(primes))
            ctx = (CONTEXT.replace('universe=[17,97,113]', f'universe=[{records}]')
                   .replace('[[113],[97,17],[97,17,113]]', str([dst, src]))
                   .replace('[[17,97],[113]]', str([[i] for i in range(len(primes))])))
            divisor = (math.prod(primes[i] for i in set(src) - set(dst)) /
                       math.prod(primes[i] for i in set(dst) - set(src)))
            dest = CT.replace('level=1', 'level=0').replace('1.0', repr(1.0 / divisor))
            yield ctx, dest, src, dst

    def test_rescale_lowerings(self):
        for ctx, dest, src, dst in self.rescale_cases():
            expected = 'last' if src[:-1] == dst else 'basis'
            with self.subTest(src=src, dst=dst):
                module = self.lower_and_reload(self.unary_module('rescale_next %x', CT, dest, ctx))
                unpack, *parts, pack, ret = self.body_ops(module)
                self.assertEqual(unpack.operation.name, 'rns.ct_unpack')
                for i in (0, 1):
                    c, r, n = parts[3*i:3*i+3]
                    self.assertEqual(self.mlir.inspect_type(c.results[0].type)['basis'], src)
                    self.assertEqual(self.mlir.inspect_type(r.results[0].type)['basis'], dst)
                    self.assertEqual([op.operation.name for op in (c, r, n)],
                                     ['rns.intt', 'rns.rescale_' + expected, 'rns.ntt'])
                    self.assertEqual([c.operands[0], r.operands[0], n.operands[0], pack.operands[i]],
                                     [unpack.results[i], c.results[0], r.results[0], n.results[0]])
                self.assertEqual(ret.operands[0], pack.results[0])
                with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'scale bits'):
                    scale = self.mlir.inspect_type(pack.results[0].type)['scale']
                    self.unary_module('rescale_next %x', CT, dest.replace(repr(scale), repr(math.nextafter(scale, math.inf))), ctx)

    def test_mod_drop_then_reinterpret_scale(self):
        module = self.parse(f'''!src = {CT.replace('level=1', 'level=2')}
          !drop = {CT}
          !out = {CT.replace('1.0', '2.0')}
          module attributes {{fhe.crypto_context={CONTEXT}}} {{
            func.func @scale(%x: !src) -> !out {{
              %d = fhe.mod_drop %x {{target_level=1:i32}} : (!src) -> !drop
              %s = fhe.reinterpret_scale %d {{target_scale=2.0:f64}} : (!drop) -> !out
              return %s : !out
            }} }}''')
        loaded = self.lower_and_reload(module, LOWER_PIPELINE)
        ops = self.body_ops(loaded)
        self.assertEqual([op.operation.name for op in ops], [
            'rns.ct_unpack', 'rns.drop_limbs', 'rns.drop_limbs',
            'rns.ct_pack', 'rns.ct_pack', 'func.return',
        ])
        unpack, lo, hi, dropped, scaled, ret = ops
        self.assertEqual([lo.operands[0], hi.operands[0]], list(unpack.results))
        self.assertEqual(list(dropped.operands), [lo.results[0], hi.results[0]])
        self.assertEqual(list(scaled.operands), list(dropped.operands))
        self.assertEqual(list(ret.operands), list(scaled.results))
        self.assertEqual(self.mlir.inspect_type(dropped.results[0].type)['scale'], 1.0)
        scaled_type = self.mlir.inspect_type(scaled.results[0].type)
        self.assertEqual(scaled_type['scale'], 2.0)
        self.assertEqual(scaled_type['basis'], [97, 17])

    def custom_call_module(self):
        return self.parse(f'''!c = {CT}
          !p = !fhe.pt<ctx=@ctx,level=1,scale=1.0:f64>
          module attributes {{fhe.crypto_context={CONTEXT}, hefra.research_opaque=true}} {{
            func.func @f(%x: !c, %p: !p) -> (!c, !c) {{
              %r:2 = fhe.custom_call @transform(%x,%p) {{contract_sha256="{'a' * 64}", params={{k=2}}}}
                  : (!c,!p) -> (!c,!c)
              return %r#0,%r#1 : !c,!c }} }}''')

    def test_custom_call_authorization(self):
        module = self.lower_and_reload(self.custom_call_module())
        call, ret = self.body_ops(module)
        self.assertEqual(call.operation.name, 'rns.opaque_call')
        self.assertEqual(call.attributes['callee'].value, 'transform')
        self.assertEqual(int(call.attributes['params']['k']), 2)
        self.assertEqual(call.attributes['contract_sha256'].value, 'a' * 64)
        self.assertEqual([self.mlir.inspect_type(x.type)['kind'] for x in call.operands], ['rns.ct', 'rns.pt'])
        self.assertEqual(list(call.results), list(ret.operands))
        for name in [GATE_A, LOWER]:
            for field, invalid, diag in [('hefra.research_opaque', [None, 'false', '1:i64', '"true"'], 'authorization'),
                                         ('contract_sha256', [None, '42', '"short"', f'"{"A" * 64}"'], 'contract_sha256')]:
                for bad in invalid:
                    with self.subTest(name=name, field=field, bad=bad):
                        m = self.custom_call_module()
                        op = m.body.operations[0].regions[0].blocks[0].operations[0]
                        if field == 'hefra.research_opaque':
                            op.attributes[field] = self.mlir.ir.BoolAttr.get(True)  # not module authorization
                            attrs = m.operation.attributes
                        else:
                            attrs = op.attributes
                        if bad is None:
                            del attrs[field]
                        else:
                            attrs[field] = self.mlir.ir.Attribute.parse(bad)
                        self.rejects(m, name, diag)

    def test_bytecode_gate_b_in_fresh_process(self):
        producers = [self.unary_module('relin %x', CT.replace('ncomp=2', 'ncomp=3')),
                     self.unary_module('rotate %x {step=-1:i32}'), self.unary_module('conjugate %x'),
                     self.custom_call_module()]
        producers.extend(self.unary_module('rescale_next %x', CT, dest, ctx)
                         for ctx, dest, _, _ in self.rescale_cases())
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, producer in enumerate(producers):
                self.pipeline(producer, GATE_A, LOWER)
                path = Path(tmp) / f'program{i}.rns.mlirbc'
                with path.open('wb') as stream:
                    producer.operation.write_bytecode(stream)
                paths.append(str(path))
            script = '''from pathlib import Path
import sys
from hefra.mlir import create_context, ir, passmanager
with create_context():
    gate = passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)')
    for path in sys.argv[1:]:
        data = Path(path).read_bytes()
        assert data.startswith(b'ML\\xefR')
        module = ir.Module.parse(data)
        gate.run(module.operation)
        assert module.operation.verify()
'''
            subprocess.run([sys.executable, '-c', script, *paths], check=True)

    def test_lower_rejects_residual_fhe_metadata(self):
        m = self.custom_call_module()
        op = self.body_ops(m)[0]
        op.attributes['params'] = self.mlir.ir.Attribute.parse(f'{{bad_type={CT}}}')
        self.pipeline(m, GATE_A)  # planned, but not legal in the output artifact
        self.rejects(m, LOWER, 'non-Stage 1 type')

    def test_unsupported_lowering_fails_closed(self):
        self.rejects(self.unary_module('nonlinear %x {fn="sin", profile="p"}'), LOWER, 'fhe.nonlinear')

    def test_gate_b_dialect_whitelist(self):
        for op in ('%s = stream.timepoint_immediate', '%f = hal.fence_create : () -> !hal.fence',
                   '%v = flow.param_ref {scope="raw",key="w",spans=[[0,4,0]]} : tensor<4xi8>',
                   f'%n = fhe.neg %x : ({CT}) -> {CT}',
                   '%i = arith.constant 1 : index'):
            with self.subTest(op=op):
                arg = '%x: ' + CT if 'fhe.neg' in op else ''
                module = self.parse(f'module {{ func.func @f({arg}) {{ {op}\n return }} }}')
                self.rejects(module, GATE_B, 'Stage 1 whitelist')
        self.rejects(self.parse('module { vm.module @empty {} }'), GATE_B, 'Stage 1 whitelist')

    def test_gate_b_domain(self):
        ty = POLY.replace('ntt', 'coeff')
        module = self.parse(f'!p = {ty}\nmodule {{ func.func @f(%x: !p) {{ return }} }}')
        block = module.body.operations[0].regions[0].blocks[0]
        x = block.arguments[0]
        with self.mlir.ir.Location.unknown(), self.mlir.ir.InsertionPoint(block.operations[0]):
            self.mlir.ir.Operation.create('rns.poly_mul', operands=[x, x], results=[x.type])
        self.rejects(module, GATE_B, 'requires domain ntt')

    def test_gate_b_basis_projection_and_digits(self):
        module = self.parse(f'''!p = {POLY}
          !q = {POLY.replace('[97,17]', '[17]')}
          !k = !rns.evk<ctx=@ctx,keyset=@ks,kind=relin,src="s^2",dst="s",
                        basis=#rns.basis<ids=[97,17]>,active_digits=[3]>
          module {{ func.func @f(%x: !p, %k: !k) {{
            %p = rns.drop_limbs %x {{target_basis=#rns.basis<ids=[17]>}} : (!p) -> !q
            %u:2 = rns.key_switch_inner %x, %k {{active_digit_ids=dense<[3]> : tensor<1xi32>}}
                : (!p,!k) -> (!p,!p)
            return }} }}''')
        self.pipeline(module, GATE_B)
        drop, switch, _ = module.body.operations[0].regions[0].blocks[0].operations
        switch.attributes['active_digit_ids'] = self.mlir.ir.Attribute.parse('dense<[0]> : tensor<1xi32>')
        self.rejects(module, GATE_B, 'active_digit_ids')
        switch.attributes['active_digit_ids'] = self.mlir.ir.Attribute.parse('dense<[3]> : tensor<1xi32>')
        drop.attributes['target_basis'] = self.mlir.ir.Attribute.parse('#rns.basis<ids=[113]>')
        self.rejects(module, GATE_B, 'target_basis')

    def test_gate_b_opaque_requires_module_bool(self):
        ty = '!rns.ct<ctx=@ctx,keyset=@ks,basis=#rns.basis<ids=[17]>,ncomp=2,domain=ntt,scale=1.0:f64>'
        module = self.parse(f'!c = {ty}\nmodule {{ func.func @f(%x: !c) {{ %a = rns.opaque_call %x '
                            f'{{callee="exp", contract_sha256="{"a" * 64}", hefra.research_opaque=true}}'
                            ' : (!c) -> !c\n return } }')
        self.rejects(module, GATE_B, 'authorization')
        for attr in ('false', 'unit', '1:i64', '"true"'):
            module.operation.attributes['hefra.research_opaque'] = self.mlir.ir.Attribute.parse(attr)
            self.rejects(module, GATE_B, 'authorization')
        module.operation.attributes['hefra.research_opaque'] = self.mlir.ir.BoolAttr.get(True)
        self.pipeline(module, GATE_B)

    def chain(self, middle='', args='%a, %x'):
        return self.parse(f'''!p = {POLY}
        module {{ func.func private @pointwise()
          func.func @f(%x: !p) -> !p {{
            %a = rns.poly_neg %x : (!p) -> !p
            %b = rns.poly_sub {args} {middle} : (!p,!p) -> !p
            return %b : !p
          }} }}''')

    def test_fusion_outlines_once(self):
        module = self.chain()
        self.pipeline(module, FUSE)
        text = str(module)
        self.assertEqual(text.count('flow.dispatch'), 1)
        self.assertEqual(text.count('flow.executable @'), 1)
        host = module.body.operations[1].regions[0].blocks[0]
        dispatch, = [op for op in host.operations if op.operation.name == 'flow.dispatch']
        for dims in ('grid', 'block'):
            self.assertEqual(len(dispatch.attributes[dims]), 3)
            self.assertTrue(all(int(v) > 0 for v in dispatch.attributes[dims]))
        for v in list(dispatch.operands)[:6]:
            self.assertGreater(int(v.owner.attributes['value']), 0)
        self.assertEqual(int(dispatch.operands[6].owner.attributes['value']), 0)
        self.assertEqual(len(dispatch.operands), 8)  # one distinct capture
        self.assertEqual(host.operations[-1].operands[0].type, host.arguments[0].type)
        self.assertLess(text.index('flow.executable @'), text.index('rns.poly_neg'))
        reloaded = self.parse(text)
        self.pipeline(reloaded, FUSE)
        self.assertEqual(str(reloaded), text)

    def test_fusion_reuses_kernel_for_ciphertext_components(self):
        module = self.parse(f'''!c = {CT}
          module attributes {{fhe.crypto_context={CONTEXT}}} {{
            func.func @sub(%x: !c, %y: !c) -> !c {{
              %z = fhe.sub %x, %y : (!c,!c) -> !c
              return %z : !c
            }} }}''')
        self.pipeline(module, GATE_A, LOWER, GATE_B, FUSE)
        exe, = [op for op in module.body.operations if op.operation.name == 'flow.executable']
        fn, = [op for op in exe.regions[0].blocks[0].operations if op.operation.name == 'func.func']
        self.assertEqual([op.operation.name for op in fn.regions[0].blocks[0].operations
                          if op.operation.name.startswith('rns.')], ['rns.poly_sub'])
        lo, hi = [op for op in self.body_ops(module) if op.operation.name == 'flow.dispatch']
        self.assertEqual(lo.attributes['callee'], hi.attributes['callee'])
        self.assertEqual(len(lo.operands), 9)  # Seven launch operands and two input polys.
        self.assertEqual(len(hi.operands), 9)
        self.assertNotEqual(list(lo.operands)[7:], list(hi.operands)[7:])

    def test_fusion_boundaries(self):
        for module in (self.chain(args='%a, %a'),  # two uses, not one
                       self.chain('{affinity=#flow.device_affinity<@gpu1, [0]>}')):
            self.pipeline(module, FUSE)
            self.assertNotIn('flow.dispatch', str(module))
        self.rejects(self.chain('{affinity="gpu1"}'), FUSE, 'device_affinity')


if __name__ == '__main__':
    unittest.main()
