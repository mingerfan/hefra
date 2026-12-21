"""Native, planned switches between two distinct ciphertext keysets."""

import os
import unittest

from test_keyswitch_lowering import CTX, MARKER, SPARSE, WIDTH
from test_mlir_passes import CONTEXT, CT, GATE_A, GATE_B, LOWER


OUT = CT.replace('@ks', '@other')
FIXED = ('{active_Q=[97,17], ordered_P=[9,241], active_digit_ids=[0,2], '
         'evk_id="ks.cross.other", keyset="ks", destination_keyset="other"}')
VARIABLE = ('{active_Q=[7,17], ordered_P=[9], active_digit_ids=[0,2], digit_width=2, '
            'evk_id="other.cross.ks.p1.w2", keyset="other", destination_keyset="ks"}')


@unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'Requires native MLIR')
class CrossLoweringTest(unittest.TestCase):
    def setUp(self):
        from hefra import mlir

        self.mlir = mlir
        self.enterContext(mlir.create_context())

    def module(self, plan=FIXED, *, marker='true', src=CT, dst=OUT, destination='@other', ctx=CTX):
        marker_attr = '' if marker is None else f', {MARKER}={marker}'
        attrs = [] if destination is None else [f'destination={destination}']
        if plan is not None:
            attrs.append(f'hefra.keyswitch={plan}')
        return self.mlir.ir.Module.parse(f'''!a = {src}
          !b = {dst}
          module attributes {{fhe.crypto_context={ctx}{marker_attr}}} {{
            func.func @f(%x: !a) -> !b {{
              %y = "fhe.key_switch"(%x) {{{', '.join(attrs)}}} : (!a) -> !b
              return %y : !b }} }}''')

    def reverse(self, plan=VARIABLE, **kwargs):
        return self.module(plan, src=OUT, dst=CT, destination='@ks', ctx=SPARSE, **kwargs)

    def run_passes(self, module, *passes):
        pm = self.mlir.passmanager.PassManager.parse(f"builtin.module({','.join(passes)})")
        pm.enable_verifier(False)
        pm.run(module.operation)
        self.assertTrue(module.operation.verify())

    def test_evk_and_component_dataflow(self):
        for module, src, dst, basis, width in [
            (self.module(), 'ks', 'other', [97, 17, 9, 241], None),
            (self.reverse(), 'other', 'ks', [7, 17, 9], 2),
        ]:
            with self.subTest(src=src):
                self.run_passes(module, GATE_A, LOWER)
                del module.operation.attributes[MARKER]
                self.assertNotIn('hefra.keyswitch', str(module))
                module = self.mlir.ir.Module.parse(str(module))
                self.run_passes(module, GATE_B)
                ops = list(module.body.operations[0].regions[0].blocks[0].operations)

                def named(name):
                    return [v for v in ops if v.operation.name == 'rns.' + name]

                unpack, = named('ct_unpack')
                ref, = named('evk_ref')
                inner, = named('key_switch_inner')
                add, = named('poly_add')
                pack, = named('ct_pack')
                self.assertFalse(named('automorphism'))
                self.assertEqual(self.mlir.inspect_type(unpack.operands[0].type)['keyset'], src)
                self.assertEqual(self.mlir.inspect_type(pack.results[0].type)['keyset'], dst)
                self.assertEqual(self.mlir.inspect_type(ref.results[0].type),
                                 dict(kind='rns.evk', ctx='ctx', keyset=src, evk_kind='cross',
                                      src=src, dst=dst, basis=basis, active_digits=[0, 2], galois_elt=None))
                key = f'{src}.cross.{dst}' + ('.p1.w2' if width else '')
                self.assertEqual(ref.attributes['key_name'].value, key)
                self.assertEqual(ref.attributes['dir'].value, f'{src}->{dst}')
                self.assertNotIn('galois_elt', ref.attributes)
                self.assertEqual(inner.operands[-1], ref.results[0])
                self.assertEqual([int(up.attributes['digit_idx']) for up in named('mod_up')], [0, 2])
                for op in ops:
                    self.assertEqual(WIDTH in op.attributes, bool(width) and op.operation.name == 'rns.mod_up')
                for i, up in enumerate(named('mod_up')):
                    if width:
                        self.assertEqual(up.attributes[WIDTH], self.mlir.ir.Attribute.parse('2:i64'))
                    self.assertEqual(up.operands[0].owner.operation.name, 'rns.intt')
                    self.assertEqual(up.operands[0].owner.operands[0], unpack.results[1])
                    self.assertEqual(inner.operands[i].owner.operation.name, 'rns.ntt')
                    self.assertEqual(inner.operands[i].owner.operands[0], up.results[0])
                self.assertEqual(add.operands[0], unpack.results[0])
                self.assertEqual(pack.operands[0], add.results[0])
                for i, v in enumerate((add.operands[1], pack.operands[1])):
                    for name in ('rns.ntt', 'rns.mod_down', 'rns.intt'):
                        self.assertEqual(v.owner.operation.name, name)
                        v = v.owner.operands[0]
                    self.assertEqual(v, inner.results[i])

    def test_ports_and_destination(self):
        for kwargs in [dict(destination=None), dict(destination='"other"'), dict(destination='@a::@other'),
                       dict(destination='@ks'), dict(dst=CT, destination='@ks'), dict(dst=CT),
                       dict(src=OUT), dict(src=CT.replace('ncomp=2', 'ncomp=3')),
                       dict(dst=OUT.replace('ncomp=2', 'ncomp=3')), dict(dst=OUT.replace('@ctx', '@other_ctx')),
                       dict(dst=OUT.replace('level=1', 'level=0')), dict(src=CT.replace('level=1, ', '')),
                       dict(dst=OUT.replace('1.0', '0x3ff0000000000001')),
                       dict(dst=OUT.replace(', scale=1.0:f64', ''))]:
            with self.subTest(**kwargs), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'destination|key_switch'):
                self.module(**kwargs)
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'legalize'):
            self.run_passes(self.module(src=CT.replace('level=1', 'level=3'),
                                        dst=OUT.replace('level=1', 'level=3')), LOWER)

    def test_gate_a_requires_planned_cross_key_site(self):
        for make in (self.module, self.reverse):
            for marker in (None, 'false', '1:i64'):
                with self.subTest(marker=marker), self.assertRaisesRegex(self.mlir.ir.MLIRError, MARKER):
                    self.run_passes(make(marker=marker), GATE_A)
            for plan in (None, 'true', '{}'):
                with self.subTest(plan=plan), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'hefra.keyswitch'):
                    self.run_passes(make(plan), GATE_A)

    def test_no_legacy_path(self):
        for make in (self.module, self.reverse):
            for marker in (None, 'false', '1:i64'):
                with self.subTest(marker=marker), self.assertRaisesRegex(self.mlir.ir.MLIRError, MARKER):
                    self.run_passes(make(marker=marker), LOWER)
            with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'missing hefra.keyswitch'):
                self.run_passes(make(None), LOWER)

    def test_exact_plan(self):
        for plan in ('true', FIXED.replace('}', ', galois_elt=5}'), FIXED.replace('keyset="ks", ', ''),
                     FIXED.replace('destination_keyset', 'destination'), FIXED.replace('"other"', '@other'),
                     FIXED.replace('"ks"', '"other"'), FIXED.replace('"other"', '"ks"'),
                     FIXED.replace('ks.cross.other', 'other.cross.ks'), FIXED.replace('[97,17]', '[17,97]'),
                     FIXED.replace('[9,241]', '[9]'), FIXED.replace('[0,2]', '[0,1]')):
            with self.subTest(plan=plan), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'hefra.keyswitch'):
                self.run_passes(self.module(plan), LOWER)
        for plan in (VARIABLE.replace('}', ', extra=0}'), VARIABLE.replace('digit_width=2, ', ''),
                     VARIABLE.replace('digit_width=2', 'digit_width=2:i32'), VARIABLE.replace('[9]', '[241]'),
                     VARIABLE.replace('.p1.w2', '.p2.w2'), VARIABLE.replace('.p1.w2', ''),
                     VARIABLE.replace('"other"', '"ks"'), VARIABLE.replace('"ks"', '"other"')):
            with self.subTest(plan=plan), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'hefra.keyswitch'):
                self.run_passes(self.reverse(plan), LOWER)
        unchanged = (VARIABLE.replace('width=2', 'width=1').replace('[9]', '[9,241]')
                     .replace('[0,2]', '[0,4]').replace('.p1.w2', '.p2.w1'))
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'six-field fixed plan'):
            self.run_passes(self.reverse(unchanged), LOWER)

    def test_strict_product_even_for_fixed(self):
        # The native shape verifier admits composite catalogue values. ID 9 is
        # not its value; 1649 == 17 * 97 must be rejected, not rounded up.
        plan = FIXED.replace('[9,241]', '[9]').replace('[0,2]', '[0]')
        for modulus in (193, 1649, 1697):
            ctx = CONTEXT.replace('[193]', f'[{{id=9,value={modulus}}}]')
            with self.subTest(modulus=modulus):
                if modulus > 1649:
                    self.run_passes(self.module(plan, ctx=ctx), LOWER)
                else:
                    with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'product at row 0'):
                        self.run_passes(self.module(plan, ctx=ctx), LOWER)

    def test_product_uses_selected_p_and_partition(self):
        # Combine both working primes in one digit. The full P passes but
        # the shorter prefix fails, despite being sufficient for fixed rows.
        plan = (FIXED.replace('[0,2]', '[0]').replace('ks.cross.other', 'ks.cross.other.p2.w2')
                .replace('}', ', digit_width=2}'))
        self.run_passes(self.module(plan), LOWER)
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'product at row 0'):
            self.run_passes(self.module(plan.replace('[9,241]', '[9]').replace('.p2.', '.p1.')), LOWER)

    def test_rns_direction(self):
        ty = ('!rns.evk<ctx=@ctx,keyset=@ks,kind=cross,src="ks",dst="other",'
              'basis=#rns.basis<ids=[97,17,9]>,active_digits=[0,2]>')
        for old, new in [('keyset=@ks', 'keyset=@other'), ('src="ks"', 'src="other"'), ('src="ks"', 'src="s"'),
                         ('dst="other"', 'dst="ks"'), ('dst="other"', 'dst=""'),
                         ('kind=cross', 'kind=cross,galois_elt=5')]:
            with self.subTest(change=new), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'cross requires'):
                self.mlir.ir.Type.parse(ty.replace(old, new))
        for attr, value in [('dir', '"other->ks"'), ('dir', '"s->inv_sigma_s"'),
                            ('kind', '"relin"'), ('galois_elt', '5')]:
            module = self.module()
            self.run_passes(module, LOWER)
            ops = module.body.operations[0].regions[0].blocks[0].operations
            ref, = [op for op in ops if op.operation.name == 'rns.evk_ref']
            ref.attributes[attr] = self.mlir.ir.Attribute.parse(value)
            with self.subTest(attr=attr, value=value), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'evk_ref'):
                self.run_passes(module, GATE_B)
