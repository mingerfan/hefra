"""Direct native conversion checks for fixed and variable KeySwitch plans."""

import os
import unittest

from test_mlir_passes import CONTEXT, CT, LOWER


# L1 uses EVK rows 0 and 2. P mixes a compact ID record and a bare prime.
CTX = CONTEXT.replace('[[17,97],[113]]', '[[97],[113],[17]]').replace('[193]', '[{id=9,value=193},241]')
ROTATE = 'rotate %x {step=-1:i32}'
PLAN = ('{active_Q=[97,17], ordered_P=[9,241], active_digit_ids=[0,2], '
        'evk_id="ks.rot.13", keyset="ks"}')
MARKER = 'hefra.keyswitch_planned'
WIDTH = 'hefra.digit_width'

# Width 2: [17,113], [257,337], [7]. Only 17 and 7 (modulus 97) are active.
SPARSE = (CTX.replace('[17,97,113]', '[17,113,257,337,{id=7,value=97}]')
          .replace('[97,17],[97,17,113]', '[7,17],[7,17,113,257,337]')
          .replace('[[97],[113],[17]]', '[[17],[113],[257],[337],[7]]'))


def variable(width=2, p=(9,), rows=(0, 2), q=(7, 17), key='ks.rot.13'):
    return (f'{{active_Q={list(q)}, ordered_P={list(p)}, active_digit_ids={list(rows)}, '
            f'evk_id="{key}.p{len(p)}.w{width}", keyset="ks", digit_width={width}}}')


@unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'Requires native MLIR')
class KeySwitchLoweringTest(unittest.TestCase):
    def setUp(self):
        from hefra import mlir

        self.mlir = mlir
        self.enterContext(mlir.create_context())

    def module(self, op=ROTATE, plan=PLAN, marker='true', ctx=CTX):
        source = CT.replace('ncomp=2', 'ncomp=3') if op == 'relin %x' else CT
        ir = self.mlir.ir
        module = ir.Module.parse(f'''!src = {source}
          !dst = {CT}
          module attributes {{fhe.crypto_context={ctx}}} {{ func.func @f(%x: !src) -> !dst {{
            %y = fhe.{op} : (!src) -> !dst
            return %y : !dst }} }}''')
        if marker is not None:
            module.operation.attributes[MARKER] = ir.Attribute.parse(marker)
        if plan is not None:
            switch = module.body.operations[0].regions[0].blocks[0].operations[0]
            switch.attributes['hefra.keyswitch'] = ir.Attribute.parse(plan)
        return module

    def lower(self, module):
        pm = self.mlir.passmanager.PassManager.parse(f'builtin.module({LOWER})')
        pm.enable_verifier(False)
        pm.run(module.operation)
        if MARKER in module.operation.attributes:
            del module.operation.attributes[MARKER]
        self.assertTrue(module.operation.verify())
        return str(module)

    def test_matches_legacy_rns(self):
        for op, key in [(ROTATE, 'ks.rot.13'), ('conjugate %x', 'ks.conj.15'), ('relin %x', 'ks.relin')]:
            with self.subTest(op=op):
                legacy = self.lower(self.module(op, None, None))
                plan = PLAN.replace('ks.rot.13', key)
                self.assertEqual(self.lower(self.module(op, plan)), legacy)
                self.assertEqual(self.lower(self.module(op, plan, None)), legacy)
                with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'missing hefra.keyswitch'):
                    self.lower(self.module(op, None))

    def test_variable_schemes(self):
        for op, key, direction in [(ROTATE, 'ks.rot.13', 's->inv_sigma_s'),
                                   ('conjugate %x', 'ks.conj.15', 's->inv_sigma_s'),
                                   ('relin %x', 'ks.relin', 's^2->s')]:
            with self.subTest(op=op):
                module = self.module(op, variable(key=key), ctx=SPARSE)
                self.assertNotIn('hefra.keyswitch', self.lower(module))
                ops = list(module.body.operations[0].regions[0].blocks[0].operations)
                for view in ops:
                    self.assertEqual(WIDTH in view.attributes, view.operation.name == 'rns.mod_up')
                ups = [v for v in ops if v.operation.name == 'rns.mod_up']
                self.assertEqual([int(u.attributes['digit_idx']) for u in ups], [0, 2])
                for up in ups:
                    self.assertEqual(up.attributes[WIDTH], self.mlir.ir.Attribute.parse('2:i64'))
                    self.assertEqual(self.mlir.inspect_type(up.results[0].type)['basis'], [7, 17, 9])
                ref, = [v for v in ops if v.operation.name == 'rns.evk_ref']
                self.assertEqual(ref.attributes['key_name'].value, key + '.p1.w2')
                self.assertEqual(ref.attributes['dir'].value, direction)
                evk = self.mlir.inspect_type(ref.results[0].type)
                self.assertEqual((evk['basis'], evk['active_digits']), ([7, 17, 9], [0, 2]))

    def test_only_a_changed_scheme_can_specify_width(self):
        # P alone may change, even when the global partition is unchanged.
        self.lower(self.module(plan=variable(width=1, rows=(0, 4)), ctx=SPARSE))
        unchanged = variable(width=1, rows=(0, 4), p=(9, 241))
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'five-field fixed plan'):
            self.lower(self.module(plan=unchanged, ctx=SPARSE))
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, MARKER):
            self.lower(self.module(plan=variable(), marker=None, ctx=SPARSE))

    def test_invalid_variable_plan(self):
        for field, value, replacements in [
            ('digit_width', '2', ('0', '-1', '6', '2:i32', '2:ui64', '2:si64', '2:i128', 'true', '"2"')),
            ('ordered_P', '[9]', ('[]', '[241]', '[193]', '[9:i32]', '[9,9]', '[9,241,193]',
                                  '[{id=9,value=193}]', 'array<i64:9>')),
            ('active_Q', '[7, 17]', ('[]', '[17,7]', '[97,17]', '[7:i32,17]')),
            ('active_digit_ids', '[0, 2]', ('[]', '[0,1]', '[0,4]', '[2,0]', '[0,0]', '[0,2:i32]')),
            ('evk_id', '"ks.rot.13.p1.w2"', ('"ks.rot.13"', '"ks.rot.5.p1.w2"', '"ks.conj.15.p1.w2"',
                                            '"ks.rot.13.p1.w1"', '"ks.rot.13.p2.w2"', '42')),
            ('keyset', '"ks"', ('"other"', '@ks')),
        ]:
            for bad in replacements:
                plan = variable().replace(f'{field}={value}', f'{field}={bad}')
                with self.subTest(plan=plan), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'hefra.keyswitch.' + field):
                    self.lower(self.module(plan=plan, ctx=SPARSE))
        for plan in (variable().replace('}', ', extra=true}'), variable().replace('keyset="ks", ', '')):
            with self.subTest(plan=plan), self.assertRaisesRegex(self.mlir.ir.MLIRError, 'six-field'):
                self.lower(self.module(plan=plan, ctx=SPARSE))

    def test_product_is_local_to_selected_p_and_each_active_row(self):
        # Only the last (short) row fails. ID 7 is not its prime value, and
        # the full P would pass even though its chosen prefix does not.
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'product at row 2'):
            self.lower(self.module(plan=variable(), ctx=SPARSE.replace('id=7,value=97', 'id=7,value=353')))
        # Equality is insufficient. The native catalogue verifier checks shape,
        # not primality, so use a composite modulus to exercise this boundary.
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'product at row 0'):
            self.lower(self.module(plan=variable(q=(97, 17), rows=(0,)), ctx=CTX.replace('value=193', 'value=1649')))
        # The legacy scheme remains legal even though 193 < 17 * 97.
        fixed = PLAN.replace('[9,241]', '[193]').replace('[0,2]', '[0]')
        self.assertEqual(self.lower(self.module(plan=fixed, ctx=CONTEXT)),
                         self.lower(self.module(plan=None, marker=None, ctx=CONTEXT)))

    def test_exact_wide_product(self):
        # These 180-bit products round to the same double; truncation to either
        # 64 or 128 bits reverses their order.
        small = (1152921504409298849, 1152921504409296337, 1152921504409291649)
        large = (1152921504409300433, 1152921504409295441, 1152921504409290977)

        def switch(q, p):
            records = ','.join(f'{{id={i},value={v}}}' for i, v in zip((17, 97, 113), q))
            ctx = (CONTEXT.replace('[17,97,113]', f'[{records}]').replace('[193]', str(list(p)))
                   .replace('[97,17],[97,17,113]', '[97,17,113]'))
            return self.module(plan=variable(width=3, q=(97, 17, 113), p=p, rows=(0,)), ctx=ctx)

        self.lower(switch(small, large))
        with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'product at row 0'):
            self.lower(switch(large, small))

    def test_cse_respects_digit_width(self):
        if 'cse' not in self.mlir.selected_components()['passes']:
            self.skipTest('Requires cse')
        # Row zero means [97], [17] and [17,97] for the same input and B || P.
        narrow = variable(width=1, p=(9, 241), q=(97, 17), rows=(0, 1))
        wide = variable(width=2, p=(9, 241), q=(97, 17), rows=(0,))
        conj = wide.replace('ks.rot.13', 'ks.conj.15')
        module = self.mlir.ir.Module.parse(f'''!c = {CT}
          module attributes {{fhe.crypto_context={CTX}, {MARKER}=true}} {{
            func.func @f(%x: !c) -> (!c,!c,!c,!c) {{
              %a = fhe.rotate %x {{step=-1:i32, hefra.keyswitch={PLAN}}} : (!c) -> !c
              %b = fhe.rotate %x {{step=-1:i32, hefra.keyswitch={narrow}}} : (!c) -> !c
              %c = fhe.rotate %x {{step=-1:i32, hefra.keyswitch={wide}}} : (!c) -> !c
              %d = fhe.conjugate %x {{hefra.keyswitch={conj}}} : (!c) -> !c
              return %a, %b, %c, %d : !c,!c,!c,!c }} }}''')
        self.lower(module)
        self.mlir.passmanager.PassManager.parse('builtin.module(cse)').run(module.operation)
        self.assertTrue(module.operation.verify())
        block = module.body.operations[0].regions[0].blocks[0]
        ups = [v for v in block.operations if v.operation.name == 'rns.mod_up']
        self.assertEqual(len({u.operands[0] for u in ups}), 1)
        self.assertCountEqual([(int(u.attributes[WIDTH]) if WIDTH in u.attributes else None,
                                int(u.attributes['digit_idx'])) for u in ups],
                              [(None, 0), (None, 2), (1, 0), (1, 1), (2, 0)])

    def test_identity_rotation_has_no_plan(self):
        for step in (0, 4, -8):
            op = f'rotate %x {{step={step}:i32}}'
            with self.subTest(step=step):
                self.assertNotIn('rns.evk_ref', self.lower(self.module(op, None)))
                for marker in ('true', None):
                    with self.assertRaisesRegex(self.mlir.ir.MLIRError, 'identity rotation'):
                        self.lower(self.module(op, marker=marker))

    def test_invalid_marker(self):
        for marker in ('false', '1:i64', '"true"'):
            with self.subTest(marker=marker), self.assertRaisesRegex(self.mlir.ir.MLIRError, MARKER):
                self.lower(self.module(marker=marker))

    def test_invalid_plan_even_without_marker(self):
        invalid = ['true', PLAN.replace(', keyset="ks"', ''), PLAN.replace('}', ', extra=true}'),
                   PLAN.replace('keyset=', 'other=')]
        for field, replacements in [
            ('[97,17]', ('[17,97]', '[97:i32,17]', '[97,"17"]', 'array<i64:97,17>')),
            ('[9,241]', ('[241,9]', '[193,241]', '[9]', '[{id=9,value=193},241]')),
            ('[0,2]', ('[0,1]', '[2,0]', '[0,0]', '[-1,2]', '[0,4294967298]', '[0,2:i32]')),
            ('"ks.rot.13"', ('"ks.rot.-1"', '"ks.rot.5"', '"ks.conj.13"', '"other.rot.13"', '42')),
            ('"ks"', ('"@ks"', '"other"', '@ks')),
        ]:
            invalid.extend(PLAN.replace(field, bad) for bad in replacements)
        for plan in invalid:
            for marker in ('true', None):
                with self.subTest(plan=plan, marker=marker), self.assertRaisesRegex(
                    self.mlir.ir.MLIRError, 'hefra.keyswitch'
                ):
                    self.lower(self.module(plan=plan, marker=marker))
