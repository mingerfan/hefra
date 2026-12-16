"""Direct native conversion checks for the temporary fixed-scheme plan."""

import os
import unittest

from test_mlir_passes import CONTEXT, CT, LOWER


# L1 uses EVK rows 0 and 2. P mixes a compact ID record and a bare prime.
CTX = CONTEXT.replace('[[17,97],[113]]', '[[97],[113],[17]]').replace('[193]', '[{id=9,value=193},241]')
ROTATE = 'rotate %x {step=-1:i32}'
PLAN = ('{active_Q=[97,17], ordered_P=[9,241], active_digit_ids=[0,2], '
        'evk_id="ks.rot.13", keyset="ks"}')
MARKER = 'hefra.keyswitch_planned'


@unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'Requires native MLIR')
class KeySwitchLoweringTest(unittest.TestCase):
    def setUp(self):
        from hefra import mlir

        self.mlir = mlir
        self.enterContext(mlir.create_context())

    def module(self, op=ROTATE, plan=PLAN, marker='true'):
        source = CT.replace('ncomp=2', 'ncomp=3') if op == 'relin %x' else CT
        ir = self.mlir.ir
        module = ir.Module.parse(f'''!src = {source}
          !dst = {CT}
          module attributes {{fhe.crypto_context={CTX}}} {{ func.func @f(%x: !src) -> !dst {{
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
