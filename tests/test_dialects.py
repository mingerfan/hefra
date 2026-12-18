"""Native ODS integration: HEFRA_TEST_NATIVE=1 python -m unittest discover -s tests -p test_dialects.py"""

from importlib import import_module
import os
import unittest


def ct(scale="1.0", *, ncomp=2, level=1):
    fields = ["ctx=@ctx", "keyset=@ks"]
    if level is not None:
        fields.append(f"level={level}")
    fields.append(f"ncomp={ncomp}")
    if scale is not None:
        fields.append(f"scale={scale} : f64")
    return f"!fhe.ct<{', '.join(fields)}>"


def basis(ids):
    return f"#rns.basis<ids=[{ids}]>"


def poly(domain, ids="0, 1"):
    return f"!rns.poly<ctx=@ctx, basis={basis(ids)}, domain={domain}>"


def input_value(name, ty):
    # No dependency on an optional upstream dialect (including func).
    return f' %{name} = "builtin.unrealized_conversion_cast"() : () -> {ty}\n'


@unittest.skipUnless(os.environ.get("HEFRA_TEST_NATIVE") == "1", "Requires the native profile")
class DialectTest(unittest.TestCase):
    def setUp(self):
        from hefra import mlir

        self.ir = mlir.ir
        self.context = self.enterContext(mlir.create_context())
        self.assertFalse(self.context.allow_unregistered_dialects)

    def round_trip(self, text):
        module = self.ir.Module.parse(text)
        self.assertTrue(module.operation.verify())
        printed = str(module)
        self.assertEqual(str(self.ir.Module.parse(printed)), printed)
        return module

    def reject(self, text, diagnostic):
        with self.assertRaisesRegex(self.ir.MLIRError, diagnostic):
            self.ir.Module.parse(text)

    def test_generated_op_views(self):
        # Check generated OpView registration, not just importability of a .py file.
        digest = "0" * 64
        examples = {
            "fhe": ("ConstRawOp", f'fhe.const_raw {{raw_id="w", sha256="{digest}", '
                                   'shape=array<i64:2>} : tensor<2xf64>'),
            "rns": ("PtRefOp", f'rns.pt_ref {{pt_id="w", sha256="{digest}", byte_len=16:i64}} '
                               f': () -> !rns.pt<ctx=@ctx, basis={basis("0")}, domain=ntt, scale=1.0:f64>'),
            "flow": ("ParamRefOp", 'flow.param_ref {scope="raw", key="w", spans=[[2,4,0],[8,4,4]]} '
                                  ': tensor<8xi8>'),
            "stream": ("TimepointImmediateOp", "stream.timepoint_immediate"),
            "hal": ("FenceCreateOp", "hal.fence_create : () -> !hal.fence"),
            "vm": ("ModuleOp", "vm.module @m { vm.func @id(%r: !vm.ref<2>) -> !vm.ref<2> {"
                               " vm.return %r : !vm.ref<2> } vm.export @id }"),
        }
        for dialect, (name, source) in examples.items():
            with self.subTest(dialect=dialect):
                wrapper = import_module(f"hefra._mlir.dialects.{dialect}")
                module = self.round_trip(f"module {{ {source} }}")
                self.assertIsInstance(module.body.operations[0], getattr(wrapper, name))

    def test_generated_builder(self):
        from hefra._mlir.dialects import fhe

        module = self.ir.Module.parse("module {" + input_value("x", ct()) + "}")
        x = module.body.operations[0].results[0]
        with self.ir.Location.unknown(), self.ir.InsertionPoint(module.body):
            total = fhe.AddOp(x.type, x, x)
        self.assertEqual(total.result.type, x.type)
        self.assertTrue(module.operation.verify())
        self.round_trip(str(module))

    def test_fhe_region_and_component_transitions(self):
        text = f"""
        !c = {ct()}
        !p = {ct(ncomp=3)}
        #contract = #fhe.region_contract<depth_cost=1, scale_mode="preserve">
        module {{
          {input_value('x', '!c')}
          %v = fhe.region(%x) attributes {{contract=#contract}} {{
          ^entry(%a: !c):
            %p = fhe.square %a : (!c) -> !p
            %s = fhe.add %p, %a : (!p, !c) -> !p
            %r = fhe.relin %s : (!p) -> !c
            fhe.yield %r : !c
          }} : (!c) -> !c
        }}"""
        self.round_trip(text)
        self.reject(text.replace("fhe.square %a", "fhe.square %x"), "region isolation")
        self.reject(text.replace("fhe.square %a : (!c) -> !p", "fhe.mul %a, %a : (!c, !c) -> !c")
                        .replace("%p, %a : (!p, !c)", "%p, %a : (!c, !c)"), "component")

    def test_non_nested_context(self):
        text = """#ctx = #fhe.crypto_context<{
          scheme="CKKS", ring={N=8, polynomial="X^N+1"},
          working_prime_universe=[17,97,113], ordered_P=[193],
          basis_at_level=[[17],[97,113],[17,97,113]], digit_partition=[[17,97],[113]],
          ntt_convention="bit-reversed", arith_convention="canonical", slot_map="pow5",
          rotation_order="switch-first", encoder_convention="RN64-v1", ks_gadget="hybrid-crt-idempotent",
          security_profile="test-only", default_input_bound=1}>
        module attributes {fhe.crypto_context=#ctx} {"""
        text += input_value("x", ct(level=2)) + (
            f"%v = fhe.mod_drop %x {{target_level=0:i32}} : ({ct(level=2)}) -> {ct(level=0)} }}")
        from hefra.mlir import inspect_attr

        mod = self.round_trip(text)
        self.assertEqual(inspect_attr(mod.operation.attributes['fhe.crypto_context']), {
            'kind': 'fhe.crypto_context', 'spec': {
                'scheme': 'CKKS', 'ring': {'N': 8, 'polynomial': 'X^N+1'},
                'working_prime_universe': [17, 97, 113], 'ordered_P': [193],
                'basis_at_level': [[17], [97, 113], [17, 97, 113]], 'digit_partition': [[17, 97], [113]],
                'ntt_convention': 'bit-reversed', 'arith_convention': 'canonical', 'slot_map': 'pow5',
                'rotation_order': 'switch-first', 'encoder_convention': 'RN64-v1',
                'ks_gadget': 'hybrid-crt-idempotent', 'security_profile': 'test-only', 'default_input_bound': 1}})
        self.reject(text.replace(ct(level=2), ct(level=1)), "proper subset")
        self.reject(text.replace("[[17,97],[113]]", "[[17,97],[17,113]]"), "disjoint")

    def test_reinterpret_scale(self):
        new = "0x3FF0000000000001"
        text = ("module {" + input_value("x", ct()) +
                f"%v = fhe.reinterpret_scale %x {{target_scale={new}:f64}} : ({ct()}) -> {ct(new)} }}")
        self.round_trip(text)
        self.reject(text.replace(f"target_scale={new}", "target_scale=0.0"), "target_scale")
        self.reject(text.replace(ct(new), ct(new, level=0)), "preserve")

    def test_fhe_scale_rejections(self):
        for value in ("0.0", "-0.0", "-1.0", "0x7FF8000000000000", "0x7FF0000000000000"):
            with self.subTest(scale=value):
                self.reject("module {" + input_value("x", ct(value)) + "}", "positive finite f64")
        a, b = ct(), ct("0x3FF0000000000001")  # nextafter(1.0, +inf)
        for op in ("add", "sub"):
            self.reject("module {" + input_value("a", a) + input_value("b", b)
                        + f"%s = fhe.{op} %a, %b : ({a}, {b}) -> {a} }}", "scale bits")
        for ty, diagnostic in ((ct(level=-1), "nonnegative"), (ct(ncomp=1), "2 or 3"),
                               (ct().replace(": f64", ": f32"), "positive finite f64")):
            self.reject("module {" + input_value("a", ty) + "}", diagnostic)

    def test_partial_planning(self):
        from hefra.mlir import inspect_type

        for name in ('ct', 'pt'):
            for level in (None, 0):  # 0 is a concrete level, not the sentinel.
                for scale in (None, '1.0'):
                    fields = ['ctx=@ctx'] + (['keyset=@ks', 'ncomp=2'] if name == 'ct' else [])
                    if level is not None:
                        fields.append('level=0')
                    if scale:
                        fields.append('scale=1.0:f64')
                    ty = self.ir.Type.parse(f"!fhe.{name}<{', '.join(fields)}>")
                    with self.subTest(ty=ty):
                        self.assertEqual('level =' in str(ty), level is not None)
                        self.assertEqual('scale =' in str(ty), scale is not None)
                        self.assertEqual(ty, self.ir.Type.parse(str(ty)))
                        expected = dict(kind=f'fhe.{name}', ctx='ctx', level=level,
                                        scale=1.0 if scale else None, scale_bits=0x3ff0000000000000 if scale else None)
                        if name == 'ct':
                            expected.update(keyset='ks', ncomp=2)
                        self.assertEqual(inspect_type(ty), expected)
        for ty, diag in [('!fhe.pt<ctx=@ctx, level=-1>', 'nonnegative'),
                         ('!fhe.pt<ctx=@ctx, scale=1.0:f32>', 'positive finite f64'),
                         (ct(None, level=None, ncomp=4), '2 or 3')]:
            self.reject('module {' + input_value('a', ty) + '}', diag)

    def test_unplanned_op_verification(self):
        a, b = ct(None, level=None), ct(None, level=None, ncomp=3)

        def unary(op, x, result):
            return 'module {' + input_value('x', x) + f'%r = fhe.{op} %x : ({x}) -> {result} }}'

        self.round_trip(unary('square', a, b))
        self.round_trip(unary('relin', b, ct()))
        self.round_trip(unary('neg', ct(), a))
        for op, x, result in [('square', a, a), ('relin', a, a), ('conjugate', b, b),
                              ('neg', a, a.replace('@ks', '@other')), ('neg', a, a.replace('@ctx', '@other'))]:
            self.reject(unary(op, x, result), 'error:')
        for op in ('add', 'sub'):
            self.reject('module {' + input_value('x', a) + input_value('y', b)
                        + f'%r = fhe.{op} %x,%y : ({a},{b}) -> {a} }}', 'component')
        self.reject(unary('neg', ct(None), ct(None, level=0)), 'unchanged')
        self.reject(unary('square', ct('2.0', level=None), ct('0x4010000000000001', level=None, ncomp=3)),
                    'scale product')  # One ULP from 4, even with all levels unknown.

    def test_inspect_rns_types_and_attrs(self):
        from hefra.mlir import inspect_attr, inspect_type

        ids = [4294967311, 17]
        b = basis('4294967311, 17')
        p = dict(ctx='ctx', basis=ids, domain='ntt')
        scale = dict(scale=float.fromhex('0x1.0000000000001p+0'), scale_bits=0x3ff0000000000001)
        suffix = f'basis={b},domain=ntt,scale=0x3ff0000000000001:f64>'
        for source, expected in [
            (poly('ntt', '4294967311, 17'), dict(kind='rns.poly', **p)),
            ('!rns.pt<ctx=@ctx,' + suffix, dict(kind='rns.pt', **p, **scale)),
            ('!rns.ct<ctx=@ctx,keyset=@ks,ncomp=3,' + suffix, dict(kind='rns.ct', keyset='ks', ncomp=3, **p, **scale)),
            (f'!rns.evk<ctx=@ctx,keyset=@k,kind=rot,galois_elt=5,src="s",dst="inv_sigma_s",basis={b},active_digits=[3]>',
             dict(kind='rns.evk', ctx='ctx', keyset='k', evk_kind='rot', galois_elt=5,
                  src='s', dst='inv_sigma_s', basis=ids, active_digits=[3])),
            ('!stream.resource<slot>', dict(kind='stream.resource', resource_kind='slot')),
            ('!vm.ref<2>', dict(kind='vm.ref', type_id=2)), ('i64', None),
        ]:
            with self.subTest(source=source):
                self.assertEqual(inspect_type(self.ir.Type.parse(source)), expected)
        self.assertEqual(inspect_attr(self.ir.Attribute.parse(b)), dict(kind='rns.basis', ids=ids))
        self.assertEqual(inspect_attr(self.ir.Attribute.parse('#flow.device_affinity<@gpu0,[1,2]>')),
                         dict(kind='flow.device_affinity', device='gpu0', queues=[1, 2]))
        self.assertIsNone(inspect_attr(self.ir.Attribute.parse('"unsupported"')))

    def test_rns_arithmetic(self):
        # Non-prefix order and IDs wider than i32 survive the printer.
        n = poly("ntt", "4294967311, 3")
        c = poly("coeff", "4294967311, 3")
        s = poly("coeff", "4294967311")
        self.round_trip("module {" + input_value("x", n) + f"""
          %a = rns.poly_mul %x, %x : ({n}, {n}) -> {n}
          %b = rns.intt %a : ({n}) -> {c}
          %c = rns.rescale_last %b : ({c}) -> {s}
        }}""")
        self.reject("module {" + input_value("x", c) +
                    f"%a = rns.poly_mul %x,%x : ({c},{c}) -> {c} }}", "requires domain ntt")
        self.reject("module {" + input_value("x", n) +
                    f"%a = rns.rescale_last %x : ({n}) -> {s} }}", "coefficient-domain")
        self.reject("module {" + input_value("x", c) +
                    f"%a = rns.drop_limbs %x {{target_basis={basis('5')}}} : ({c}) -> {poly('coeff', '5')} }}",
                    "non-source prime ID")

    def test_centered_working_basis_lift(self):
        def lift(src, dst):
            return ('module {' + input_value('x', src) +
                    f'%y = rns.mod_raise %x : ({src}) -> {dst} }}')

        bottom, top = poly('coeff', '7, 3'), poly('coeff', '7, 3, 5, 2')
        self.round_trip(lift(bottom, top))
        for dst in (bottom, poly('coeff', '7'), poly('coeff', '3, 7, 5')):
            self.reject(lift(bottom, dst), 'strictly extend')
        for src, dst in ((bottom.replace('coeff', 'ntt'), top), (bottom, top.replace('coeff', 'ntt')),
                         (bottom, top.replace('@ctx', '@other'))):
            self.reject(lift(src, dst), 'coefficient-domain.*same context')

    def test_rns_type_schema(self):
        c = poly("coeff")
        for ty in (c[:-1] + ", width=u32>", c[:-1] + ", u64>", c.replace(", domain=coeff", ""),
                   poly("other"), poly("ntt", ""), poly("ntt", "1, 1")):
            with self.subTest(ty=ty):
                self.reject("module {" + input_value("x", ty) + "}", "error:")

    def test_key_switch_digit_identity(self):
        n = poly("ntt", "0, 1, 2")
        key = (f'!rns.evk<ctx=@ctx, keyset=@ks, kind=relin, src="s^2", dst="s", '
               f'basis={basis("0, 1, 2")}, active_digits=[0, 3]>')
        text = ("module {" + input_value("x", n) + input_value("key", key) +
                f"%u:2 = rns.key_switch_inner %x,%x,%key {{active_digit_ids=dense<[0,3]> : tensor<2xi32>}}"
                f" : ({n},{n},{key}) -> ({n},{n}) }}")
        self.round_trip(text)
        self.reject(text.replace("[0,3]", "[0,0]"), "active_digit_ids")
        self.reject(text.replace("%x,%x,%key", "%x,%key").replace(f"({n},{n},{key})", f"({n},{key})"),
                    "one digit operand")

    def test_flow_dispatch(self):
        text = ("module {" + input_value("g", "index") + """
          %r = flow.extern_kernel @encode grid[%g,%g,%g] block[%g,%g,%g] smem(%g) ()
              {affinity=#flow.device_affinity<@gpu0, [0]>, manifest_ref="encode.json"} : () -> tensor<2xi32>
          %v = flow.tensor_transfer %r {src_affinity=#flow.device_affinity<@gpu0, [0]>,
              dst_affinity=#flow.device_affinity<@gpu1, [1]>, route="p2p"} : tensor<2xi32>
        }""")
        self.round_trip(text)
        self.reject(text.replace("block[%g,%g,%g]", "block[%g,%g]"), "error:")
        self.reject(text.replace('route="p2p"', 'route="auto"'), "route must")
        self.reject(text.replace("@gpu1", "@gpu0"), "distinct")
        self.reject(text.replace("@gpu0", "@gpu2", 1), "src_affinity")
        # The transfer's destination owns the result; queue numbers may differ.
        chain = text[:-1] + """
          %back = flow.tensor_transfer %v {src_affinity=#flow.device_affinity<@gpu1, [2]>,
              dst_affinity=#flow.device_affinity<@gpu0, [0]>, route="host_staged"} : tensor<2xi32>
        }"""
        self.round_trip(chain)
        self.reject(chain.replace("@gpu1, [2]", "@gpu2, [2]"), "src_affinity")

    def test_resource_transfer(self):
        text = """!r = !stream.resource<transient>
        #a = #flow.device_affinity<@gpu0, [0]>
        #b = #flow.device_affinity<@gpu1, [0]>
        #c = #flow.device_affinity<@gpu2, [0]>
        module {
          %x = stream.resource_alloc {owner_device=@gpu0, alloc_id=0:i64,
              checked_abs_offset=0:i64, length=32:i64} : !r
          %y = stream.resource_alloc {owner_device=@gpu1, alloc_id=0:i64,
              checked_abs_offset=0:i64, length=64:i64} : !r
          %src = stream.resource_subview %x {owner_device=@gpu0, alloc_id=0:i64,
              checked_abs_offset=8:i64, length=16:i64} : !r
          %dst = stream.resource_subview %y {owner_device=@gpu1, alloc_id=0:i64,
              checked_abs_offset=32:i64, length=16:i64} : !r
          %w = stream.timepoint_immediate
          %s = stream.resource_transfer(%src, %dst, %w) {
              src_affinity=#a, dst_affinity=#b, route="p2p"} : !r, !r
          stream.timepoint_await %s
        }"""
        self.round_trip(text)  # Allocation IDs are local to the owner.
        self.round_trip(text.replace('"p2p"', '"host_staged"'))
        for old, new, diagnostic in (
                ('"p2p"', '"auto"', 'route must'),
                ('dst_affinity=#b', 'dst_affinity=#a', 'distinct'),
                ('src_affinity=#a', 'src_affinity=#c', 'src_affinity'),
                ('dst_affinity=#b', 'dst_affinity=#c', 'dst_affinity'),
                ('%src, %dst', '%src, %src', 'distinct'),
                ('owner_device=@gpu1', 'owner_device=@gpu0', 'distinct'),
                ('%src, %dst', '%src, %y', 'equal byte lengths'),
                ('%src, %dst', '%x, %dst', 'equal byte lengths'),
                ('length=16', 'length=0', 'nonempty')):
            with self.subTest(old=old, new=new):
                self.reject(text.replace(old, new), diagnostic)

    def test_cmd_copy_is_local(self):
        text = """!r = !stream.resource<transient>
        module {
          %x = stream.resource_alloc {owner_device=@gpu0, alloc_id=0:i64,
              checked_abs_offset=0:i64, length=32:i64} : !r
          %y = stream.resource_alloc {owner_device=@gpu0, alloc_id=1:i64,
              checked_abs_offset=0:i64, length=64:i64} : !r
          %w = stream.timepoint_immediate
          %s = stream.cmd_execute on(#flow.device_affinity<@gpu0, [1]>) await(%w) with(%x, %y : !r, !r) {
          ^entry(%a: !r, %b: !r):
            stream.cmd_copy %a, %b {src_offset=8:i64, dst_offset=32:i64, length=16:i64} : !r, !r
          }
        }"""
        self.round_trip(text)
        self.reject(text.replace("@gpu0, alloc_id=1", "@gpu1, alloc_id=1"), "local")
        self.reject(text.replace("@gpu0, [1]", "@gpu1, [1]"), "local")
        self.reject(text.replace("src_offset=8", "src_offset=24"), "exceeds resource length")

    def test_resource_prefetch(self):
        text = """module {
          %slot = stream.resource_alloc {owner_device=@d, alloc_id=1:i64,
              checked_abs_offset=0:i64, length=32:i64} : !stream.resource<slot>
          %t = stream.timepoint_immediate
          %r = stream.param_load(%slot, %t) {scope="evk", key="k", spans=[[8,8,0],[24,8,8]],
              copy_affinity=#flow.device_affinity<@d, [1]>} : !stream.resource<slot>
          stream.timepoint_await %r
        }"""
        self.round_trip(text)
        self.reject(text.replace("resource<slot>", "resource<external>"), "slot resource")
        self.reject(text.replace("[24,8,8]", "[24,8,4]"), "overlap")

    def test_vm_import_uses_host_slots(self):
        text = """module { vm.module @plan {
          vm.import @hal.alloc : (i64) -> !vm.ref<2>
          vm.func @allocate(%n: i64) -> !vm.ref<2> {
            %b = vm.call_import @hal.alloc(%n) : (i64) -> !vm.ref<2>
            vm.return %b : !vm.ref<2>
          }
        }}"""
        self.round_trip(text)
        self.reject(text.replace("vm.call_import", "vm.call"), "vm.func")
        self.reject(text.replace("i64", "i32"), "slot|i64")

    def test_transfer_arguments(self):
        from hefra._native.loader import selected_components

        if "func" not in selected_components()["dialects"]:
            self.skipTest("Requires func")
        text = """!r = !stream.resource<transient>
        module { func.func @transfer(%a: !r, %b: !r, %src: !hal.buffer, %dst: !hal.buffer) {
          %t = stream.timepoint_immediate
          %u = stream.resource_transfer(%a, %b, %t) {src_affinity=#flow.device_affinity<@gpu0,[0]>,
              dst_affinity=#flow.device_affinity<@gpu1,[0]>, route="p2p"} : !r, !r
          %w = hal.fence_create : () -> !hal.fence
          %s = hal.device_queue_transfer %src, %dst, %w {route="host_staged", transfer_id=0:i64} :
              (!hal.buffer, !hal.buffer, !hal.fence) -> !hal.fence
          return
        }}"""
        self.round_trip(text)  # Two unknown owners do not imply the same device.
        self.reject(text.replace("%a, %b", "%a, %a"), "distinct")
        self.reject(text.replace("%src, %dst", "%src, %src"), "distinct")
        # A subview of an unplaced argument still shares its owner's device.
        alias = text.replace("%t = stream.timepoint_immediate", """
          %view = stream.resource_subview %a {owner_device=@gpu1, alloc_id=0:i64,
              checked_abs_offset=0:i64, length=8:i64} : !r
          %t = stream.timepoint_immediate""")
        self.reject(alias.replace("%a, %b", "%a, %view"), "distinct")

    def test_hal_transfer(self):
        from hefra._mlir.dialects import hal
        from hefra._native.loader import selected_components

        if "arith" not in selected_components()["dialects"]:
            self.skipTest("Requires arith")
        prefix = "module {" + input_value("dynamic", "i64") + """
          %a = hal.device_get {device_id=@gpu0} : () -> !hal.device
          %b = hal.device_get {device_id=@gpu1} : () -> !hal.device
          %z = arith.constant 0 : i64
          %n = arith.constant 8 : i64
          %m = arith.constant 32 : i64
          %x = hal.allocator_allocate %a, %m {usage_flags=1:i32} : (!hal.device, i64) -> !hal.buffer
          %y = hal.allocator_allocate %b, %m {usage_flags=1:i32} : (!hal.device, i64) -> !hal.buffer
          %src = hal.buffer_subspan %x, %z, %n : (!hal.buffer, i64, i64) -> !hal.buffer
          %dst = hal.buffer_subspan %y, %n, %n : (!hal.buffer, i64, i64) -> !hal.buffer
        """
        text = prefix + """
          %w = hal.fence_create : () -> !hal.fence
          %s = hal.device_queue_transfer %src, %dst, %w {route="p2p", transfer_id=17:i64} :
              (!hal.buffer, !hal.buffer, !hal.fence) -> !hal.fence
          hal.fence_await %s : (!hal.fence) -> ()
        }"""
        module = self.round_trip(text)
        transfer = module.body.operations[-2]
        self.assertIsInstance(transfer, hal.DeviceQueueTransferOp)
        self.assertEqual(int(transfer.transfer_id), 17)
        self.round_trip(text.replace('%y, %n, %n', '%y, %n, %dynamic'))
        for old, new, diagnostic in (
                ('"p2p"', '"auto"', 'route must'),
                ('route="p2p", ', '', 'route'),
                ('17:i64', '-1:i64', 'transfer_id'),
                ('17:i64', '17:i32', 'transfer_id'),
                (', transfer_id=17:i64', '', 'transfer_id'),
                ('@gpu1', '@gpu0', 'distinct'),
                ('%b, %m', '%a, %m', 'distinct'),
                ('%src, %dst', '%src, %y', 'equal byte lengths'),
                ('%y, %n, %n', '%y, %m, %n', 'exceeds its source buffer'),
                ('%y, %n, %n', '%y, %n, %z', 'positive byte lengths')):
            with self.subTest(old=old, new=new):
                self.reject(text.replace(old, new), diagnostic)
        copy = prefix + """
          %cb = hal.command_buffer_create %a : (!hal.device) -> !hal.command_buffer
          hal.command_buffer_copy %cb, %src, %z, %dst, %z, %n :
              (!hal.command_buffer, !hal.buffer, i64, !hal.buffer, i64, i64) -> ()
          hal.command_buffer_finalize %cb : (!hal.command_buffer) -> ()
        }"""
        self.reject(copy, "local")
        self.round_trip(copy.replace("@gpu1", "@gpu0"))

    def test_hal_dispatch(self):
        text = ("module {" + input_value("d", "!hal.device") + input_value("e", "!hal.executable")
                + input_value("g", "i64") + """
          %cb = hal.command_buffer_create %d : (!hal.device) -> !hal.command_buffer
          hal.command_buffer_dispatch %cb, %e[0] grid[%g,%g,%g] block[%g,%g,%g] smem(%g)
              bindings() constants(%g)
          hal.command_buffer_finalize %cb : (!hal.command_buffer) -> ()
          %w = hal.fence_create : () -> !hal.fence
          %s = hal.device_queue_execute %d, %w, %cb {queue=0:i32} :
              (!hal.device, !hal.fence, !hal.command_buffer) -> !hal.fence
          hal.fence_await %s : (!hal.fence) -> ()
        }""")
        self.round_trip(text)
        self.reject(text.replace("smem(%g)", ""), "smem")
        finalize = "hal.command_buffer_finalize %cb : (!hal.command_buffer) -> ()"
        self.reject(text.replace(finalize, ""), "finalized, unsubmitted")
        self.reject(text.replace(finalize, f"{finalize}\n          {finalize}"), "after finalization")


if __name__ == "__main__":
    unittest.main()
