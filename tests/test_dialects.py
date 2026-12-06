"""Native ODS integration: HEFRA_TEST_NATIVE=1 python -m unittest discover -s tests -p test_dialects.py"""

from importlib import import_module
import os
import unittest


def ct(scale="1.0", *, ncomp=2, level=1):
    return f"!fhe.ct<ctx=@ctx, keyset=@ks, level={level}, ncomp={ncomp}, scale={scale} : f64>"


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
        self.round_trip(text)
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
