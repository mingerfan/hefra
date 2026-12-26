"""No native bindings required. All comparisons use the full packed vectors."""
import ast
from dataclasses import replace
import math
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger import cost
from arranger.backends import MockBackend
from arranger.backends.base import BackendError
from arranger.dsl.parser import parse
from arranger.plan import plan_program
from hefra_arranger_bridge import audit, exporter, runner
from hefra_arranger_bridge.input_contract import actual_interval, input_contracts
from hefra_arranger_bridge.intervals import diagnose
from hefra_arranger_bridge.q43_align import (
    Q43_DIVISORS,
    Q43_HIGH_INPUT_LEVEL,
    Q43_HIGH_SCALE,
    Q43_LADDER,
    Q43_WORK_LEVEL,
    q43_port_type,
)
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module


SLOTS = 1024


def _poly(b, x):
    linear = x * .67123 + x.rotate(1) * .3349
    square = linear * linear
    y = (square * linear + square * .343).bootstrap()
    return (y * .68734 + y.rotate(3) * .1718) * y


def _rounded_poly(x, bits):
    """Round at each logical product, once per closed reduction. No CKKS noise model."""
    scale = float(2**bits)

    def rounded(value):
        return np.rint(value * scale) / scale

    linear = rounded(x * .67123 + np.roll(x, -1) * .3349)
    square = rounded(linear * linear)
    y = rounded(square * linear) + rounded(square * .343)
    return rounded(rounded(y * .68734 + np.roll(y, -3) * .1718) * y)


class BridgeContracts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.x = np.random.default_rng(53).uniform(-1, 1, SLOTS)

    def export(self, fn, name, n=1, **options):
        return exporter.export_callable(
            fn, slots=SLOTS, n_inputs=n, output_dir=self.root / name, name=name,
            lazy_rescale=True, lazy_rescale_mode="linear_only", **options)

    def test_inline_visibility_and_slot_intersection(self):
        mask = np.arange(SLOTS) % 2

        def program(b, x):
            a = x * b.const(mask)
            return (a + a.rotate(1)).bootstrap()

        for inline in (False, True):
            mode = "data" if inline else "path"
            b = self.export(program, mode, inline_const_bytes=inline, input_intervals=[-.25, .75],
                            allow_bootstrap=True, bootstrap_target_level=21, bootstrap_real_projection=True)
            self.assertEqual(b.manifest["const_source_mode"], mode)
            self.assertIn(mode + "=", b.module_path.read_text())
            self.assertEqual(audit.audit_linear_only(b)["broken"], 0)
            x = np.linspace(-.25, .75, SLOTS)
            (actual,), _ = evaluate_exported_module(b.root, [x])
            np.testing.assert_array_equal(actual, x * mask + np.roll(x * mask, -1))
            report = diagnose(b.root, samples={"x0": x[None]})
            self.assertEqual(report["inline_count"], int(inline))
            boot, = report["bootstraps"]
            self.assertEqual(boot["sample_abs"], [.75])
            self.assertEqual(boot["in_domain"], inline)
            if inline:
                self.assertEqual(boot["lo"], math.nextafter(-.25, -math.inf))
                self.assertEqual(boot["hi"], math.nextafter(.75, math.inf))
            else:
                self.assertIsNone(boot["upper_abs"])
                self.assertIsNotNone(report["first_unbounded"])

    def test_mixed_contracts_exact_endpoints_and_split_indices(self):
        b = self.export(lambda b, x, y: (x + .5, y * .75), "split", n=2, single_output_split=True,
                        input_bounds={"x0": 2, "x1": {"real_interval": [.25, 4]}})
        contracts = b.manifest["input_bounds"]
        self.assertEqual(contracts, {"x0": 2., "x1": [.25, 4.]})
        self.assertEqual(b.manifest["input_bound"], 4.)
        self.assertEqual([r["input_indices"] for r in b.manifest["functions"]], [[0], [1]])
        y = np.linspace(.25, 4., SLOTS)
        np.savez(b.root / "inputs.npz", x0=self.x, x1=y)
        inputs = runner._load_inputs(b.root, SLOTS, 2, 22, input_bounds=contracts)
        self.assertEqual(actual_interval(inputs[1]), [.25, 4.])
        self.assertEqual(runner._validate_input_bound(inputs, [1], [[.25, 4.]]), [4.])
        for i, val in ((0, math.nextafter(.25, -math.inf)), (-1, math.nextafter(4., math.inf))):
            test = y.copy()
            test[i] = val
            np.savez(b.root / "inputs.npz", x0=self.x, x1=test)
            with self.assertRaisesRegex(ValueError, "x1"):
                runner._load_inputs(b.root, SLOTS, 2, 22, input_bounds=contracts)
            with self.assertRaisesRegex(ValueError, "x1"):
                runner._validate_input_bound([self.x, test], [1], [[.25, 4.]])
            with self.assertRaisesRegex(ValueError, "x1"):
                evaluate_exported_module(b.root, [self.x, test])
        with self.assertRaises(ValueError):
            runner._validate_input_bound([self.x], [0], [.1])

    def test_native_input_records_and_measured_output_report(self):
        manifest = dict(input_bound=5., input_bounds={"x1": [.25, 4.]})
        y = np.linspace(.5, 2., SLOTS)
        iface = dict(inputs=[{"max_abs_bound": 3.}],
                     input_bounds=[{"real_interval": [.5, 5.], "error": 1e-8}])
        report = runner._checked_input_report([self.x, y], [1], manifest, iface)
        self.assertEqual(report["declared_input_bounds"], [[.5, 3.]])
        self.assertEqual(report["input_actual_intervals"], [[.5, 2.]])
        self.assertEqual(report["input_max_abs"], [2.])
        for offset in (-.1, 1.1):
            with self.assertRaisesRegex(ValueError, "x1"):
                runner._checked_input_report([self.x, y + offset], [1], manifest, iface)
        iface["input_bounds"][0]["real_interval"] = [-2., 0.]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            runner._checked_input_report([self.x, y], [1], manifest, iface)

        client = SimpleNamespace(decrypt=lambda words, *a, **kw: words)
        port = dict(basis=[1], scale_bits=40, ncomp=2)
        with patch.dict(sys.modules, {"hefra.stage1.native": SimpleNamespace(scale_from_bits=lambda n: 2**n)}):
            outputs = runner._check_measured_runs(client, [0], [port], [y, y + 1.], [y], [{}, {}])
        self.assertEqual(outputs["runs_verified"], 2)
        self.assertFalse(outputs["all_runs_original_ckks_tol_pass"])
        self.assertNotIn("input_actual_intervals", outputs)

    def test_contract_errors_and_seeded_asymmetric_fixture(self):
        for bound in ([1, -1], [0, float("inf")], [True, 2], [0], [0, 1, 2], -1., float("nan")):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                input_contracts(1, 2., input_bounds={"x0": bound})
        for kw in (dict(input_intervals={"x2": [1, 2]}), dict(input_bounds={0: 1, "x0": 2}),
                   dict(input_bounds={}, input_intervals={}), dict(input_intervals={"x0": 2})):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                input_contracts(1, 2., **kw)
        x, y = runner._load_inputs(self.root, SLOTS, 2, 7, input_intervals=[[-3., -2.], [4., 4.]])
        self.assertTrue(np.all((-3 <= x) & (x <= -2)))
        self.assertTrue(np.all(y == 4))

    def test_read_only_diagnostic_finds_ptdsl_line_and_square(self):
        src = """@fhe.program(slots=1024, refresh="agent", placement="depth-dp", l_max=18, boot_out_level=18)
def witness(x: Cipher[1, 4]):
    a = pack(x, layout="flat")
    b = mul(a, a)
    y = refresh(b)
    return y
"""
        b = exporter.export_ptdsl_program(src, {}, name="witness", output_dir=self.root,
                input_intervals={"x0": [-3., 1.]}, allow_bootstrap=True, bootstrap_target_level=21)
        x = np.full((1, SLOTS), -3.)
        rep = diagnose(self.root, samples={"x0": x})
        fail = rep["first_boot_failure"]
        self.assertEqual(fail["source"]["line"], 5)
        self.assertEqual(fail["operand"], rep["first_above_unit"]["ssa"])
        self.assertEqual((fail["lo"], fail["hi"], fail["sample_abs"]), (0., 9., [9.]))
        self.assertEqual(rep["layers"][0]["op"], "square")
        self.assertEqual(b.manifest["input_bounds"]["x0"], [-3., 1.])

    def test_fold_identity_preserves_lazy_tree_and_partial_masks(self):
        def redundant(b, x):
            return (x + 0.0 - 0.0) * 1.0 * .25

        raw = self.export(redundant, "raw", fold_identities=False)
        small = self.export(redundant, "small")
        self.assertEqual(raw.manifest["total_const_files"], 3)
        self.assertEqual(small.manifest["total_const_files"], 1)
        self.assertEqual(audit.audit_linear_only(small)["ops"], {"mul_plain": 1})
        self.assertEqual(small.manifest["functions"][0]["mul_cp_count"], 1)
        for b in (small, raw):
            (actual,), _ = evaluate_exported_module(b.root, [self.x])
            np.testing.assert_array_equal(actual, self.x * .25)
            mem = b.manifest["static_memory"]
            self.assertEqual(mem["total_bytes"], mem["evk_bytes"] + mem["constant_bytes"])
            self.assertIn(b.manifest["residency_hint"], ("resident", "auto", "streaming"))
        mask = np.ones(SLOTS)
        mask[0] = 0.
        branch = self.export(lambda b, x: x * 1. + 0. + x.rotate(2) * b.const(mask), "branch")
        self.assertEqual(audit.audit_linear_only(branch)["deferred"], 2)
        (actual,), _ = evaluate_exported_module(branch.root, [self.x])
        np.testing.assert_array_equal(actual, self.x + np.roll(self.x, -2) * mask)

    def test_high_precision_dual_rescale_and_rounding(self):
        mock = MockBackend(SLOTS, batch=1)
        mock.bind([self.x[None]])
        ref = _poly(mock, mock.input(0)).value[0]
        for mode in ("ladder32", "high_prec40"):
            high = mode == "high_prec40"
            b = self.export(_poly, mode, allow_bootstrap=True, bootstrap_q43_align=True,
                            bootstrap_real_projection=True, bootstrap_target_level=21,
                            bootstrap_scales=[2.], q43_scale_mode=mode, input_intervals=[-1., 1.])
            np.savez(b.root / "inputs.npz", x0=self.x)
            rep, (actual,) = audit.replay_export(b)
            np.testing.assert_array_equal(actual, ref)
            self.assertEqual((rep["roots"], rep["deferred"], rep["broken"]), (2, 4, 0))
            info = b.manifest["functions"][0]["q43_alignment"]
            self.assertEqual(info["boot_entry_scales_log2"], [40.])
            self.assertEqual(info["drift_band"], 2. if high else 12.)
            self.assertGreaterEqual(info["min_encode_bits"], 25.)
            self.assertEqual(rep["closed_rescale_pairs"], 3 if high else 0)
            if high:
                self.assertEqual(b.manifest["const_source_mode"], "data")
                self.assertEqual(info["first_segment_depth"], 5)
                self.assertEqual(info["boot_pre_levels"], [13])
                self.assertEqual(info["working_scale_log2"], 38.)
                fn, = [n for n in ast.parse(b.module_path.read_text()).body if isinstance(n, ast.FunctionDef)]
                calls = [s.value for s in fn.body if isinstance(s, ast.Assign) and s.value.func.attr == "mul_plain"]
                scales = [ast.literal_eval(c.args[1].keywords[0].value) for c in calls]
                self.assertEqual(scales[0], Q43_DIVISORS[18])
                self.assertEqual(scales[2], Q43_DIVISORS[17] * Q43_DIVISORS[16] / Q43_HIGH_SCALE)
                mid = next(s.targets[0].id for s in fn.body if isinstance(s, ast.Assign)
                           and s.targets[0].id.endswith("_mid"))
                bad = b.module_path.read_text().replace("return ", f"return {mid}, ")
                self.assertGreater(audit.single_pass(bad)["broken"], 0)
                # Structural closure is insufficient if the lift changes the value.
                unit = calls[2].args[1].args[0].id
                values = np.ones(SLOTS, dtype="<f8")
                values[-1] = 0.
                values.tofile(b.weights_dir / f"{unit}.f64")
                with self.assertRaisesRegex(ValueError, "invalid high_prec40"):
                    audit.audit_linear_only(b)
        rms = {k: np.sqrt(np.mean((_rounded_poly(self.x, k)-ref)**2)) for k in (32, 38, 40)}
        self.assertLess(rms[40], rms[38])
        self.assertLess(rms[38], rms[32] / 32)

    def test_runner_locks_high_precision_profile(self):
        fake = {
            "benchmarks._native_dsl_engine": SimpleNamespace(make_benchmark_context=None),
            "benchmarks.ckks_bootstrap": SimpleNamespace(wide=SimpleNamespace(context=lambda name: name)),
            "hefra.stage1.native": SimpleNamespace(Profile=SimpleNamespace),
        }
        with patch.dict(sys.modules, fake):
            for mode, band in (("high_prec40", 2.), ("ladder32", 12.)):
                info = dict(q43_scale_mode=mode, drift_band=band)
                rec = dict(bootstrap_count=1, q43_bootstrap_aligned=True, q43_alignment=info)
                opts = dict(N=65536, fn_rec=rec, catalog="dual", security_profile="128-bit-ternary",
                            extra_depth=1, region_candidates=[])
                with self.assertRaisesRegex(ValueError, "allow_research=True"):
                    runner._resolve_stage1_context_and_options(**opts)
                _, profile, *_ = runner._resolve_stage1_context_and_options(**opts, allow_research=True)
                self.assertEqual((profile.bottom_scale, profile.drift_band), (2**40, band))
                info["drift_band"] = 14. - band
                with self.assertRaisesRegex(ValueError, "requires drift_band"):
                    runner._resolve_stage1_context_and_options(**opts, allow_research=True)

    def test_high_precision_cost_and_exhaustion(self):
        profile = cost.HEFRA_A800_Q43_P11_HIGHPREC_BOOT_PROFILE
        spec = cost.PROFILES[profile]
        self.assertEqual((spec["mul_levels"], spec["mul_cp_levels"]), (2, 1))
        lines = ['@fhe.program(slots=1024, refresh="compiler", placement="depth-dp")',
                 'def chain(x: Cipher[1, 4]):', '    v0 = pack(x, layout="flat")']
        lines.extend(f'    v{i+1} = mul(v{i}, v{i})' for i in range(8))
        src = "\n".join([*lines, '    return v8', ''])
        plan, _, _ = plan_program(parse(src), {}, profile=profile)
        self.assertGreater(plan["boots"], 0)
        b = exporter.export_ptdsl_program(src, {}, output_dir=self.root, name="chain", refresh_plan=plan,
                allow_bootstrap=True, bootstrap_target_level=21, bootstrap_real_projection=True,
                bootstrap_q43_align=True, q43_scale_mode="high_prec40",
                bootstrap_scales=[1.] * plan["boots"], lazy_rescale=True, lazy_rescale_mode="linear_only")
        self.assertEqual(audit.audit_linear_only(b)["closed_rescale_pairs"], 8)

        def too_deep(b, x):
            for _ in range(8):
                x = x*x
            return x.bootstrap()

        with self.assertRaisesRegex(BackendError, "high_prec40"):
            self.export(too_deep, "deep", allow_bootstrap=True, bootstrap_target_level=21, bootstrap_q43_align=True,
                        q43_scale_mode="high_prec40")
        with self.assertRaises(ValueError):
            self.export(_poly, "typo", allow_bootstrap=True, bootstrap_target_level=21, bootstrap_q43_align=True,
                        q43_scale_mode="unknown")

    def test_q43_default_inline_const_policy_and_explicit_path_limitation(self):
        opts = dict(allow_bootstrap=True, bootstrap_target_level=21,
                    bootstrap_real_projection=True, bootstrap_q43_align=True)
        # Default Q43 ladder32 export emits inline data= so Gate 1A sees the 1/B alignment constant.
        q43_default = self.export(lambda b, x: x.bootstrap(), "probe_default",
                                  input_intervals=[-0.5, 0.5], **opts)
        src = q43_default.module_path.read_text(encoding="utf-8")
        self.assertEqual(q43_default.manifest["const_source_mode"], "data")
        self.assertNotIn("const_source_limitation", q43_default.manifest)
        self.assertIn("data=", src)
        self.assertNotIn("path=", src)
        self.assertEqual(audit.audit_linear_only(q43_default)["broken"], 0)
        rep = diagnose(q43_default.root)
        boot, = rep["bootstraps"]
        self.assertTrue(boot["in_domain"])
        self.assertEqual(boot["upper_abs"], 0.5)
        x = np.linspace(-0.5, 0.5, SLOTS)
        (actual,), _ = evaluate_exported_module(q43_default.root, [x])
        np.testing.assert_array_equal(actual, x)

        # Non-Q43 export continues to default to path= constants.
        plain = self.export(lambda b, x: x * 0.5, "plain_default")
        self.assertEqual(plain.manifest["const_source_mode"], "path")
        self.assertIn("path=", plain.module_path.read_text(encoding="utf-8"))

        # Explicit inline_const_bytes=False on ladder32 stays opt-in with a documented limitation.
        q43_path = self.export(lambda b, x: x.bootstrap(), "probe_path",
                               input_intervals=[-0.5, 0.5], inline_const_bytes=False, **opts)
        self.assertEqual(q43_path.manifest["const_source_mode"], "path")
        self.assertIn("path=", q43_path.module_path.read_text(encoding="utf-8"))
        self.assertIn("const_source_limitation", q43_path.manifest)
        self.assertIn("inline_const_bytes=True", q43_path.manifest["const_source_limitation"])
        path_boot, = diagnose(q43_path.root)["bootstraps"]
        self.assertFalse(path_boot["in_domain"])
        self.assertIsNone(path_boot["upper_abs"])

        # Explicit inline_const_bytes=False is rejected for high_prec40, and non-bool values fail fast.
        with self.assertRaisesRegex(ValueError, "high_prec40"):
            self.export(lambda b, x: x.bootstrap(), "hp_path",
                        q43_scale_mode="high_prec40", inline_const_bytes=False, **opts)
        with self.assertRaisesRegex(ValueError, "boolean or None"):
            self.export(lambda b, x: x * 0.5, "bad_inline", inline_const_bytes=1)

    def test_single_output_split_q43_isolates_per_function_input_types(self):
        opts = dict(allow_bootstrap=True, bootstrap_target_level=21,
                    bootstrap_real_projection=True, bootstrap_q43_align=True)
        bundle = exporter.export_callable(
            lambda b, x, y: (x.bootstrap(), y.bootstrap()),
            slots=SLOTS, n_inputs=2, name="pair", output_dir=self.root / "pair",
            single_output_split=True, input_bound=0.5, **opts,
        )
        self.assertEqual(bundle.manifest["const_source_mode"], "data")
        self.assertEqual([f["name"] for f in bundle.manifest["functions"]], ["pair_out0", "pair_out1"])
        self.assertEqual([f["input_indices"] for f in bundle.manifest["functions"]], [[0], [1]])
        tree = ast.parse(bundle.module_path.read_text(encoding="utf-8"))
        defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        expected_port18 = q43_port_type(Q43_WORK_LEVEL, Q43_LADDER[Q43_WORK_LEVEL])
        for fn_name, expected_arg in (("pair_out0", "x0"), ("pair_out1", "x1")):
            node = defs[fn_name]
            self.assertEqual([a.arg for a in node.args.args], [expected_arg])
            dec = node.decorator_list[0]
            kw = {k.arg: ast.literal_eval(k.value) for k in dec.keywords if k.arg in ("input_types", "input_bounds")}
            self.assertEqual(kw["input_types"], {expected_arg: expected_port18})
            self.assertEqual(kw["input_bounds"], {expected_arg: 0.5})
        for fn_name in ("pair_out0", "pair_out1"):
            rep = diagnose(bundle.root, function=fn_name)
            boot, = rep["bootstraps"]
            self.assertTrue(boot["in_domain"])
            self.assertEqual(boot["upper_abs"], 0.5)
        x = np.linspace(-0.5, 0.5, SLOTS)
        y = np.linspace(0.5, -0.5, SLOTS)
        outs, _ = evaluate_exported_module(bundle.root, [x, y])
        np.testing.assert_array_equal(outs[0], x)
        np.testing.assert_array_equal(outs[1], y)

        # Split functions with different first-segment depths keep distinct Q43 input port levels.
        def mixed_depth(b, x, y):
            z = y
            for _ in range(15):
                z = z * 0.9
            return (x.bootstrap(), z.bootstrap())

        mixed = exporter.export_callable(
            mixed_depth, slots=SLOTS, n_inputs=2, name="mixed", output_dir=self.root / "mixed",
            single_output_split=True, input_intervals={"x0": [-0.5, 0.5], "x1": [-0.25, 0.25]}, **opts,
        )
        m_defs = {n.name: n for n in ast.parse(mixed.module_path.read_text(encoding="utf-8")).body
                  if isinstance(n, ast.FunctionDef)}
        expected_port20 = q43_port_type(Q43_HIGH_INPUT_LEVEL, Q43_LADDER[Q43_HIGH_INPUT_LEVEL])
        kw0 = {k.arg: ast.literal_eval(k.value) for k in m_defs["mixed_out0"].decorator_list[0].keywords
               if k.arg in ("input_types", "input_bounds")}
        kw1 = {k.arg: ast.literal_eval(k.value) for k in m_defs["mixed_out1"].decorator_list[0].keywords
               if k.arg in ("input_types", "input_bounds")}
        self.assertEqual(kw0["input_types"], {"x0": expected_port18})
        self.assertEqual(kw0["input_bounds"], {"x0": [-0.5, 0.5]})
        self.assertEqual(kw1["input_types"], {"x1": expected_port20})
        self.assertEqual(kw1["input_bounds"], {"x1": [-0.25, 0.25]})

        # Explicit caller dict/list input_types are preserved cleanly across split functions.
        for label, explicit_types in (
            ("dict", {"x0": expected_port18, "x1": expected_port18}),
            ("list", [expected_port18, expected_port18]),
        ):
            b_exp = exporter.export_callable(
                lambda b, x, y: (x.bootstrap(), y.bootstrap()),
                slots=SLOTS, n_inputs=2, name=f"pair_{label}", output_dir=self.root / f"pair_{label}",
                single_output_split=True, input_bound=0.5, input_types=explicit_types, **opts,
            )
            e_defs = {n.name: n for n in ast.parse(b_exp.module_path.read_text(encoding="utf-8")).body
                      if isinstance(n, ast.FunctionDef)}
            for idx, expected_arg in ((0, "x0"), (1, "x1")):
                kw = {k.arg: ast.literal_eval(k.value)
                      for k in e_defs[f"pair_{label}_out{idx}"].decorator_list[0].keywords
                      if k.arg in ("input_types", "input_bounds")}
                expected_it = {expected_arg: expected_port18} if label == "dict" else [expected_port18]
                self.assertEqual(kw["input_types"], expected_it)


class NativeStage1Q43ReproTests(unittest.TestCase):
    """Real Linux Stage 1 checks for PR #8 Q43 default inline and split-output fixes.

    Requirements:
    - Gate 1A and split-function trace tests run whenever Linux native
      ``hefra.stage1.native`` bindings are available.
    - Non-D3 full Stage 1 compilation requires the optional
      ``hefra.bench.resnet20_native`` extension and is reported separately from
      the default C2S path.
    - Default ``TripleDouble`` C2S full Stage 1 compilation is kept intact with
      no error swallowing and runs when ``HEFRA_TEST_NATIVE_DEFAULT_C2S=1``.
    """

    @classmethod
    def setUpClass(cls):
        if sys.platform != "linux":
            raise unittest.SkipTest("Real Hefra Stage 1 native bindings require Linux")
        try:
            import hefra.stage1.native  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment-dependent
            raise unittest.SkipTest(f"hefra.stage1.native unavailable: {exc}")

    @staticmethod
    def _q43_opts():
        return dict(slots=32768, allow_bootstrap=True, bootstrap_target_level=21,
                    bootstrap_real_projection=True, bootstrap_q43_align=True)

    @staticmethod
    def _run_q43_gate1a(fn_obj):
        """Run trace, Q43 planning, and real Gate 1A without entering C2S lowering."""
        from benchmarks.ckks_bootstrap import wide
        from hefra.stage1 import (Profile, fhe_expand_and_inline, fhe_level_and_scale_plan,
                                  verify_fhe_crypto_contract)
        from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
        from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE

        ctx = wide.context("q43p11")
        profile = Profile(bottom_scale=float(2**40), drift_band=12.0, E_max=1e-8)
        proposal = BootstrapProposal(C2S_BASE, "s2c_q43_real_k17", 1.0, "0" * 64, input_level=3)
        trial = BootstrapTrial(proposal.contract(ctx), ())
        module, raw_sources = fn_obj.trace()
        fhe_expand_and_inline(module, ctx, raw_sources=raw_sources)
        fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw_sources,
                                 bootstrap_profile=trial, allow_research=True)
        assert module.operation.verify()
        block, = (f.regions[0].blocks[0] for f in module.body.operations if len(f.regions[0].blocks))
        bindings = BootstrapBindings(tuple(trial.plans))
        bindings = replace(bindings, input_digest=bindings.origins(block))
        bounds = {fn_obj.input_names.index(k): v for k, v in fn_obj.input_bounds.items()}
        analysis = verify_fhe_crypto_contract(
            module, ctx, profile, input_bounds=bounds, raw_sources=raw_sources,
            bootstrap_profile=bindings, allow_research=True, warn=False,
        )
        call, = (op.operation for op in block.operations if op.operation.name == "func.call")
        return analysis.conclusion, analysis.bounds[call.operands[0]].magnitude

    def test_q43_default_gate1a_domain_positive_and_negative(self):
        """Verify Gate 1A directly for default data=, explicit path= (pre-#11), and out-of-domain."""
        from hefra.stage1 import PlanningUnsat

        opts = self._q43_opts()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = exporter.export_callable(
                lambda b, x: x.bootstrap(), n_inputs=1, name="probe",
                output_dir=root / "probe_model", input_intervals=[-0.5, 0.5], **opts,
            )
            self.assertEqual(probe.manifest["const_source_mode"], "data")
            mod, _ = runner._load_exported_module(probe.root)
            conclusion, boot_mag = self._run_q43_gate1a(mod.probe)
            self.assertEqual(conclusion, "Unknown")
            self.assertEqual(boot_mag, 0.5)

            # Explicit path= negative check targets current main without trusted file-backed intervals.
            probe_path = exporter.export_callable(
                lambda b, x: x.bootstrap(), n_inputs=1, name="probe_path",
                output_dir=root / "probe_path_model", input_intervals=[-0.5, 0.5],
                inline_const_bytes=False, **opts,
            )
            self.assertEqual(probe_path.manifest["const_source_mode"], "path")
            path_mod, _ = runner._load_exported_module(probe_path.root)
            with self.assertRaisesRegex(PlanningUnsat, "bootstrap input outside reference domain"):
                self._run_q43_gate1a(path_mod.probe_path)

            probe_oob = exporter.export_callable(
                lambda b, x: x.bootstrap(), n_inputs=1, name="probe_oob",
                output_dir=root / "probe_oob_model", input_intervals=[-2.0, 2.0], **opts,
            )
            oob_mod, _ = runner._load_exported_module(probe_oob.root)
            with self.assertRaisesRegex(PlanningUnsat, "bootstrap input outside reference domain"):
                self._run_q43_gate1a(oob_mod.probe_oob)

    def test_single_output_split_q43_trace_ports_and_gate1a(self):
        """Verify split functions trace with isolated x0/x1 Q43 ports and pass Gate 1A independently."""
        opts = self._q43_opts()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = exporter.export_callable(
                lambda b, x, y: (x.bootstrap(), y.bootstrap()), n_inputs=2, name="pair",
                output_dir=root / "pair_model", single_output_split=True,
                input_bound=0.5, inline_const_bytes=True, **opts,
            )
            mod, _ = runner._load_exported_module(pair.root)
            expected_port18 = q43_port_type(Q43_WORK_LEVEL, Q43_LADDER[Q43_WORK_LEVEL])
            for fn_name, expected_arg in (("pair_out0", "x0"), ("pair_out1", "x1")):
                fn_obj = getattr(mod, fn_name)
                self.assertEqual(tuple(fn_obj.input_names), (expected_arg,))
                self.assertEqual(dict(fn_obj.input_types), {expected_arg: expected_port18})
                self.assertEqual(dict(fn_obj.input_bounds), {expected_arg: 0.5})
                ir_mod, raw_sources = fn_obj.trace()
                self.assertTrue(ir_mod.operation.verify())
                self.assertTrue(raw_sources)
                conclusion, boot_mag = self._run_q43_gate1a(fn_obj)
                self.assertEqual(conclusion, "Unknown")
                self.assertEqual(boot_mag, 0.5)

    def test_q43_full_stage1_compile_non_d3_resnet20_strategy(self):
        """Full Stage 1 + Gate 1B compile using the non-D3 resnet20_q43_real_k17 extension strategy."""
        try:
            import hefra.bench.resnet20_native  # noqa: F401
        except Exception as exc:  # pragma: no cover - optional build extension
            raise unittest.SkipTest(
                f"Non-D3 Stage 1 compile test requires the hefra.bench.resnet20_native extension: {exc}"
            )
        from hefra.stage1 import verify_rns_artifact

        opts = self._q43_opts()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = exporter.export_callable(
                lambda b, x: x.bootstrap(), n_inputs=1, name="probe",
                output_dir=root / "probe_model", input_intervals=[-0.5, 0.5], **opts,
            )
            probe_res = runner.compile_exported_stage1(
                probe.root, root / "probe_work",
                bootstrap_mode="resnet20_q43_real_k17", allow_research=True,
            )
            self.assertEqual(probe_res["functions"]["probe"]["q43_scale_mode"], "ladder32")
            self.assertEqual(probe_res["functions"]["probe"]["numerical_status"], "Unknown")
            reloaded = verify_rns_artifact(Path(probe_res["functions"]["probe"]["artifact_root"]), allow_research=True)
            self.assertEqual(reloaded.manifest["numerical_status"], "Unknown")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = exporter.export_callable(
                lambda b, x, y: (x.bootstrap(), y.bootstrap()), n_inputs=2, name="pair",
                output_dir=root / "pair_model", single_output_split=True,
                input_bound=0.5, inline_const_bytes=True, **opts,
            )
            pair_res = runner.compile_exported_stage1(
                pair.root, root / "pair_work",
                bootstrap_mode="resnet20_q43_real_k17", allow_research=True,
            )
            self.assertEqual(sorted(pair_res["functions"]), ["pair_out0", "pair_out1"])
            for fn_name in ("pair_out0", "pair_out1"):
                self.assertEqual(pair_res["functions"][fn_name]["numerical_status"], "Unknown")
                art = verify_rns_artifact(Path(pair_res["functions"][fn_name]["artifact_root"]), allow_research=True)
                self.assertEqual(art.manifest["numerical_status"], "Unknown")

    @unittest.skipUnless(
        os.environ.get("HEFRA_TEST_NATIVE_DEFAULT_C2S") == "1",
        "Full default TripleDouble C2S Stage 1 compile requires HEFRA_TEST_NATIVE_DEFAULT_C2S=1",
    )
    def test_q43_full_stage1_compile_default_c2s_path(self):
        """Full Stage 1 compile via the default TripleDouble C2S path without swallowing Stage1Error."""
        opts = self._q43_opts()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = exporter.export_callable(
                lambda b, x: x.bootstrap(), n_inputs=1, name="probe",
                output_dir=root / "probe_model", input_intervals=[-0.5, 0.5], **opts,
            )
            probe_res = runner.compile_exported_stage1(probe.root, root / "probe_work", allow_research=True)
            self.assertEqual(probe_res["functions"]["probe"]["q43_scale_mode"], "ladder32")
            self.assertEqual(probe_res["functions"]["probe"]["numerical_status"], "Unknown")

            pair = exporter.export_callable(
                lambda b, x, y: (x.bootstrap(), y.bootstrap()), n_inputs=2, name="pair",
                output_dir=root / "pair_model", single_output_split=True,
                input_bound=0.5, inline_const_bytes=True, **opts,
            )
            pair_res = runner.compile_exported_stage1(pair.root, root / "pair_work", allow_research=True)
            self.assertEqual(sorted(pair_res["functions"]), ["pair_out0", "pair_out1"])


if __name__ == "__main__":
    unittest.main()
