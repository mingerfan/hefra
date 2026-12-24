"""No native bindings required. All comparisons use the full packed vectors."""
import ast
import math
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
from hefra_arranger_bridge.q43_align import Q43_DIVISORS, Q43_HIGH_SCALE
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


if __name__ == "__main__":
    unittest.main()
