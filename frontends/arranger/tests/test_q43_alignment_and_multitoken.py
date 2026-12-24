"""Unit tests for Q43 real-projection bootstrap alignment and multi_token transformer planning."""

from __future__ import annotations

import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from arranger import cost
from arranger.backends import MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.typecheck import check
from arranger.intake.graph import Graph, Node, TensorInfo
from arranger.lower import lower, pack_inputs
from arranger.plan import plan_program
from arranger.planners import transformer_rule
from hefra_arranger_bridge.audit import audit_linear_only
from hefra_arranger_bridge.exporter import export_ptdsl_program
from hefra_arranger_bridge.q43_align import (
    Q43_ENTRY_LEVEL,
    Q43_WORK_LEVEL,
    calibrate_bootstrap_scales,
)
from hefra_arranger_bridge.sim_hefra import _SimFhe, evaluate_exported_module


class Q43AlignmentTests(unittest.TestCase):
    def test_q43_aligned_export_hits_40bit_entry_and_unit_domain(self):
        lines = [
            '@fhe.program(slots=1024, refresh="compiler", placement="depth-dp")',
            "def chain(x: Cipher[1, 4]):",
            '    v0 = pack(x, layout="flat")',
        ]
        # Amplify values > 1.0 before refresh so calibration must pick B_i > 1.0.
        lines.extend(f'    v{i + 1} = linear(v{i}, w=W["w"], algo="bsgs")' for i in range(16))
        source = "\n".join([*lines, "    return v16", ""])
        weights = {"w": 1.15 * np.eye(4)}
        plan, _, _ = plan_program(
            parse(source), weights, profile=cost.HEFRA_A800_Q43_P11_ALIGNED_BOOT_PROFILE
        )
        self.assertGreater(plan["boots"], 0)

        cal_x = np.array([[1.5, -2.0, 1.25, -1.75], [2.5, 1.0, -2.25, 0.5]], dtype=np.float64)
        cal = calibrate_bootstrap_scales(source, weights, cal_x, refresh_plan=plan, margin=1.5)
        self.assertEqual(len(cal["scales"]), plan["boots"])
        self.assertTrue(all(s >= 2.0 and (int(s) & (int(s) - 1)) == 0 for s in cal["scales"]))

        with tempfile.TemporaryDirectory() as out:
            bundle = export_ptdsl_program(
                source,
                weights,
                output_dir=out,
                name="q43_chain",
                refresh_plan=plan,
                lazy_rescale=True,
                lazy_rescale_mode="linear_only",
                hoist_rotations=True,
                allow_bootstrap=True,
                bootstrap_target_level=21,
                bootstrap_real_projection=True,
                bootstrap_q43_align=True,
                bootstrap_scales=cal["scales"],
                input_bound=3.0,
            )
            rep = audit_linear_only(bundle)
            self.assertEqual(rep["broken"], 0)
            fn_rec = bundle.manifest["functions"][0]
            self.assertTrue(fn_rec["q43_bootstrap_aligned"])
            q_info = fn_rec["q43_alignment"]
            self.assertEqual(q_info["input_level"], Q43_WORK_LEVEL)
            self.assertEqual(q_info["boot_entry_levels"], [Q43_ENTRY_LEVEL] * plan["boots"])
            for bits in q_info["boot_entry_scales_log2"]:
                self.assertAlmostEqual(bits, 40.0, places=6)

            test_x = np.array([[2.0, -1.5, 1.0, -2.0]], dtype=np.float64)
            packed = pack_inputs(parse(source), [test_x])
            observed_peaks: list[float] = []
            orig_boot = _SimFhe.bootstrap

            def _obs(ct, *a, **kw):
                observed_peaks.append(float(np.max(np.abs(ct.slots))))
                return orig_boot(ct, *a, **kw)

            with patch.object(_SimFhe, "bootstrap", staticmethod(_obs)):
                (actual,), _ = evaluate_exported_module(bundle.root, [packed[0][0]])
            self.assertEqual(len(observed_peaks), plan["boots"])
            self.assertTrue(all(v <= 1.0 for v in observed_peaks), observed_peaks)

            mb = MockBackend(1024, batch=1)
            mb.bind(packed)
            lower(parse(source), weights, mb)
            np.testing.assert_allclose(actual, mb.outputs[0][0], atol=1e-12, rtol=1e-12)

    def test_aligned_boot_profile_levels_and_latency(self):
        prof = cost.PROFILES[cost.HEFRA_A800_Q43_P11_ALIGNED_BOOT_PROFILE]
        self.assertEqual(prof["input_level"], 18)
        self.assertEqual(prof["boot_out_level"], 18)
        self.assertEqual(prof["boot_in_level"], 5)
        table = cost.load_latency(cost.HEFRA_A800_Q43_P11_ALIGNED_BOOT_PROFILE)
        self.assertIn("bootstrap_single", table)


class MultiTokenRuleTests(unittest.TestCase):
    def _tiny_transformer_graph(self) -> tuple[Graph, dict]:
        rng = np.random.default_rng(7)
        w = rng.normal(scale=0.1, size=(8, 8))
        b = np.zeros(8)
        g = Graph(
            name="tiny_tr",
            inputs=["x"],
            outputs=["y"],
            tensors={
                "x": TensorInfo("x", (1, 4, 8), "cipher"),
                "h": TensorInfo("h", (1, 4, 8), "cipher"),
                "y": TensorInfo("y", (1, 4, 8), "cipher"),
            },
            nodes=[
                Node("n0", "linear", ("x",), ("h",), {"weight": "w", "bias": "b"}, "test"),
                Node("n1", "act", ("h",), ("y",), {"fn": "gelu"}, "test"),
            ],
            weights={"w": w, "b": b},
        )
        cal = {"h": {"min": -2.0, "max": 3.0}}
        return g, cal

    def test_auto_selects_multi_token_and_respects_explicit_override(self):
        g, cal = self._tiny_transformer_graph()
        src_auto = transformer_rule.plan(g, cal, slots=1024)
        self.assertIn('layout="multi_token"', src_auto)
        ck = check(parse(src_auto), {k: v.shape for k, v in g.weights.items()})
        self.assertTrue(ck.ok)

        src_tok = transformer_rule.plan(g, cal, slots=1024, token_layout="token")
        self.assertIn('layout="token"', src_tok)

        src_m = transformer_rule.plan(g, cal, slots=1024, act_margin=2.0)
        self.assertIn("domain=(-4.0, 6.0)", src_m)
        self.assertTrue(math.isfinite(4.0))


if __name__ == "__main__":
    unittest.main()
