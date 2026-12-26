"""Bootstrap cuts the active depth while preserving the full SSA audit."""

import tempfile
import unittest

import numpy as np

from arranger.backends.base import BackendError
from arranger.cost import HEFRA_A800_Q43_P11_BOOT_PROFILE
from arranger.dsl.parser import parse
from arranger.plan import plan_program
from hefra_arranger_bridge.audit import audit_linear_only
from hefra_arranger_bridge.backend import HefraBackend
from hefra_arranger_bridge.exporter import export_ptdsl_program
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module


class BootstrapAuditTests(unittest.TestCase):
    def test_bootstrap_entry_requires_a_level_index(self):
        for level in (-1, True, 3.5, "3"):
            with self.subTest(level=level), self.assertRaisesRegex(BackendError, "bootstrap_input_level"):
                HefraBackend(1024, bootstrap_input_level=level)

    def test_refresh_resets_depth_but_keeps_both_linear_trees(self):
        source = """@fhe.program(slots=1024, refresh="agent", placement="depth-dp", l_max=21, boot_out_level=21)
def layers(x: Cipher[1, 4]):
    a = pack(x, layout="flat")
    h = linear(a, w=W["w"], algo="bsgs")
    r = refresh(h)
    y = linear(r, w=W["w"], algo="bsgs")
    return y
"""
        with tempfile.TemporaryDirectory() as out:
            bundle = export_ptdsl_program(
                source, {"w": np.arange(1, 17, dtype=float).reshape(4, 4)},
                name="layers", output_dir=out, lazy_rescale=True, lazy_rescale_mode="linear_only",
                allow_bootstrap=True, bootstrap_target_level=21, bootstrap_real_projection=True,
            )
            report = audit_linear_only(bundle)
            self.assertEqual(report["ops"]["bootstrap"], 1)
            self.assertGreaterEqual(report["roots"], 2)
            self.assertEqual(report["broken"], 0)
            self.assertEqual(report["max_depth"], bundle.manifest["functions"][0]["max_depth"])

    def test_compiler_plan_replay_requires_opt_in_and_preserves_slots(self):
        lines = ['@fhe.program(slots=1024, refresh="compiler", placement="depth-dp")',
                 'def chain(x: Cipher[1, 4]):', '    v0 = pack(x, layout="flat")']
        lines.extend(f'    v{i+1} = linear(v{i}, w=W["w"], algo="bsgs")' for i in range(12))
        source = "\n".join([*lines, "    return v12", ""])
        weights = {"w": np.eye(4)}
        plan, _, _ = plan_program(parse(source), weights, profile=HEFRA_A800_Q43_P11_BOOT_PROFILE)
        self.assertGreater(plan["boots"], 0)
        with tempfile.TemporaryDirectory() as out:
            opts = dict(output_dir=out, name="chain", lazy_rescale=True, lazy_rescale_mode="linear_only")
            with self.assertRaises(BackendError):
                export_ptdsl_program(source, weights, refresh_plan=plan, **opts)
            with self.assertRaisesRegex(BackendError, "Refresh count"):
                export_ptdsl_program(
                    source, weights, refresh_plan={**plan, "boots": 0}, allow_bootstrap=True,
                    bootstrap_real_projection=True, **opts,
                )
            bundle = export_ptdsl_program(
                source, weights, refresh_plan=plan, allow_bootstrap=True, bootstrap_input_level=3,
                bootstrap_target_level=21, bootstrap_real_projection=True, **opts,
            )
            ops = audit_linear_only(bundle)["ops"]
            self.assertEqual(ops["bootstrap"], plan["boots"])
            self.assertEqual(ops["mod_drop"], plan["boots"])
            x = np.zeros(1024)
            x[:4] = [0.125, 0.25, 0.375, 0.5]
            (actual,), _ = evaluate_exported_module(bundle.root, [x])
            np.testing.assert_allclose(actual[:4], x[:4], atol=1e-12, rtol=1e-12)
