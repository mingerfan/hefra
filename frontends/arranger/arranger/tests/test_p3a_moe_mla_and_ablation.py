"""Offline Phase 3A tests. No pretrained cache, remote device or external client."""

import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.hetero_frontend import compile_hetero_to_hefra
from arranger.hetero_plan import plan_hetero
from arranger.kernels.mla_hybrid import (
    MLAShape, mla_hybrid_reference, rotation_report, synthetic_mla, unpack_mla_outputs,
)
from arranger.kernels.moe_parallel import (
    MoEShape, moe_parallel_reference, synthetic_moe, unpack_moe_outputs,
)
from arranger.mcp_server import ArrangerMCPServer
from hefra_arranger_bridge.audit import replay_export, single_pass
from hefra_arranger_bridge.runner import (
    DEFAULT_CUDA_AUTO_DRIVER_RESERVE_BYTES, _named_tensor_checks, effective_parameter_budget_bytes,
)


class Phase3A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.bundles = {}

    def _export(self, kind, shape, **options):
        config = dict(**vars(shape), **options)
        key = (kind, *config.items())
        if key not in self.bundles:
            w, x = (synthetic_mla if kind == "mla_hybrid" else synthetic_moe)(shape)
            out = self.root / f"case_{len(self.bundles)}"
            self.bundles[key] = compile_hetero_to_hefra(kind, w, x, **config, output_dir=out)
        bundle = self.bundles[key]
        manifest = json.loads(bundle.manifest_path.read_text())
        fn, = manifest["functions"]
        audit = single_pass(bundle.module_path.read_text())
        self.assertEqual(audit["broken"], 0)
        self.assertEqual(audit["max_depth"], fn["max_depth"])
        self.assertLessEqual(fn["max_depth"], 34)
        self.assertEqual(fn["bootstrap_count"], 0)
        self.assertEqual(fn["lazy_rescale"]["mode"], "linear_only")
        self.assertTrue(manifest["metadata"]["verified"])
        self.assertLess(manifest["metadata"]["reference_max_abs"], 1e-10)
        self.assertLessEqual(manifest["metadata"]["sim_hefra_max_abs_diff"], 1e-11)
        self.assertLessEqual(max(manifest["input_max_abs"]), manifest["input_bound"])
        return bundle

    def _reopen(self, bundle):
        manifest = json.loads(bundle.manifest_path.read_text())
        audit, outputs = replay_export(bundle)
        self.assertEqual(audit["broken"], 0)
        self.assertEqual(manifest["output_max_abs"], [float(np.max(np.abs(y))) for y in outputs])
        return outputs

    def _close(self, y, expected):
        np.testing.assert_allclose(y, expected, atol=1e-12, rtol=1e-12)
        self.assertLess(float(np.max(np.abs(y - expected))), 1e-10)

    def test_moe_parallel_kernel_and_audit(self):
        for shape in (MoEShape(16, 32, 16), MoEShape(128, 16, 8)):
            with self.subTest(shape=shape):
                bundle = self._export("moe_parallel", shape, split_down=True)
                outputs = self._reopen(bundle)
                w, x = synthetic_moe(shape)
                full = moe_parallel_reference(x, w, shape=shape, packed=True)
                for y, ref in zip(outputs, full, strict=True):
                    self._close(y, ref)
                self._close(unpack_moe_outputs(outputs, shape=shape),
                            moe_parallel_reference(x, w, shape=shape))

    def test_mla_hybrid_kernel_and_compact_rotations(self):
        shape = MLAShape(4, 64, 2)
        w, x = synthetic_mla(shape)
        ref = mla_hybrid_reference(x, w, shape=shape)
        records = []
        for compact in (False, True):
            bundle = self._export("mla_hybrid", shape, compact_rotations=compact)
            records.append(bundle.manifest["functions"][0])
            outputs = self._reopen(bundle)
            prefill, decode, cache = unpack_mla_outputs(outputs, shape=shape)
            self.assertEqual(cache.shape, (shape.t + 1, 512 + 64))
            self._close(prefill, ref["y"][:-1])
            self._close(decode, ref["y"][-1:])
            self._close(cache, ref["cache"])
            from scripts.run_phase3a_r3_export import _save_references
            _save_references(bundle, shape, dict(prefill=ref["y"][:-1], decode=ref["y"][-1:],
                                                  latent_cache=ref["cache"]))
            checks = _named_tensor_checks(bundle.root / "model_references.npz", outputs, outputs)
            self.assertEqual(set(checks), {"prefill", "decode", "latent_cache"})
            self.assertTrue(all(v["max_abs_err_vs_model"] < 1e-10 for v in checks.values()))
            self.assertEqual(set(bundle.manifest["tensor_output_max_abs"]), set(checks))
            corrupt = [y.copy() for y in outputs]
            corrupt[-1][0] += 1
            checked = _named_tensor_checks(bundle.root / "model_references.npz", corrupt, outputs)
            self.assertFalse(checked["latent_cache"]["original_ckks_tol_pass"])
        original, optimized = records
        self.assertLess(optimized["rot_key_count"], original["rot_key_count"])
        self.assertLessEqual(optimized["max_depth"], original["max_depth"])
        report = rotation_report()
        self.assertLessEqual(report["unique_rot_keys"], 120)
        keys = {k for src in report["sources"].values() for k in src["steps"]}
        self.assertEqual(len(keys), report["unique_rot_keys"])
        self.assertEqual(sum(src["rotations"] for src in report["sources"].values()), report["rotations"])
        for step, (a, b) in report["substitutions"].items():
            self.assertTrue(a in keys and b in keys and int(step) not in keys)
            self.assertEqual((int(step) - a - b) % 32768, 0)

    def test_hetero_plan_and_mcp_new_kinds(self):
        server = ArrangerMCPServer(allowed_roots=[self.root])

        def request(args):
            with (patch("numpy.load", side_effect=AssertionError("unexpected cache read")),
                  patch("arranger.hetero_frontend.export_callable", side_effect=AssertionError("unexpected export"))):
                return server.handle_request(dict(jsonrpc="2.0", id=1, method="tools/call",
                    params=dict(name="arranger_plan_hetero", arguments=args)))["result"]

        for kind, shape, opts in (("moe_parallel", MoEShape(16, 32, 16), dict(split_down=True)),
                                  ("moe_parallel", MoEShape(32, 32, 64), dict(split_down=False)),
                                  ("mla_hybrid", MLAShape(4, 64, 2), dict(compact_rotations=True))):
            args = dict(kind=kind, **vars(shape), **opts)
            plan = plan_hetero(**args)
            self.assertEqual(request(args)["structuredContent"], plan)
            b = self._export(kind, shape, **opts)
            fn, = b.manifest["functions"]
            ops = single_pass(b.module_path.read_text())["ops"]
            self.assertEqual(plan["max_depth"], fn["max_depth"])
            self.assertEqual(plan["unique_rot_keys"], len(set(fn["rot_steps"])))
            self.assertEqual(plan["cc"], ops.get("square", 0) + ops["mul"])
            self.assertEqual(plan["cp"], ops["mul_plain"])
            self.assertEqual(plan["rotations"], ops["rotate"])
            self.assertEqual(plan["recommended_profile"], "hefra_n16_single_128bit")
            self.assertEqual(plan["parameter_residency"], "resident")
            self.assertEqual(plan["evk_count"], fn["rot_key_count"] + 1)
            self.assertEqual(plan["estimated_evk_gib"], b.manifest["metadata"]["estimated_evk_gib"])
            self.assertGreater(plan["estimated_slab_gib"], 0)
        for kind in ("mla_hybrid", "moe_parallel"):
            plan = request(dict(kind=kind))["structuredContent"]
            self.assertEqual(plan["depth_with_extra"], 35)
            self.assertAlmostEqual(plan["estimated_evk_gib"], plan["evk_count"] * .46)
            self.assertLess(plan["estimated_parameter_gib"], 68)
        for args in (dict(kind="moe_parallel", n_experts=129), dict(kind="moe_parallel", hidden_dim=False),
                     dict(kind="moe_parallel", split_down=1), dict(kind="moe_parallel", ffn_dim=0),
                     dict(kind="mla_hybrid", t=33), dict(kind="mla_hybrid", d_rope=7),
                     dict(kind="mla_hybrid", compact_rotations="true"), dict(kind="mla_hybrid", weights={})):
            self.assertTrue(request(args)["isError"], args)

    def test_runner_auto_driver_reserve_guard(self):
        path = self.root / "device.toml"
        path.write_text('[[devices]]\nbackend = "cpu"\nlimits = { memory_bytes = 4096 }\n'
                        '[[devices]]\nbackend = "cuda"\nlimits = { memory_bytes = 85_899_345_920 }\n')
        budget = effective_parameter_budget_bytes
        self.assertEqual(DEFAULT_CUDA_AUTO_DRIVER_RESERVE_BYTES, 12 << 30)
        self.assertEqual(budget("cuda", "auto", None, path), 68 << 30)
        for value in (0, 64 << 30, 79 << 30):
            self.assertEqual(budget("cuda", "auto", value, path), value)
        for mode in ("streaming", "resident"):
            self.assertIsNone(budget("cuda", mode, None, path))
            self.assertEqual(budget("cuda", mode, 77, path), 77)
        self.assertIsNone(budget("cpu", "auto", None, path))
        path.write_text('[[devices]]\nbackend = "cuda"\n')
        self.assertIsNone(budget("cuda", "auto", None, path))
        path.write_text('[[devices]]\nbackend = "cuda"\nlimits = { memory_bytes = 4096 }\n')
        with self.assertRaises(ValueError):
            budget("cuda", "auto", None, path)

    def test_agent_ablation_and_paper_table_scripts(self):
        def cli(name, *args):
            with patch.object(sys, "argv", [name, *map(str, args)]):
                runpy.run_module("scripts." + name, run_name="__main__")

        with patch("arranger.llm.MultiModelLLMClient", side_effect=AssertionError("no live client")):
            cli("run_phase3a_agent_ablation", "--smoke", "--out-dir", self.root)
        summary = json.loads((self.root / "ablation_offline_summary.json").read_text())
        self.assertEqual((summary["api_calls"], summary["max_abs_diff"]), (0, 0))
        stages = ("A0_scalar_baseline", "A1_fast_mock", "A2_two_stage", "A3_warm_start")
        times = [summary["seconds"][s] for s in stages]
        self.assertTrue(all(a > b > 0 for a, b in zip(times, times[1:])), times)
        for row in summary["models"].values():
            self.assertTrue(row[stages[-1]]["warm_start_hit"])
            self.assertEqual(row[stages[-1]]["mock_calls"], 0)
            self.assertGreater(row[stages[2]]["early_rejections"], 0)
            self.assertGreater(row["predecessor_output_delta"], 0)
            self.assertTrue(all(row[s]["max_abs_diff"] == 0 for s in stages))
            self.assertTrue(all(v["verified"] and v["client"] == "stub" for v in row["A4_live_api"].values()))
        ev = self.root / "evidence"
        ev.mkdir()
        data = dict(model="moe_fixture", ring_degree=65536, depth=35, formal_security="128-bit-ternary",
                    steady_exec_ms_median=23.125, reserved_vram_bytes=3 << 30, max_abs_err=2e-8,
                    original_ckks_tol_pass=True, live_allocations=0, current_vram_bytes=0, validation_bytes_read=0)
        failed = dict(data, model="mla_fixture", original_ckks_tol_pass=False, max_abs_err=3e-5)
        (ev / "summary.json").write_text(json.dumps(dict(cases=[data, failed, dict(model="oom_case",
                                                       error="CUDA_ERROR_OUT_OF_MEMORY")])))
        out = self.root / "paper_tables.md"
        cli("build_paper_tables", "--evidence-dirs", ev, ev / "missing", "--out", out)
        md, tex = out.read_text(), out.with_suffix(".tex").read_text()
        for field in ("moe_fixture", "mla_fixture", "65536", "128-bit-ternary", "23.125", "3.000", "Max abs err",
                      "1/2", "Zero leaks", "OOM", "Orion", "DaCapo", "Hefra", "COPSE", "SilentWood",
                      "Mazzone'25", "CryptoGCN", "FESC"):
            self.assertIn(field, md)
        self.assertIn(r"\begin{longtable}", tex)
        self.assertIn(r"moe\_fixture", tex)


if __name__ == "__main__":
    unittest.main()
