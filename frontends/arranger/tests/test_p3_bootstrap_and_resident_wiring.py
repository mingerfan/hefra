"""Unit tests for hefra@8c7c62f Q43 real_projection bootstrap and resident/slab/fusion bridge wiring."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

BRIDGE_ROOT = Path(__file__).resolve().parents[1]
ARRANGER_SCRIPTS = Path("/Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts")
for p in (BRIDGE_ROOT, ARRANGER_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hefra_arranger_bridge import exporter, runner
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module


class P3BootstrapAndResidentWiringTests(unittest.TestCase):
    def test_t1_real_projection_bootstrap_export_and_sim_parity(self):
        rng = np.random.default_rng(7)
        slots = 64
        w = rng.uniform(-0.2, 0.2, size=slots)
        x = rng.uniform(-0.4, 0.4, size=slots)

        def fn(backend, ct):
            h = ct * backend.const(w)
            r = h.bootstrap()
            return r + backend.const(np.full(slots, 0.1))

        port = "!fhe.ct<ctx=@ctx0, keyset=@ks0, level=4, ncomp=2, scale=1.09951162777600000e+12:f64>"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = exporter.export_callable(
                fn,
                slots=slots,
                n_inputs=1,
                output_dir=Path(tmp) / "boot_demo",
                name="boot_demo",
                allow_bootstrap=True,
                bootstrap_target_level=21,
                bootstrap_real_projection=True,
                input_bound=0.5,
                input_types={"x0": port},
            )
            src = bundle.module_path.read_text(encoding="utf-8")
            self.assertIn("fhe.bootstrap(v0, target_level=21, real_projection=True)", src)
            self.assertIn("input_types={'x0':", src)
            fn_rec = bundle.manifest["functions"][0]
            self.assertEqual(fn_rec["bootstrap_count"], 1)
            self.assertTrue(fn_rec["bootstrap_real_projection"])

            outs, stats = evaluate_exported_module(bundle.root, [x])
            expected = x * w + 0.1
            self.assertEqual(len(outs), 1)
            self.assertLessEqual(float(np.max(np.abs(outs[0] - expected))), 1e-15)
            self.assertEqual(stats["boot_demo"]["ops"].get("bootstrap"), 1)

    def test_t2_runner_stage1_stage2_8c7c62f_option_signatures(self):
        cuda_sig = inspect.signature(runner.run_exported_stage2_cuda)
        for param in (
            "bootstrap_mode",
            "bootstrap_passes",
            "evk_storage",
            "region_candidates",
            "allow_research",
            "parameter_residency",
            "parameter_budget_bytes",
            "pack_slabs",
            "async_queues",
            "stage2_fusions",
            "stage1_cache_dir",
            "stage2_cache_dir",
        ):
            self.assertIn(param, cuda_sig.parameters)

        s1_sig = inspect.signature(runner.compile_exported_stage1)
        for param in ("bootstrap_mode", "bootstrap_passes", "evk_storage", "region_candidates", "allow_research"):
            self.assertIn(param, s1_sig.parameters)

        with self.assertRaises(ValueError):
            runner.run_exported_stage2_cuda(
                "/nonexistent",
                "/nonexistent",
                target_toml="/nonexistent",
                parameter_residency="invalid_mode",
            )

    def test_t3_subtree_linear_only_lazy_rescale_preserves_linear_and_skips_poly(self):
        rng = np.random.default_rng(19)
        slots = 64
        w0, w1, w2 = [rng.uniform(-0.2, 0.2, size=slots) for _ in range(3)]
        c1, c2 = rng.uniform(-0.2, 0.2, size=slots), rng.uniform(-0.2, 0.2, size=slots)
        x = rng.uniform(-0.4, 0.4, size=slots)

        def linear_then_poly(backend, ct):
            # Linear BSGS-like sum (3 mul_plain on rotations of same base ct -> SHOULD be deferred)
            h = ct * backend.const(w0) + ct.rotate(1) * backend.const(w1) + ct.rotate(2) * backend.const(w2)
            # Same-depth polynomial sum combining two distinct mul_cc powers (p1, p2 both at depth=2 -> SHOULD stay eager)
            p1 = h * h
            p2 = (h + backend.const(np.full(slots, 0.2))) * h
            return p1 * backend.const(c1) + p2 * backend.const(c2)

        with tempfile.TemporaryDirectory() as tmp:
            b_all = exporter.export_callable(
                linear_then_poly, slots=slots, n_inputs=1,
                output_dir=Path(tmp) / "all", name="m_all",
                lazy_rescale=True, lazy_rescale_mode="all",
            )
            b_lin = exporter.export_callable(
                linear_then_poly, slots=slots, n_inputs=1,
                output_dir=Path(tmp) / "lin", name="m_lin",
                lazy_rescale=True, lazy_rescale_mode="linear_only",
            )
            st_all = b_all.manifest["functions"][0]["lazy_rescale"]
            st_lin = b_lin.manifest["functions"][0]["lazy_rescale"]
            self.assertEqual(st_all["rescale_roots"], 2)
            self.assertEqual(st_lin["mode"], "linear_only")
            self.assertEqual(st_lin["rescale_roots"], 1)
            self.assertEqual(st_lin["deferred_mul_plain_count"], 3)
            self.assertEqual(st_lin["skipped_poly_trees"], 1)

            y_all, _ = evaluate_exported_module(b_all.root, [x])
            y_lin, _ = evaluate_exported_module(b_lin.root, [x])
            self.assertLessEqual(float(np.max(np.abs(y_all[0] - y_lin[0]))), 1e-15)

    def test_t4_lazy_rescale_stops_before_diamond_fold_sum(self):
        rng = np.random.default_rng(29)
        slots = 64
        w0, w1, w2 = [rng.uniform(-0.2, 0.2, size=slots) for _ in range(3)]
        x = rng.uniform(-0.4, 0.4, size=slots)

        def bsgs_then_fold(backend, ct):
            # Strict single-use BSGS sum tree (3 mul_plain) followed by diamond fold-sum s + rot(s, 4)
            s = ct * backend.const(w0) + ct.rotate(1) * backend.const(w1) + ct.rotate(2) * backend.const(w2)
            folded = s + s.rotate(4)
            return folded + folded.rotate(8)

        with tempfile.TemporaryDirectory() as tmp:
            b = exporter.export_callable(
                bsgs_then_fold, slots=slots, n_inputs=1,
                output_dir=Path(tmp) / "fold", name="m_fold",
                lazy_rescale=True, lazy_rescale_mode="linear_only",
            )
            st = b.manifest["functions"][0]["lazy_rescale"]
            self.assertEqual(st["rescale_roots"], 1)
            self.assertEqual(st["deferred_mul_plain_count"], 3)
            src = b.module_path.read_text(encoding="utf-8")
            # rescale_next must happen BEFORE the diamond fold (rotate by 4/8) so Hefra Stage 1 propagates cleanly.
            self.assertLess(src.index("fhe.rescale_next("), src.index("fhe.rotate(" + src.split("fhe.rescale_next(")[1].split(")")[0] + "_rs, 4)"))
            y, _ = evaluate_exported_module(b.root, [x])
            self.assertTrue(np.isfinite(y[0]).all())


if __name__ == "__main__":
    unittest.main()
