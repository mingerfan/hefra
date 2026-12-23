"""Unit tests for hefra@8c7c62f Q43 real_projection bootstrap and resident/slab/fusion bridge wiring."""

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

BRIDGE_ROOT = Path(__file__).resolve().parents[1]
if str(BRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(BRIDGE_ROOT))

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

    def test_t5_bootstrap_requires_explicit_research_and_rejects_implicit_k12(self):
        fake_bench_engine = SimpleNamespace(make_benchmark_context=lambda *a, **k: (object(), object()))
        fake_s1 = SimpleNamespace(Profile=lambda **k: SimpleNamespace(**k))
        fake_wide = SimpleNamespace(context=lambda name: SimpleNamespace(name=name))
        fake_c2s = SimpleNamespace(TripleDouble=lambda: "TripleDouble()")
        fake_modules = {
            "benchmarks": SimpleNamespace(),
            "benchmarks._native_dsl_engine": fake_bench_engine,
            "benchmarks.ckks_bootstrap": SimpleNamespace(wide=fake_wide),
            "benchmarks.ckks_bootstrap.c2s_layer0_double_region": fake_c2s,
            "hefra": SimpleNamespace(),
            "hefra.stage1": SimpleNamespace(),
            "hefra.stage1.native": fake_s1,
        }
        with patch.dict(sys.modules, fake_modules):
            # bootstrap_count=1 with allow_research=False must fail rather than escalate.
            with self.assertRaisesRegex(ValueError, "allow_research=True"):
                runner._resolve_stage1_context_and_options(
                    N=65536,
                    fn_rec={"max_depth": 4, "bootstrap_count": 1},
                    catalog="single",
                    security_profile="128-bit-ternary",
                    extra_depth=1,
                    allow_research=False,
                )
            # Explicit bootstrap_mode with allow_research=False must also fail.
            with self.assertRaisesRegex(ValueError, "allow_research=True"):
                runner._resolve_stage1_context_and_options(
                    N=65536,
                    fn_rec={"max_depth": 4, "bootstrap_count": 1},
                    catalog="single",
                    security_profile="128-bit-ternary",
                    extra_depth=1,
                    bootstrap_mode="q43_real_k17",
                    allow_research=False,
                )
            # K12 without explicit bootstrap_passes must never silently select K17.
            with self.assertRaisesRegex(ValueError, "q43_real_k12"):
                runner._resolve_stage1_context_and_options(
                    N=65536,
                    fn_rec={"max_depth": 4, "bootstrap_count": 1},
                    catalog="single",
                    security_profile="128-bit-ternary",
                    extra_depth=1,
                    bootstrap_mode="q43_real_k12",
                    allow_research=True,
                )
            # K17 with explicit allow_research=True succeeds and reports s2c_q43_real_k17.
            _, _, s1_opts, eff_research, eff_mode, tpl = runner._resolve_stage1_context_and_options(
                N=65536,
                fn_rec={"max_depth": 4, "bootstrap_count": 1},
                catalog="single",
                security_profile="128-bit-ternary",
                extra_depth=1,
                bootstrap_mode="q43_real_k17",
                allow_research=True,
            )
            self.assertTrue(eff_research)
            self.assertTrue(s1_opts["allow_research"])
            self.assertEqual(eff_mode, "q43_real_k17")
            self.assertEqual(tpl, "s2c_q43_real_k17")

    def test_t6_cuda_verifies_every_measured_run_and_cli_fails_on_bad_run_or_tensor(self):
        slots = 8
        x = np.linspace(-0.2, 0.2, slots, dtype=np.float64)

        def fn(backend, ct):
            return ct * 2.0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = exporter.export_callable(fn, slots=slots, n_inputs=1, output_dir=root / "exp", name="scale2")
            np.savez(bundle.root / "inputs.npz", x0=x)
            ref_y = 2.0 * x
            target_toml = root / "target.toml"
            target_toml.write_text("[limits]\nmemory_bytes = 85899345920\n", encoding="utf-8")

            def _make_fake_env(run_outputs, *, tensor_offset=0.0):
                if tensor_offset != 0.0:
                    np.savez(
                        bundle.root / "reference_tensor.npz",
                        slot_indices=np.arange(slots, dtype=np.int64).reshape(1, 1, slots),
                        token_starts=np.array([0], dtype=np.int64),
                        feature_starts=np.array([0], dtype=np.int64),
                        tensor_shape=np.array([1, slots], dtype=np.int64),
                        y_exact=(ref_y + tensor_offset).reshape(1, slots),
                        y_approx=(ref_y + tensor_offset).reshape(1, slots),
                    )
                elif (bundle.root / "reference_tensor.npz").exists():
                    (bundle.root / "reference_tensor.npz").unlink()

                call_idx = {"n": 0}
                port = {"basis": [0], "scale_bits": 40, "ncomp": 2}

                class FakeClient:
                    def __init__(self, *a, **k):
                        pass

                    def provision_evks(self, evks, evk_dir, workers=1):
                        return {}, {}

                    def encrypt(self, vec, basis, scale, nonce=0):
                        return np.asarray(vec, dtype=np.float64)

                    def decrypt(self, vec, basis, scale, ncomp=2):
                        return np.asarray(vec, dtype=np.complex128)

                def fake_info():
                    return SimpleNamespace(
                        live_allocations=0,
                        current_vram_bytes=0,
                        validation_bytes_read=0,
                        reserved_vram_bytes=1024,
                        execution_ns=1_000_000,
                        end_to_end_ns=1_500_000,
                        h2d_bytes=64,
                        d2h_bytes=64,
                    )

                def fake_compile_s1(fn_obj, dest, **k):
                    Path(dest).mkdir(parents=True, exist_ok=True)
                    return SimpleNamespace(
                        root=Path(dest),
                        context=SimpleNamespace(),
                        module=None,
                        manifest={"evks": [], "interface": {"inputs": [port], "outputs": [port]}, "numerical_status": "Verified"},
                    )

                def fake_compile_s2(s1_dir, bundle_path, **k):
                    Path(bundle_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(bundle_path).write_bytes(b"HFR0")

                def fake_run_cuda(path, *inputs, **opts):
                    idx = call_idx["n"]
                    call_idx["n"] += 1
                    return run_outputs[idx], fake_info()

                def fake_run_cpu(path, *inputs, **opts):
                    return run_outputs[0], None, fake_info()

                return {
                    "benchmarks": SimpleNamespace(),
                    "benchmarks._native_dsl_engine": SimpleNamespace(make_benchmark_context=lambda *a, **k: (object(), object())),
                    "benchmarks._ckks_client": SimpleNamespace(CkksClient=FakeClient, context_spec_dict=lambda c: {}),
                    "benchmarks._single_track_driver": SimpleNamespace(CPU_BUILTINS=(), FORMATS={"single": "canonical_u64_le"}),
                    "hefra": SimpleNamespace(),
                    "hefra.dsl": SimpleNamespace(),
                    "hefra.dsl.native": SimpleNamespace(
                        Ciphertext=object,
                        fhe=SimpleNamespace(),
                        fhe_func=lambda *a, **k: (lambda f: f),
                    ),
                    "hefra.hw": SimpleNamespace(load_query=lambda p: SimpleNamespace()),
                    "hefra.stage1": SimpleNamespace(),
                    "hefra.stage1.native": SimpleNamespace(compile_stage1=fake_compile_s1, scale_from_bits=lambda b: float(1 << b)),
                    "hefra.stage2": SimpleNamespace(),
                    "hefra.stage2.native": SimpleNamespace(compile_stage2=fake_compile_s2),
                    "hefra.stage2._native_runtime": SimpleNamespace(
                        CUDA_ASYNC_BUILTINS=(),
                        run_cuda_bundle=fake_run_cuda,
                        run_cpu_bundle=fake_run_cpu,
                    ),
                }

            # 1) CUDA reopen: 4 bad runs + 1 good last run MUST fail overall acceptance.
            bad_then_good = [ref_y + 1.0, ref_y + 1.0, ref_y + 1.0, ref_y + 1.0, ref_y]
            with (patch.dict(sys.modules, _make_fake_env(bad_then_good)), patch.object(runner.sys, "platform", "linux")):
                summary = runner.run_exported_stage2_cuda(
                    bundle.root,
                    root / "art_reopen",
                    target_toml=target_toml,
                    warmup=0,
                    runs=5,
                    session_mode="reopen",
                )
            fn_res = summary["functions"]["scale2"]
            self.assertEqual(fn_res["runs_verified"], 5)
            self.assertFalse(fn_res["all_runs_original_ckks_tol_pass"])
            self.assertFalse(fn_res["original_ckks_tol_pass"])
            self.assertGreater(fn_res["max_abs_err"], 0.9)
            self.assertFalse(summary["all_original_ckks_tol_pass"])
            self.assertFalse(summary["overall_acceptance_pass"])

            # 2) CUDA persistent: 4 bad runs + 1 good last run MUST also fail overall acceptance.
            fake_closed = SimpleNamespace(
                live_allocations=0, current_vram_bytes=0, validation_bytes_read=0, reserved_vram_bytes=2048,
            )
            fake_samples = [(1.0, 1.5, 64, 64)] * 5
            with (
                patch.dict(sys.modules, _make_fake_env(bad_then_good)),
                patch.object(runner.sys, "platform", "linux"),
                patch.object(runner, "_persistent_cuda", return_value=(bad_then_good, fake_closed, fake_samples)),
            ):
                summary_p = runner.run_exported_stage2_cuda(
                    bundle.root,
                    root / "art_persist",
                    target_toml=target_toml,
                    warmup=0,
                    runs=5,
                    session_mode="persistent",
                )
            self.assertEqual(summary_p["functions"]["scale2"]["runs_verified"], 5)
            self.assertFalse(summary_p["functions"]["scale2"]["original_ckks_tol_pass"])
            self.assertFalse(summary_p["overall_acceptance_pass"])

            # 3) CPU with exact slot parity but offset reference_tensor.npz MUST set overall_acceptance_pass=False and exit 1.
            with (
                patch.dict(sys.modules, _make_fake_env([ref_y], tensor_offset=1.0)),
                patch.object(runner.sys, "platform", "linux"),
                patch("sys.stdout", new_callable=io.StringIO) as out_buf,
            ):
                rc = runner.main(["--export-dir", str(bundle.root), "--artifact-root", str(root / "art_cpu"), "--mode", "cpu"])
            cli_summary = json.loads(out_buf.getvalue())
            self.assertTrue(cli_summary["all_original_ckks_tol_pass"])
            self.assertFalse(cli_summary["tensor_check"]["tensor_original_ckks_tol_pass_vs_approx"])
            self.assertFalse(cli_summary["tensor_check_pass"])
            self.assertFalse(cli_summary["overall_acceptance_pass"])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
