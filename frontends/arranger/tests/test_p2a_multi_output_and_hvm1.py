"""Mac Tier 0 checks for P2A native multi-output exports and session timing."""

import ast
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hefra_arranger_bridge import export_callable, runner
from scripts import export_p1b_bert_base_l0 as p1b
from scripts import export_p2a_multi_output_bert_l0 as p2a


class P2ATests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_t1_multi_output_and_legacy_limit(self):
        def chain(backend, x):
            value = x
            for _ in range(8193):
                value = value + x
            return value, -x

        for name, fn, count in (("multi", chain, 8194), ("one", lambda b, x: -x, 1)):
            bundle = export_callable(fn, slots=8, n_inputs=1, output_dir=self.root / name,
                                     name=name, single_output_split=False)
            record, = bundle.manifest["functions"]
            multi = name == "multi"
            self.assertEqual(record["hvm1_checks"], {
                "single_output": not multi, "args_within_64": True, "ops_within_8192": not multi,
            })
            self.assertEqual(record["hvm1_limits"], {
                "multi_output": multi, "args_within_64": True, "outputs_within_64": True,
                "source_ops": count, "legacy_ops_within_8192": not multi,
            })
            tree = ast.parse(bundle.module_path.read_text())
            ret, = [n.value for n in ast.walk(tree) if isinstance(n, ast.Return)]
            self.assertIsInstance(ret, ast.Tuple if multi else ast.Name)
            if multi:
                self.assertEqual([n.id for n in ret.elts], ["v8192", "v8193"])
                self.assertIn("return (v8192, v8193)", bundle.module_path.read_text())

    def test_t2_multi_output_timing_and_cli(self):
        argv = ["--mode", "cuda", "--export-dir", "in", "--artifact-root", "out", "--target-toml", "gpu"]
        with patch.object(runner, "run_exported_stage2_cuda", return_value={}) as run, redirect_stdout(io.StringIO()):
            runner.main(argv)
            self.assertNotIn("session_mode", run.call_args.kwargs)
            runner.main(argv + ["--session-mode", "persistent"])
            self.assertEqual(run.call_args.kwargs["session_mode"], "persistent")
        with self.assertRaises(ValueError):
            runner.run_exported_stage2_cuda("in", "out", target_toml="gpu", session_mode="bad")

        bundle = export_callable(lambda b, x: (-(-x), -x), slots=8, n_inputs=1, name="pair", output_dir=self.root, input_bound=8.0)
        x = np.arange(8, dtype=float)
        np.savez(self.root / "inputs.npz", x0=x)
        np.savez(self.root / "reference_tensor.npz", tensor_shape=[2, 8], slot_indices=[np.arange(8)[None]] * 2,
                 token_starts=[0, 1], feature_starts=[0, 0], y_exact=[x, -x])
        p = dict(ncomp=2, basis=[5, 7], scale_bits=4)
        q = dict(ncomp=2, basis=[5], scale_bits=3)
        artifact = SimpleNamespace(context={}, manifest={"evks": [], "interface": {"inputs": [p], "outputs": [p, q]}})
        client = Mock()
        client.provision_evks.return_value = ({}, {})
        client.encrypt.return_value = [0] * 64
        client.decrypt.side_effect = lambda words, basis, scale, ncomp: words[:8]
        vectors = (x.tolist() + [0] * 56, (-x).tolist() + [0] * 24)

        def snapshot(t):
            return SimpleNamespace(execution_ns=t * 1000000, end_to_end_ns=t * 2000000,
                                   h2d_bytes=t * 11, d2h_bytes=t * 7, reserved_vram_bytes=4096,
                                   live_allocations=0, current_vram_bytes=0, validation_bytes_read=0)

        rt = Mock(CUDA_ASYNC_BUILTINS=("hal.download_results",))
        rt.run_cuda_bundle.side_effect = [(vectors, snapshot(t)) for t in (99, 2, 4)]
        rt.run_cpu_bundle.return_value = (vectors, None, snapshot(1))
        rt._RESIDUES = {"u64": (2, "Q")}
        rt._attach_mounts.return_value = (0, (4096,), 1, 0, 1, 16, (512, 256))
        rt._session.return_value = nullcontext("session")
        rt._inspect.side_effect = [snapshot(t) for t in (0, 0, 99, 99, 101, 101, 105, 105)]
        modules = {
            "benchmarks._ckks_client": SimpleNamespace(CkksClient=Mock(return_value=client), context_spec_dict=dict),
            "benchmarks._native_dsl_engine": SimpleNamespace(make_benchmark_context=Mock(return_value=(None, None))),
            "benchmarks._single_track_driver": SimpleNamespace(FORMATS={"single": "u64"}, CPU_BUILTINS=rt.CUDA_ASYNC_BUILTINS),
            "hefra.hw": SimpleNamespace(load_query=Mock()),
            "hefra.stage1.native": SimpleNamespace(compile_stage1=Mock(return_value=artifact), scale_from_bits=float),
            "hefra.stage2.native": SimpleNamespace(compile_stage2=Mock()),
            "hefra.stage2": SimpleNamespace(_native_runtime=rt),
            "hefra.stage2._native_runtime": rt,
        }
        (self.root / "pair").mkdir()
        (self.root / "pair/model.hefra").touch()
        args = dict(export_dir=self.root, artifact_root=self.root)
        with (patch.dict(sys.modules, modules), patch.object(sys, "platform", "linux"),
              patch.object(runner, "_load_exported_module", return_value=(Mock(), bundle.manifest)),
              patch.object(runner, "_invoke_cuda", return_value=vectors) as invoke):
            for mode in ("reopen", "persistent"):
                report = runner.run_exported_stage2_cuda(**args, target_toml="gpu", runtime_lib=__file__,
                                                         session_mode=mode, warmup=1, runs=2)
                row = report["functions"]["pair"]
                self.assertEqual(row["steady_exec_ms_runs"], [2, 4])
                self.assertEqual(row["steady_end_to_end_ms_runs"], [4, 8])
                self.assertEqual((row["steady_exec_ms_median"], row["exec_ms_median"]), (3, 6))
                self.assertEqual((row["h2d_bytes_runs"], row["d2h_bytes_runs"]), ([22, 44], [14, 28]))
                self.assertTrue(report["all_original_ckks_tol_pass"])
                self.assertEqual(report["tensor_check"]["tensor_max_abs_err_vs_approx"], 0)
                self.assertEqual([o["words"] for o in row["per_output"]], [64, 32])
                self.assertEqual(client.decrypt.call_args.args[1:], ((5,), 3.0))
            self.assertEqual(rt.run_cuda_bundle.call_args.kwargs["output_words"], (64, 32))
            self.assertEqual(rt.run_cuda_bundle.call_count, 3)
            self.assertEqual(invoke.call_count, 3)
            rt._session.assert_called_once()
            rt._library.return_value.hefra_session_close.assert_called_once_with("session")
            vectors[1][0] = 1.01e-5
            report = runner.run_exported_stage2_cpu(**args)
            self.assertEqual(rt.run_cpu_bundle.call_args.kwargs["output_words"], (64, 32))
            self.assertFalse(report["tensor_check"]["tensor_original_ckks_tol_pass_vs_approx"])
            self.assertFalse(report["all_original_ckks_tol_pass"])
            self.assertEqual([o["original_ckks_tol_pass"] for o in report["functions"]["pair"]["per_output"]],
                             [True, False])

    def _fixture(self, name, expected):
        stats = p2a.export_fixture(self.root, name)
        manifest = json.loads((self.root / name / "layout_manifest.json").read_text())
        record, = manifest["functions"]
        self.assertFalse(manifest["single_output_split"])
        self.assertEqual((manifest["slots"], manifest["ring_degree"]), (32768, 65536))
        self.assertEqual((manifest["total_inputs"], manifest["total_outputs"], record["op_count"],
                          record["rot_key_count"], record["max_depth"]), expected)
        self.assertEqual(record["output_indices"], list(range(expected[1])))
        self.assertEqual(record["hvm1_limits"]["legacy_ops_within_8192"], expected[2] <= 8192)
        self.assertEqual(manifest["stats"]["counts"]["boot"], 0)
        for key in ("slot_max_abs_diff_vs_mock", "slot_max_abs_diff_vs_numpy",
                    "mock_tensor_max_abs_diff_vs_numpy", "tensor_max_abs_diff_vs_approx"):
            self.assertLessEqual(stats[key], 1e-12)
        return stats

    def test_t3_p1b_weights_inputs_and_references(self):
        with patch.object(p1b, "export_ptdsl_program", wraps=p1b.export_ptdsl_program) as old:
            p1b.export_fixtures(self.root)
        for call, (prev, name, expected) in zip(old.call_args_list, (
            (p1b.LINEAR, p2a.LINEAR, (6, 6, 9348, 22, 1)),
            (p1b.RES_LN, p2a.RES_LN, (12, 6, 122, 7, 8)),
        ), strict=True):
            with patch.object(p2a, "export_ptdsl_program", wraps=p2a.export_ptdsl_program) as new:
                self._fixture(name, expected)
            self.assertEqual(call.args[1].keys(), new.call_args.args[1].keys())
            for key, weight in call.args[1].items():
                np.testing.assert_array_equal(weight, new.call_args.args[1][key])
            for filename in ("inputs.npz", "reference_tensor.npz"):
                with np.load(self.root / prev / filename) as a, np.load(self.root / name / filename) as b:
                    self.assertEqual(set(a.files), set(b.files))
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])

    def test_t4_dense_three_outputs(self):
        for name, expected in ((p2a.DENSE_LINEAR, (3, 3, 4698, 30, 1)), (p2a.DENSE_RES_LN, (6, 3, 102, 8, 8))):
            self.assertEqual(self._fixture(name, expected)["gap"], 256)

    def test_t5_full_ffn1024(self):
        stats = self._fixture(p2a.FFN, (3, 3, 12670, 30, 8))
        self.assertGreater(stats["activation_min"], -12.0)
        self.assertLess(stats["activation_max"], 12.0)


if __name__ == "__main__":
    unittest.main()
