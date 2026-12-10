"""Mac tests for the CUDA interface and the two deterministic full-size fixtures."""

from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from hefra_arranger_bridge import runner
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _load_export_fixtures():
    script = ROOT / "scripts" / "export_p1b_bert_base_l0.py"
    spec = importlib.util.spec_from_file_location("_p1b_export_script", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.export_fixtures


class P1BCudaAndFixtureTests(unittest.TestCase):
    def test_t1_load_inputs_fallback_and_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            expected = np.random.default_rng(42).uniform(-0.5, 0.5, size=(2, 8))
            np.testing.assert_array_equal(runner._load_inputs(path, 8, 2, 42), expected)
            x0, x1 = np.arange(8, dtype=np.float64), np.ones(8, dtype=np.float64)
            fixture = path / "inputs.npz"
            np.savez(fixture, x1=x1, x0=x0)
            np.testing.assert_array_equal(runner._load_inputs(path, 8, 2, 42), [x0, x1])
            for arrays in ({"x0": x0}, {"x0": x0, "x1": x1.reshape(1, 8)}, {"x0": x0, "x1": x1.astype("f4")}):
                with self.subTest(arrays=arrays):
                    np.savez(fixture, **arrays)
                    with self.assertRaises(ValueError):
                        runner._load_inputs(path, 8, 2, 42)

    def test_t2_cuda_platform_guard_and_cli(self):
        with patch.object(runner.sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "requires Linux"):
                runner.run_exported_stage2_cuda("model", "output", target_toml="target.toml")
        stdout = io.StringIO()
        with patch.object(runner, "run_exported_stage2_cuda", return_value={"mode": "cuda"}) as run:
            with redirect_stdout(stdout):
                code = runner.main([
                    "--mode", "cuda", "--export-dir", "model", "--artifact-root", "output",
                    "--target-toml", "target.toml", "--runtime-lib", "libhefra_runtime.so",
                    "--warmup", "1", "--runs", "3",
                ])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"mode": "cuda"})
        run.assert_called_once_with(
            "model", "output", target_toml=Path("target.toml"), runtime_lib="libhefra_runtime.so",
            catalog="single", security_profile="128-bit-ternary", extra_depth=1, seed=0,
            encode_route="auto", warmup=1, runs=3,
        )

    def test_t3_full_size_exports_and_tensor_reference(self):
        cases = (
            ("bert_base_l0_linear768_128bit", 6, (1633, 769, 22, 1)),
            ("bert_base_l0_res_ln2_128bit", 12, (102, 22, 7, 8)),
        )
        with ExitStack() as stack:
            if all((EXAMPLES / name / "layout_manifest.json").is_file() for name, _, _ in cases):
                base_dir = EXAMPLES
            else:
                base_dir = Path(stack.enter_context(TemporaryDirectory()))
                _load_export_fixtures()(base_dir)
            for name, total_inputs, expected in cases:
                with self.subTest(name=name):
                    root = base_dir / name
                    manifest = json.loads((root / "layout_manifest.json").read_text())
                    self.assertEqual((manifest["ring_degree"], manifest["total_inputs"]), (65536, total_inputs))
                    self.assertEqual(len(manifest["functions"]), 6)
                    for record in manifest["functions"]:
                        self.assertEqual(record["hvm1_checks"], dict.fromkeys(
                            ("single_output", "args_within_64", "ops_within_8192"), True,
                        ))
                        self.assertEqual(tuple(record[k] for k in (
                            "op_count", "const_count", "rot_key_count", "max_depth",
                        )), expected)
                    inputs = runner._load_inputs(root, 32768, total_inputs, 0)
                    outputs, _ = evaluate_exported_module(root, inputs)
                    ref_file = root / "reference_tensor.npz"
                    check = runner._tensor_check(ref_file, outputs)
                    self.assertLessEqual(check["tensor_max_abs_err_vs_approx"], 1e-12)
                    with np.load(ref_file, allow_pickle=False) as fixture:
                        self.assertEqual(tuple(fixture["tensor_shape"]), (128, 768))
                        if total_inputs == 6:
                            np.testing.assert_array_equal(fixture["y_exact"], fixture["y_approx"])
                        else:
                            residual = runner._unpack_tensor(inputs[:6], fixture) + runner._unpack_tensor(inputs[6:], fixture)
                            variance = residual.var(axis=1)
                            self.assertTrue(np.all((variance >= 0.7) & (variance <= 1.3)))
