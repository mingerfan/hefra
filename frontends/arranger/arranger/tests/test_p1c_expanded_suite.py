"""Offline Phase 1C acceptance, including the exact inputs consumed by the CUDA driver."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from arranger.crypto_params import get_crypto_profile
from arranger.dsl.ir import canonical
from arranger.dsl.parser import parse
from arranger.kernels.layout import layout_from_record
from arranger.lower import decode_outputs, pack_inputs
from arranger.tests.test_p1ab_ops_and_fast_agent import _single_pass
from hefra_arranger_bridge import evaluate_exported_module
from hefra_arranger_bridge.runner import _load_inputs
from scripts import run_phase1c_batch_export as suite


NAMES = (
    "c01_swiglu_ffn", "c02_geglu_ffn", "c03_preln_resmlp", "c04_rmsnorm_swiglu_l0",
    "c04_rmsnorm_swiglu_l1", "c05_wide_and_deep_poly", "c06_mobilenet_dw_hardswish",
    "c07_resnet18_basic_block", "c08_bert_l0_ffn_geglu_slice",
)


class Phase1C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.bundles = cls.root/"bundles"
        # Share one export and the original PyTorch fixtures across the checks.
        cls.cases = {c.name: c for c in suite.cases()}
        with (patch.object(suite, "cases", return_value=cls.cases.values()),
              patch("arranger.llm.MultiModelLLMClient", side_effect=AssertionError("unexpected live client")),
              patch.object(suite.agent_tools, "validate", wraps=suite.agent_tools.validate) as validate,
              redirect_stdout(StringIO())):
            suite.run_suite(cls.root)
        cls.screened = sum(bool(call.kwargs.get("two_stage_screen")) for call in validate.call_args_list)
        cls.summary = json.loads((cls.root/"p1c_offline_summary.json").read_text())
        cls.models = cls.summary["models"]
        cls.batch = json.loads((cls.bundles/"a800_batch_manifest.json").read_text())

    def test_t1_all_8_phase1c_models_export_sim_parity_and_single_pass_prop(self):
        self.assertEqual(tuple(self.models), NAMES)
        self.assertEqual(self.summary["count"], 9)
        self.assertEqual(self.summary["api_calls"], 0)
        self.assertFalse((self.root/"llm_calls.jsonl").exists())
        self.assertEqual(self.screened, len(NAMES))
        for name, row in self.models.items():
            with self.subTest(name=name):
                profile = get_crypto_profile(row["crypto_profile"])
                self.assertEqual(profile.name, "hefra_n16_single_128bit")
                self.assertTrue(profile.is_128bit_compliant and row["budget_ok"])
                self.assertFalse(profile.supports_boot)
                self.assertEqual((row["boots_pred"], row["bootstrap_count"]), (0, 0))
                self.assertLessEqual(row["max_depth"]+1, profile.max_mult_depth)
                self.assertEqual(row["exact_agreement_pct"], 100.)
                self.assertEqual(row["approx_agreement_pct"], 100.)
                self.assertTrue(row["agent"]["confirm_passed"])
                self.assertLessEqual(row["agent"]["confirm_max_u"], 0.90)
                self.assertLessEqual(row["exact_max_abs_diff"], 1e-12)
                self.assertTrue(np.isfinite(row["rel_l2"]))
                self.assertLessEqual(row["sim_hefra_max_abs_diff"], 1e-11)
                self.assertEqual(row["sim_samples"], len(self.cases[name].confirm))
                self.assertEqual(row["broken"], 0)
                lazy = row["lazy_rescale"]
                self.assertEqual((lazy["enabled"], lazy["mode"]), (True, "linear_only"))
                self.assertTrue(row["rotation_hoisting"]["enabled"])
                source = (self.bundles/name/f"{name}.py").read_text()
                self.assertIn('@fhe_func(scheme="ckks"', source)
                self.assertNotIn("fhe.bootstrap(", source)
                # Cross-check with the pre-existing Phase 1A propagation replay.
                roots, deferred, broken = _single_pass(source)
                self.assertGreater(roots, 0)
                self.assertEqual((roots, deferred, broken),
                                 (lazy["rescale_roots"], lazy["deferred_mul_plain_count"], 0))
        programs = [parse(self.models[name]["program"]) for name in NAMES]
        self.assertEqual([p.params[0].shape for p in programs],
                         [(1, 32)]*6 + [(1, 4, 8, 8)]*2 + [(1, 64)])
        self.assertEqual([op.attrs["fn"] for p in programs for op in p.ops if op.kind == "act"],
                         ["silu", "gelu_tanh", "gelu", "silu", "silu", "relu", "hardswish",
                          "relu", "relu", "gelu_tanh"])
        self.assertEqual([op.attrs["groups"] for op in programs[6].ops if op.kind == "conv2d"], [4, 1])
        self.assertEqual([op.attrs["bn"] for op in programs[7].ops if op.kind == "conv2d"], ["bn1", "bn2"])
        data = self.models[suite.BERT]["provenance"]
        self.assertEqual(data["pretrained_cached"], self.summary["pretrained_cached"])
        if data["pretrained_cached"]:
            self.assertEqual(data["model_id"], "textattack/bert-base-uncased-SST-2")
            self.assertEqual((data["confirm_sample_reads"], data["report_sample_reads"]), (0, 0))
            self.assertEqual((data["calibration"], data["heldout"], data["confirmation"]),
                             ("train[0:64]", "train[256:268]", "train[268:276]"))
        else:
            self.assertEqual(data["source"], "deterministic_fallback")

    def test_t2_c04_isomorphic_layer_warm_start_zero_llm_call(self):
        cold, warm = (self.models[name] for name in (suite.L0, suite.L1))
        pair = self.summary["warm_start"]
        self.assertEqual((pair["client"], pair["cold_llm_calls"], pair["warm_llm_calls"]), ("dummy", 1, 0))
        self.assertGreater(pair["cold_seconds"], 0)
        self.assertGreater(pair["warm_seconds"], 0)
        self.assertFalse(cold["agent"]["warm_start_hit"])
        self.assertTrue(warm["agent"]["warm_start_hit"] and warm["agent"]["confirm_passed"])
        self.assertEqual(warm["agent"]["origin"], "warm_start")
        self.assertLessEqual(warm["sim_hefra_max_abs_diff"], 1e-11)
        cache, = json.loads((self.root/"warm_start_cache.json").read_text()).values()
        self.assertEqual(canonical(parse(cache["ptdsl"])), canonical(parse(warm["program"])))
        self.assertEqual(canonical(parse(cold["program"])), canonical(parse(warm["program"])))
        a, b = self.cases[suite.L0], self.cases[suite.L1]
        self.assertFalse(torch.equal(a.model.ffn.w_gate.weight, b.model.ffn.w_gate.weight))
        with torch.no_grad():
            np.testing.assert_allclose(b.confirm, a.model(torch.from_numpy(a.confirm)).numpy(),
                                       atol=1e-12, rtol=1e-12)

    def test_t3_batch_manifest_schema_ready_for_a800(self):
        self.assertEqual(tuple(item["name"] for item in self.batch), NAMES)
        for item in self.batch:
            name = item["name"]
            with self.subTest(name=name):
                root = self.bundles/name
                layout = json.loads((root/"layout_manifest.json").read_text())
                fn, = layout["functions"]
                profile = get_crypto_profile(item["crypto_profile"])
                self.assertEqual((item["catalog"], item["security_profile"]), ("single", "128-bit-ternary"))
                self.assertEqual((item["ring_degree"], item["slots"]), (profile.poly_degree, profile.slots))
                self.assertEqual((layout["ring_degree"], layout["slots"]), (profile.poly_degree, profile.slots))
                self.assertEqual((fn["name"], fn["max_depth"], fn["bootstrap_count"]),
                                 (name, item["max_depth"], 0))
                self.assertEqual(item["extra_depth"], 1)
                self.assertLessEqual(fn["max_depth"]+item["extra_depth"], {32768: 11, 65536: 28}[profile.poly_degree])
                self.assertEqual(len(list((root/"weights").glob("*.f64"))), fn["const_count"])
                self.assertGreater(fn["const_count"], 0)
                self.assertTrue((root/"inputs.npz").is_file())
                arrays = _load_inputs(root, layout["slots"], layout["total_inputs"], seed=42)
                case = self.cases[name]
                program = parse(self.models[name]["program"])
                expected = pack_inputs(program, [case.confirm[:1]])
                for got, want in zip(arrays, expected, strict=True):
                    self.assertEqual(got.shape, (profile.slots,))
                    self.assertTrue(np.isfinite(got).all())
                    self.assertLessEqual(float(np.abs(got).max()), self.models[name]["input_bound"])
                    np.testing.assert_array_equal(got, want[0])
                # Re-open the published bundle at its final location.
                sim, _ = evaluate_exported_module(root, arrays)
                output, = decode_outputs(sim, [layout_from_record(layout["output_layout"])])
                with torch.no_grad():
                    ref = case.model(torch.from_numpy(case.confirm[:1])).numpy()[0]
                np.testing.assert_allclose(output, ref, atol=1e-5, rtol=1e-4)

    def test_t4_cache_absent_or_unauthorized(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        with patch.object(suite.bert, "CACHE", directory):
            case = next(c for c in suite.cases() if c.name == suite.BERT)
            self.assertFalse(case.provenance["pretrained_cached"])
            with redirect_stdout(StringIO()):
                _, row = suite._export_case(case, directory, None, 1)
            self.assertEqual(row["broken"], 0)
            self.assertLessEqual(row["sim_hefra_max_abs_diff"], 1e-11)
            # A present cache with a bad split must fail before opening any arrays.
            for name in ("pt_agent/bert_base_layer0_weights.npz", "samples/calibration.npz", "samples/heldout.npz"):
                (directory/name).parent.mkdir(exist_ok=True)
                (directory/name).touch()
            (directory/"split_manifest.json").write_text(json.dumps(dict(
                model_id="textattack/bert-base-uncased-SST-2", dataset="nyu-mll/glue:sst2",
                calibration_split="train[0:256]", heldout_split="train[256:512]",
                confirm_sample_reads=0, report_sample_reads=1)))
            with (patch.object(np, "load", side_effect=AssertionError("unauthorized array access")),
                  self.assertRaisesRegex(ValueError, "report_sample_reads")):
                suite._bert_slice()
