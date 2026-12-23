"""Mac Tier 0 checks for closed reductions, real-model accuracy and A800 estimates."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.kernels.layout import layout_from_record
from hefra_arranger_bridge import evaluate_exported_module, export_callable
from hefra_arranger_bridge.cost_model import HefraA800Profile, estimate_bundle_cost, recommend_hefra_config
from scripts import export_p2b_real_bert_l0 as p2b

RESULTS = Path(__file__).resolve().parents[1] / "results"
HAS_REAL_BERT_CACHE = (p2b.CACHE / "split_manifest.json").is_file()


def _expected_lazy_stats(enabled: bool, roots: int, leaves: int, *, mode: str = "all", skipped_poly_trees: int = 0):
    if not enabled:
        return dict(enabled=False, rescale_roots=0, deferred_mul_plain_count=0)
    return dict(
        enabled=True,
        mode=mode,
        rescale_roots=roots,
        deferred_mul_plain_count=leaves,
        skipped_poly_trees=skipped_poly_trees,
    )


class P2BUnitTests(unittest.TestCase):
    """Weight-free unit tests that run without external BERT-base SST-2 caches."""

    def test_t1_closed_reductions(self):
        def reductions(b, x):
            a, c, d = x * 2.0, x * 3.0, x * 4.0
            return -(a + c).rotate(2) - d, (x * 5.0 + x * 6.0) + 1.0

        def fork(b, x):
            branch = x * 2.0
            shared = branch + x * 3.0
            return shared + x * 4.0, branch, shared * shared

        def split_root(b, x):
            shared = x * 2.0 + x * 3.0
            return shared, shared + x * 4.0, shared * 5.0

        def mixed_depth(b, x):
            return x * 2.0 + (x * x) * 3.0

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for trace, roots, leaves in ((reductions, 2, 5), (fork, 0, 0), (split_root, 1, 2), (mixed_depth, 0, 0)):
                with self.subTest(trace=trace.__name__):
                    values = []
                    for lazy in (False, True):
                        bundle = export_callable(trace, slots=8, n_inputs=1, output_dir=root / f"{trace.__name__}_{lazy}",
                                                 name=trace.__name__, lazy_rescale=lazy)
                        fn, = bundle.manifest["functions"]
                        self.assertEqual(fn["lazy_rescale"], _expected_lazy_stats(lazy, roots, leaves))
                        self.assertEqual(bundle.module_path.read_text().count("fhe.rescale_next("), roots if lazy else 0)
                        values.append(evaluate_exported_module(bundle.root, [np.arange(8) / 8])[0])
                    np.testing.assert_allclose(*values, rtol=0, atol=1e-12)

    def test_t5_cost_profile_fit_from_repo_results(self):
        manifests = json.loads((RESULTS / "p2b_a800/model_manifests.json").read_text())
        reports = [json.loads(p.read_text()) for p in sorted((RESULTS / "p2a_a800").glob("arm*persistent.json"))]
        self.assertEqual(len(reports), 10)
        profile = HefraA800Profile.fit(manifests, reports)
        for report in reports:
            (name, row), = report["functions"].items()
            manifest = manifests[name]
            catalog = report["catalog"]
            for estimate in (profile.estimate(manifest, catalog), estimate_bundle_cost(manifest, catalog=catalog)):
                self.assertTrue(all(np.isfinite(v) and v >= 0 for v in estimate.values()))
                for key, actual, tolerance in (("exec_ms", row["steady_exec_ms_median"], .2),
                                               ("h2d_mib", row["h2d_bytes"] / 2**20, .02),
                                               ("reserved_vram_gib", row["reserved_vram_bytes"] / 2**30, .25),
                                               ("expected_max_abs_err", row["max_abs_err"], .5)):
                    self.assertLess(abs(estimate[key] / actual - 1), tolerance)

    def test_t6_rejects_unauthorized_split_manifest_without_loading_weights(self):
        valid_audit = {
            "model_id": "textattack/bert-base-uncased-SST-2",
            "dataset": "nyu-mll/glue:sst2",
            "calibration_split": "train[0:256]",
            "heldout_split": "train[256:512]",
            "confirm_sample_reads": 0,
            "report_sample_reads": 0,
        }
        for key, bad in (("confirm_sample_reads", 1), ("report_sample_reads", 1),
                         ("calibration_split", "other"), ("heldout_split", "other")):
            with (patch.object(Path, "read_text", return_value=json.dumps({**valid_audit, key: bad})),
                  patch.object(np, "load") as load):
                with self.assertRaises(ValueError):
                    p2b._read_cache()
                load.assert_not_called()


@unittest.skipUnless(HAS_REAL_BERT_CACHE, "Real BERT-base SST-2 local cache (split_manifest.json) not present")
class P2BRealBertIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.report = p2b.export_fixtures(cls.root)
        cls.cases = cls.report["fixtures"]

    def test_t2_relayout(self):
        stats = self.cases[p2b.TOKEN]
        manifest = json.loads((self.root / p2b.TOKEN / "layout_manifest.json").read_text())
        fn, = manifest["functions"]
        self.assertEqual(fn["output_indices"], [0, 1, 2])
        self.assertFalse(layout_from_record(manifest["output_layout"]).feature_major)
        q = self.cases[p2b.Q_LAZY]
        self.assertEqual(stats["depth"] - q["depth"], 2)
        self.assertEqual(stats["counts"]["rot"] - q["counts"]["rot"], 17 * 3)
        for ref in ("numpy", "mock"):
            self.assertLessEqual(stats[f"slot_max_abs_diff_vs_{ref}"], 1e-12)

    def _check_pair(self, eager, lazy, roots, leaves):
        self.assertEqual(self.cases[eager]["lazy_rescale"], _expected_lazy_stats(False, 0, 0))
        self.assertEqual(self.cases[lazy]["lazy_rescale"], _expected_lazy_stats(True, roots, leaves))
        self.assertLessEqual(self.cases[lazy]["slot_max_abs_diff_vs_eager"], 1e-12)
        for name in (eager, lazy):
            self.assertLessEqual(self.cases[name]["slot_max_abs_diff_vs_mock"], 1e-12)
            self.assertLessEqual(self.cases[name]["tensor_max_abs_diff_vs_numpy"], 1e-12)

    def test_t3_real_q(self):
        self._check_pair(p2b.Q_EAGER, p2b.Q_LAZY, 3, 2304)

    def test_t4_ln2_and_ffn(self):
        self._check_pair(p2b.FFN_EAGER, p2b.FFN_LAZY, 7, 6144)
        audit = self.report["calibration"]
        self.assertEqual(audit["heldout_samples"], 256)
        self.assertEqual(audit["heldout_activations"], 256 * 128 * 1024)
        self.assertEqual(audit["gelu_out_of_domain"], 0)
        low, high = audit["gelu_range"]
        pad = 0.15 * (high - low)
        self.assertEqual(audit["gelu_domain"], (low - pad, high + pad))
        for name in (p2b.RES_LN, p2b.FFN_EAGER, p2b.FFN_LAZY):
            self.assertLessEqual(self.cases[name]["approx_rel_l2_vs_exact"], 1e-3)

    def test_t5_real_bert_cost_recommendation(self):
        for eager, lazy, saved in ((p2b.Q_EAGER, p2b.Q_LAZY, 2301), (p2b.FFN_EAGER, p2b.FFN_LAZY, 6137)):
            manifest = json.loads((self.root / eager / "layout_manifest.json").read_text())
            for budget, expected in ((1e-7, "single"), (1e-9, "dual")):
                config = recommend_hefra_config(manifest, max_abs_err_budget=budget)
                self.assertEqual((config["catalog"], config["gap"], config["lazy_rescale"]), (expected, 256, True))
            old = estimate_bundle_cost(manifest)
            new = estimate_bundle_cost(json.loads((self.root / lazy / "layout_manifest.json").read_text()))
            self.assertEqual(old["rescale_count"] - new["rescale_count"], saved)
            self.assertLess(new["exec_ms"], old["exec_ms"])
            if eager == p2b.Q_EAGER:
                self.assertLess(new["expected_max_abs_err"], old["expected_max_abs_err"])

    def test_t6_authorized_splits_real_cache(self):
        with patch.object(np, "load", wraps=np.load) as opened:
            audit, _, _ = p2b._read_cache()
        self.assertEqual([c.args[0].relative_to(p2b.CACHE).as_posix() for c in opened.call_args_list],
                         ["pt_agent/bert_base_layer0_weights.npz", "samples/calibration.npz", "samples/heldout.npz"])
        self.assertEqual((audit["calibration_split"], audit["heldout_split"]), ("train[0:256]", "train[256:512]"))
        for key in ("confirm_sample_reads", "report_sample_reads"):
            self.assertEqual(audit[key], 0)


if __name__ == "__main__":
    unittest.main()
