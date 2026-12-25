"""Offline acceptance for the Phase 2A kernels and emitted A800 batch."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from arranger.backends.mock import MockBackend
from arranger.kernels.moe_routing import rank_sum_topk_mask
from arranger.kernels.private_forest import (
    compile_tree_ensemble, encode_client_feature_bits, private_gbdt_forest, private_oblivious_forest,
)
from arranger.kernels.private_graph import (
    private_egonet_2layer_batched8, private_egonet_2layer_single, public_graph_aggregate,
)
from arranger.kernels.scan_and_state import (
    affine_scan_kogge_stone, kda_decode_step_compact, kda_prefill_wy_compact,
)
from hefra_arranger_bridge import HefraBackend, evaluate_exported_module, export_callable
from hefra_arranger_bridge.runner import _load_inputs
from scripts import run_phase2a_hard_arch_export as suite


# Depth, CC products, rotations, input CTs, output CTs.
EXPECTED = {
    "p2a_forest_oblivious_128x8": (9, 18, 91, 8, 1),
    "p2a_forest_gbdt_256splits": (10, 18, 165, 9, 1),
    "p2a_ssm_kogge_128": (8, 13, 13, 2, 1),
    "p2a_kda_decode_step": (4, 5, 14, 6, 2),
    "p2a_kda_prefill_wy32": (21, 485, 2687, 6, 2),
    "p2a_gnn_egonet64_single": (4, 16, 134, 2, 1),
    "p2a_gnn_egonet64_batch8": (4, 128, 412, 2, 1),
    "p2a_moe_rank_e8k2": (25, 60, 7, 1, 1),
    "p2a_moe_rank_e64k8_d27": (27, 398, 63, 1, 1),
}


class Phase2ABatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        suite.run_suite(root)
        cls.bundles = root / "bundles"
        cls.batch = json.loads((cls.bundles / "a800_batch_manifest.json").read_text())
        cls.summary = json.loads((root / "p2a_offline_summary.json").read_text())

    def test_full_slot_parity_on_published_bundles(self):
        self.assertEqual(self.summary["count"], len(EXPECTED))
        self.assertEqual(list(self.summary["models"]), list(EXPECTED))
        for case in suite.cases():
            with self.subTest(name=case.name):
                row = self.summary["models"][case.name]
                self.assertEqual(tuple(row[k] for k in ("max_depth", "cc", "rotations", "inputs", "outputs")),
                                 EXPECTED[case.name])
                path = self.bundles / case.name
                self.assertTrue((path / "inputs.npz").is_file())
                xs = _load_inputs(path, 32768, row["inputs"], seed=417)
                for got, original in zip(xs, case.inputs, strict=True):
                    np.testing.assert_array_equal(got, original.reshape(32768))
                ys, _ = evaluate_exported_module(path, xs)
                limit = 1e-5 if "moe_rank" in case.name else 1e-12
                self.assertEqual(row["tolerance"], limit)
                self.assertLessEqual(row["sim_hefra_max_abs_diff"], limit)
                for y, expected in zip(ys, case.expected, strict=True):
                    self.assertEqual(y.shape, (32768,))
                    np.testing.assert_allclose(y, expected.reshape(32768), atol=limit, rtol=0)
                if "gnn" in case.name:
                    self.assertTrue(np.all(ys[0][64 * row["details"]["graphs"]:] == 0))
        gbdt = self.summary["models"]["p2a_forest_gbdt_256splits"]
        self.assertEqual(gbdt["details"]["unique_splits"], 256)
        self.assertGreater(gbdt["details"]["missing_features"], 0)

    def test_a800_manifest_depth_and_single_use_trees(self):
        self.assertTrue(self.summary["budget_ok"])
        self.assertEqual([r["name"] for r in self.batch], list(EXPECTED))
        for item in self.batch:
            name = item["name"]
            with self.subTest(name=name):
                root = self.bundles / name
                layout = json.loads((root / "layout_manifest.json").read_text())
                fn, = layout["functions"]
                self.assertEqual((item["crypto_profile"], item["catalog"], item["security_profile"]),
                                 ("hefra_n16_single_128bit", "single", "128-bit-ternary"))
                self.assertEqual((item["ring_degree"], item["slots"]), (65536, 32768))
                self.assertEqual((item["extra_depth"], item["max_mult_depth"]), (1, 28))
                self.assertEqual((fn["max_depth"], fn["bootstrap_count"]), (item["max_depth"], 0))
                self.assertLessEqual(item["max_depth"] + item["extra_depth"], 28)
                self.assertLessEqual(layout["total_inputs"], 64)
                self.assertEqual(fn["input_indices"], list(range(item["inputs"])))
                self.assertEqual(fn["output_indices"], list(range(item["outputs"])))
                self.assertEqual(len(list((root / "weights").glob("*.f64"))), fn["const_count"])
                source = (root / f"{name}.py").read_text()
                self.assertIn('@fhe_func(scheme="ckks"', source)
                self.assertNotIn("fhe.bootstrap(", source)
                lazy = fn["lazy_rescale"]
                self.assertEqual((lazy["enabled"], lazy["mode"]), (True, "linear_only"))
                audit = suite.single_pass(source)
                self.assertEqual((audit["broken"], audit["roots"], audit["deferred"]),
                                 (0, lazy["rescale_roots"], lazy["deferred_mul_plain_count"]))
                self.assertEqual(self.summary["models"][name]["audit"], audit)
                if "forest" in name or "wy32" in name:
                    self.assertGreater(audit["deferred"], 0)


class SingleUseTrees(unittest.TestCase):
    def test_export_rejects_excess_inputs_depth_and_single_bad_slot(self):
        def too_deep(b, x):
            for _ in range(28):
                x = x * x
            return x

        x = np.zeros(32768)
        bad = x.copy()
        bad[-1] = 1.01e-12
        with TemporaryDirectory() as work:
            for case, error in (
                (suite.Case("too_many", too_deep, [x] * 65, [x], {}), "input budget"),
                (suite.Case("too_deep", too_deep, [x], [x], {}), "A800 contract"),
                (suite.Case("bad_slot", lambda b, x: x * x, [x], [bad], {}), "max error"),
            ):
                with self.subTest(case=case.name), self.assertRaisesRegex(ValueError, error):
                    suite._export(case, Path(work))

    def test_repeated_operand_and_shared_products_stay_eager(self):
        def probe(b, x):
            t = x * 0.5
            z = x * 0.25
            return ((t + t) + x * 0.75, z, z + x * 0.125,
                    x * 0.2 + (x * x) * 0.3, (x * x) * 0.4 + (x * x.rotate(1)) * 0.5,
                    x * 0.6 + x.rotate(2) * 0.7)

        with TemporaryDirectory() as work:
            bundle = export_callable(probe, slots=16, n_inputs=1, output_dir=work, name="probe",
                                     lazy_rescale=True, lazy_rescale_mode="linear_only")
            lazy = bundle.manifest["functions"][0]["lazy_rescale"]
            self.assertEqual((lazy["rescale_roots"], lazy["deferred_mul_plain_count"],
                              lazy["skipped_poly_trees"]), (1, 2, 1))
            audit = suite.single_pass(bundle.module_path.read_text())
            self.assertEqual((audit["roots"], audit["deferred"], audit["broken"]), (1, 2, 0))

    def test_reject_invalid_emitted_trees_independently_of_manifest(self):
        source = """def circuit(x):
    t = fhe.mul_plain(x, k)
    u = fhe.mul_plain(x, k)
    a = fhe.add(t, u)
    y = fhe.rescale_next(a)
    return y
"""
        self.assertEqual(suite.single_pass(source)["broken"], 0)
        invalid = (source.replace("add(t, u)", "add(t, t)"),
                   source.replace("return y", "return y, t"),
                   source.replace("u = fhe.mul_plain(x", "u = fhe.mul_plain(t"),
                   source.replace("u = fhe.mul_plain(x", "p = fhe.square(x)\n    u = fhe.mul_plain(p"),
                   source.replace("u = fhe.mul_plain(x", "u = fhe.add_plain(x"))
        for bad in invalid:
            with self.subTest(source=bad):
                self.assertGreater(suite.single_pass(bad)["broken"], 0)


def _predict(model, x, *, missing=None, fused=False):
    planes = encode_client_feature_bits(x, bits=model.bits, missing_mask=missing, slots=4096)
    b = MockBackend(4096)
    b.bind(planes)
    xs = [b.input(i) for i in range(len(planes))]
    encrypted = planes.layout.bind(xs[:model.bits])
    return private_gbdt_forest(b, encrypted, compiled_forest=model, fused_extract=fused,
                               missing_plane=xs[-1] if missing is not None else None).value


class PrivateForests(unittest.TestCase):
    def test_duplicate_cut_opposite_defaults_and_short_paths(self):
        first = dict(feature=0, threshold=4, left=2, right=-1, default_left=True)
        second = dict(feature=0, op="<=", threshold=3.5, left=5, default_left=False,
                      right=dict(feature=1, threshold=6.1, left=7, right=9))
        model = compile_tree_ensemble(dict(trees=[first, second], base=0.125))
        self.assertEqual(model.unique_splits, 2)
        x = np.array([[0, 2, 55], [4, 7, 66], [3, 6, 77], [np.nan, 7, 0], [np.nan, 1, 2]])
        mask = np.isnan(x)
        # The last two rows take different paths at the two identical cuts.
        want = np.array([7, 8, 7, 11, 9, 9, 9, 9]) + 0.125
        for fused in (False, True):
            got = _predict(model, x, missing=mask, fused=fused)
            np.testing.assert_allclose(got, np.tile(want, 512), atol=1e-12, rtol=0)

    def test_model_independent_bits_and_oblivious_leaf_order(self):
        x = np.array([[i, 7 - i] for i in range(8)])
        planes = encode_client_feature_bits(x, bits=3, slots=128)
        self.assertEqual(len(planes), 3)
        for i, plane in enumerate(planes):
            np.testing.assert_array_equal(plane, np.tile((x.T.ravel() >> (2 - i)) & 1, 8))
        for fused in (False, True):
            b = MockBackend(128)
            b.bind(planes)
            cts = planes.layout.bind([b.input(i) for i in range(3)])
            out = private_oblivious_forest(b, cts, feature_indices=[[0, 1]], thresholds=[[4, 2]],
                                           leaf_weights=[[1, 2, 3, 4]], base=-0.5, fused_extract=fused)
            np.testing.assert_array_equal(out.value, np.tile([1.5] * 4 + [3.5] * 2 + [2.5] * 2, 16))

    def test_invalid_values_shapes_and_split_bounds(self):
        for x in ([-1], [256], [1.25], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                encode_client_feature_bits(x)
        with self.assertRaises(ValueError):
            encode_client_feature_bits([[1, 2]], missing_mask=[[1]])
        with self.assertRaises(ValueError):
            encode_client_feature_bits(np.ones((5, 4)), slots=16)
        for cut in (-1, 0, 256, np.inf):
            with self.assertRaises(ValueError):
                compile_tree_ensemble({"trees": [dict(feature=0, threshold=cut, left=1, right=0)]})
            with self.assertRaises(ValueError):
                private_oblivious_forest(HefraBackend(128), [None] * 8, feature_indices=[[0]],
                                         thresholds=[[cut]], leaf_weights=[[1, 2]])
        with self.assertRaises(ValueError):
            compile_tree_ensemble(dict(trees=[dict(feature=2, threshold=1, left=1, right=0)], n_features=2))

    def test_numeric_adapter_formats_without_optional_packages(self):
        x = np.array([[0], [127], [128], [255], [np.nan], [3], [4], [5]])
        tree = dict(left_children=[1, -1, -1], right_children=[2, -1, -1], split_type=[0, 0, 0],
                    split_indices=[0, 0, 0], split_conditions=[127.5, 1.5, -1.5], default_left=[0, 0, 0])
        data = dict(gradient_booster=dict(name="gbtree", model=dict(trees=[tree])),
                    objective=dict(name="binary:logistic"), learner_model_param=dict(base_score="[0.25]"))
        xgb = SimpleNamespace(save_raw=lambda raw_format: json.dumps({"learner": data}))
        split = dict(decision_type="<=", missing_type="NaN", threshold=127.5, split_feature=0,
                     default_left=False, left_child=dict(leaf_value=1.5), right_child=dict(leaf_value=-1.5))
        lgb = SimpleNamespace(dump_model=lambda: dict(objective="binary", average_output=False,
                                                      tree_info=[dict(tree_structure=split)]))
        for adapter, base in ((xgb, np.log(1 / 3)), (lgb, 0.0)):
            got = _predict(compile_tree_ensemble(adapter), x, missing=np.isnan(x))
            ref = base + np.where(x[:, 0] < 128, 1.5, -1.5)
            np.testing.assert_allclose(got, np.tile(ref, 512), atol=1e-12, rtol=0)

        # sklearn uses +inf for a pure missingness node.
        rf_tree = SimpleNamespace(children_left=[1, -1, -1], children_right=[2, -1, -1],
                                  threshold=[np.inf], feature=[0], missing_go_to_left=[False],
                                  value=np.array([[[7, 1]], [[7, 0]], [[0, 1]]]))
        rf = SimpleNamespace(n_classes_=2, estimators_=[SimpleNamespace(tree_=rf_tree)])
        got = _predict(compile_tree_ensemble(rf), x, missing=np.isnan(x))
        np.testing.assert_array_equal(got, np.tile(np.isnan(x[:, 0]), 512))
        tree["split_type"][0] = 1
        split["missing_type"] = "Zero"
        for model in (xgb, lgb):
            with self.assertRaises(ValueError):
                compile_tree_ensemble(model)

    @unittest.skipUnless(find_spec("xgboost"), "optional XGBoost unavailable")
    def test_xgboost_model(self):
        from xgboost import XGBClassifier, XGBRegressor

        x = np.arange(64, dtype=float)[:, None]
        for cls, base in ((XGBClassifier, 0.5), (XGBRegressor, 0.0)):
            model = cls(n_estimators=1, max_depth=1, base_score=base, n_jobs=1, random_state=10)
            model.fit(x, (x[:, 0] >= 21).astype(int))
            got = _predict(compile_tree_ensemble(model), x)
            ref = model.predict(x, output_margin=True)
            np.testing.assert_allclose(got, np.tile(ref, 64), atol=1e-12, rtol=0)

    @unittest.skipUnless(find_spec("lightgbm"), "optional LightGBM unavailable")
    def test_lightgbm_model(self):
        from lightgbm import LGBMClassifier

        x = np.arange(64, dtype=float)[:, None]
        model = LGBMClassifier(n_estimators=3, max_depth=2, n_jobs=1, random_state=10, verbosity=-1)
        model.fit(x, x[:, 0] >= 21)
        ref = model.booster_.predict(x, raw_score=True, num_threads=1)
        got = _predict(compile_tree_ensemble(model), x)
        np.testing.assert_allclose(got, np.tile(ref, 64), atol=1e-12, rtol=0)

    @unittest.skipUnless(find_spec("sklearn"), "optional scikit-learn unavailable")
    def test_random_forest_models(self):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        rng = np.random.default_rng(426)
        x = rng.integers(0, 256, (128, 5))
        y = (x[:, 0] + x[:, 1] > 260).astype(int)
        for cls in (RandomForestClassifier, RandomForestRegressor):
            model = cls(n_estimators=4, max_depth=3, n_jobs=1, random_state=327).fit(x, y)
            ref = model.predict_proba(x)[:, 1] if cls == RandomForestClassifier else model.predict(x)
            got = _predict(compile_tree_ensemble(model), x)
            np.testing.assert_allclose(got, np.tile(ref, 32), atol=1e-12, rtol=0)


class AdditionalKernels(unittest.TestCase):
    def test_public_directed_coo_repeated_edges_and_padding(self):
        edges = ([0, 0, 0, 4, 3], [1, 1, 3, 0, 3], [1.0, 0.5, -1.0, 2.0, -0.25])
        a = np.zeros((5, 5))
        np.add.at(a, tuple(edges[:2]), edges[2])
        x = np.arange(32, dtype=float) / 8
        for adj in (edges, a):
            b = MockBackend(32)
            b.bind([x])
            got = public_graph_aggregate(b, b.input(0), adj, n_nodes=5, features=3)
            want = np.pad((a @ x[:15].reshape(5, 3)).ravel(), (0, 17))
            np.testing.assert_allclose(got.value, want, atol=1e-12, rtol=0)
        b = HefraBackend(32)
        out = public_graph_aggregate(b, b.input(0), edges, n_nodes=5, features=3)
        self.assertEqual(out.depth, 1)
        self.assertEqual(b.stats()["counts"]["mul_cc"], 0)

    def test_wy_state_flows_into_decode_without_repacking(self):
        # Four prefill tokens followed by one decode. Reuse the opaque
        # state handle and check both the readout and all state elements.
        first = suite._kda(4)
        step = suite._kda(1)
        b = MockBackend(32768)
        b.bind([a.ravel() for a in first.inputs + step.inputs[:-1]])
        xs = [b.input(i) for i in range(11)]
        out, carry = kda_prefill_wy_compact(b, *xs[:6], chunk_size=4)
        np.testing.assert_allclose(out.value, first.expected[0].ravel(), atol=1e-12, rtol=0)
        y, final = kda_decode_step_compact(b, *xs[6:], carry)
        q, k, alpha, v, beta = step.inputs[:5]
        pred = first.expected[1] * alpha
        updated = pred + k * beta * (v - (pred * k).sum(axis=0))
        read = np.broadcast_to((q * updated).sum(axis=0), (128, 2, 128))
        np.testing.assert_allclose(y.value, read.ravel(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(final.value, updated.ravel(), atol=1e-12, rtol=0)

    def test_arbitrary_topk_cyclic_panel_and_folded_scales(self):
        rng = np.random.default_rng(11)
        for e, k in [(8, k) for k in range(1, 9)] + [(64, 8), (64, 56)]:
            # Within-side ties and near-ties, with 0.1 or more across sides.
            z = np.vstack((rng.uniform(0.05, 1, (k, 4)), rng.uniform(-1, -0.05, (e - k, 4))))
            z[:k, 0], z[k:, 0] = 0.05, -0.05
            z = rng.permuted(z, axis=0)
            for layout, copies in (("cyclic", 1), ("panel", e)):
                x = np.tile(z.ravel(), copies)
                for fold in (True, False):
                    with self.subTest(e=e, k=k, layout=layout, fold=fold):
                        b = MockBackend(x.size)
                        b.bind([x])
                        kwargs = dict(num_experts=e, k=k, layout=layout, fold_scale=fold)
                        mask = rank_sum_topk_mask(b, b.input(0), **kwargs)
                        np.testing.assert_allclose(mask.value, (x > 0).astype(float), atol=1e-5, rtol=0)
                        if (e, k) in ((8, 2), (64, 8)):
                            plan = HefraBackend(x.size)
                            result = rank_sum_topk_mask(plan, plan.input(0), **kwargs)
                            self.assertEqual(result.depth, (25 if e == 8 else 27) + int(not fold))

    def test_reject_impossible_dimensions_margins_and_indices(self):
        b = HefraBackend(32768)
        x = b.input(0)
        for n in (0, 3, 65536):
            with self.assertRaises(ValueError):
                affine_scan_kogge_stone(b, x, x, length=n)
        with self.assertRaises(ValueError):
            kda_prefill_wy_compact(b, *([x] * 6), chunk_size=30)
        with self.assertRaises(ValueError):
            kda_decode_step_compact(HefraBackend(16384), *([x] * 6))
        with self.assertRaises(ValueError):
            private_egonet_2layer_single(b, x, x, n_nodes=63)
        with self.assertRaises(ValueError):
            private_egonet_2layer_batched8(b, x, x, batch_graphs=4)
        with self.assertRaises(ValueError):
            public_graph_aggregate(b, x, ([0], [2], [1.0]), n_nodes=2, features=8)
        for kw in (dict(k=0), dict(k=9), dict(k=2, gap=0), dict(k=2, stage1_rounds=1),
                   dict(k=2, stage2_rounds=0), dict(k=2, layout="invalid")):
            with self.assertRaises(ValueError):
                rank_sum_topk_mask(b, x, num_experts=8, **kw)


if __name__ == "__main__":
    unittest.main()
